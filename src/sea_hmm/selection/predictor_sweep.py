"""Stage 2 sweep on fixed candidates and lookahead horizons."""

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
from time import time

import torch
from torch.nn.functional import cross_entropy

from ..config import _build_experiment, _read_yaml
from .catalog import group_for, load_catalog
from .decisions import architecture_choice, one_standard_error
from .predictors import ARCHITECTURES, build_model, get_cohort, search_configs
from .reporting import write_table
from .storage import atomic, digest, job_active, lock, read, save_json
from .workflow import _fit_task, _phase_results, _publish_queue, _suite, source_hash, work


def plan(config, profile_name):
    profile, catalog = load_catalog(config, "production")
    sweep = _read_yaml(config)["predictor_sweep"]
    horizons = sweep["horizons"]
    cohort_horizon = max(horizons)
    profile = {**profile, "scaling_sizes": []}
    if profile_name == "smoke":
        changes, _ = load_catalog(config, "smoke")
        profile = {**profile, **changes, "scaling_sizes": []}
        horizons = [min(horizons), cohort_horizon]

    datasets = []
    for candidate, spec in sweep["candidates"].items():
        intent = catalog[candidate]
        delta = spec.get("displacement")
        if delta is not None:
            intent = {**intent, "displacement": delta}
        for k in horizons:
            datasets.append({
                "cell_id": f"{candidate}-k{k}", "candidate": candidate, "group": group_for(intent),
                "t": spec["prefix"], "k": k, "displacement": delta, "cohort_horizon": cohort_horizon,
                "intent": intent, "prior_oracle_failures": spec["oracle_failures"][k],
            })
    grids = {ds["cell_id"]: {
        arch: search_configs(arch, ds["displacement"] is not None, profile, ds["cell_id"])
        for arch in ARCHITECTURES
    } for ds in datasets}
    # Interleave cells so concurrent workers can materialize different oracle references.
    tasks = [
        _fit_task(profile, "search", ds, arch, rank, grids[ds["cell_id"]][arch][rank], 0, profile["train_size"])
        for rank in range(profile["trials"]) for arch in ARCHITECTURES for ds in datasets
    ]
    return {
        "profile": profile, "profile_name": profile_name, "datasets": datasets, "search": tasks,
        "prior_oracle": sweep["prior_oracle"],
        "repeat_budget": len(datasets) * len(ARCHITECTURES) * profile["repeat_top"] * profile["seeds"],
    }


def _prepare(root, config, profile_name, provenance):
    planned = plan(config, profile_name)
    lockfile = Path(config).resolve().parent.parent / "uv.lock"
    lock_hash = hashlib.sha256(lockfile.read_bytes()).hexdigest() if lockfile.is_file() else None
    metadata = {
        "mode": "predictor", "profile_name": profile_name, "profile": planned["profile"],
        "datasets": planned["datasets"], "prior_oracle": planned["prior_oracle"],
        "input_hash": digest(planned), "source_hash": source_hash(), "torch": str(torch.__version__),
        "repeat_budget": planned["repeat_budget"], "lock_hash": lock_hash, "revisions": provenance,
    }
    with lock(root / "control.lock"):
        suite_path = root / "suite.json"
        if suite_path.exists():
            if read(suite_path) != metadata:
                raise ValueError("suite inputs changed; use a new suite ID")
            if (root / "search-plan.json").exists():
                return {"state": "ready", "tasks": len(planned["search"])}
        else:
            save_json(suite_path, metadata)

        # Each baseline trajectory is generated once per split at the maximum horizon.
        for dataset in {ds["candidate"]: ds for ds in planned["datasets"]}.values():
            for stream in ("train", "validation"):
                get_cohort(root, dataset, metadata["profile"], stream, metadata["profile"][f"{stream}_size"])
        _publish_queue(root, "search", planned["search"])
        save_json(root / "search-plan.json", planned["search"])
    return {"state": "ready", "tasks": len(planned["search"])}


def _read_plan(root, phase):
    path = root / f"{phase}-plan.json"
    return read(path) if path.exists() else []


def _claimable_pending(root, phase, current_job):
    for task in _read_plan(root, phase):
        path = root / "tasks" / task["id"]
        if (path / "result.json").exists():
            continue
        owner = path / "owner.json"
        try:
            previous_job = read(owner)["job"]
        except FileNotFoundError:
            previous_job = None
        if previous_job == current_job or not job_active(previous_job):
            return True
    return False


def _run_worker(root, phase, role, device, profile_name):
    if not _read_plan(root, phase):
        return {"state": "skipped", "reason": f"no {phase} tasks published"}
    restart = int(os.environ.get("SLURM_RESTART_COUNT", "0"))
    job = os.environ.get("SLURM_JOB_ID")
    force_smoke_restart = profile_name == "smoke" and role == "search-1" and restart == 0 and job is not None
    output = work(root, "gpu", device, 1 if force_smoke_restart else None, expected_phase=phase)
    if force_smoke_restart or (
        output["at_deadline"] and restart < 2 and job and _claimable_pending(root, phase, job)
    ):
        return {**output, "state": "requeue"}
    return {**output, "state": "returned"}


def _grouped(items, *, is_result=False):
    groups = defaultdict(list)
    for item in items:
        task = item["task"] if is_result else item
        groups[task["dataset"]["cell_id"], task["architecture"]].append(item)
    return groups


def _promote(root):
    tasks = _read_plan(root, "search")
    if not tasks:
        return {"state": "skipped", "reason": "preparation did not publish a search plan"}
    metadata = _suite(root)
    profile = metadata["profile"]
    completed = _grouped(_phase_results(root, tasks), is_result=True)
    promoted, unresolved = [], {}
    for (cell, arch), planned in _grouped(tasks).items():
        results = completed[cell, arch]
        valid = sorted((r for r in results if "metrics" in r),
                       key=lambda r: (r["metrics"]["kl"], r["task"]["rank"]))
        if len(results) != len(planned) or len(valid) < profile["repeat_top"]:
            unresolved[f"{cell}:{arch}"] = (
                "search has unfinished trials" if len(results) != len(planned)
                else "too few successful search trials"
            )
            continue
        for result in valid[:profile["repeat_top"]]:
            fit = result["task"]
            for seed in range(profile["seeds"]):
                promoted.append(_fit_task(profile, "repeat", fit["dataset"], arch, fit["rank"], fit["config"],
                                          seed, profile["train_size"]))
    # Rotate the cells within each repeat seed so references can be reused in parallel.
    promoted.sort(key=lambda task: (task["seed"], task["rank"], task["id"]))
    with lock(root / "control.lock"):
        _publish_queue(root, "repeat", promoted)
        save_json(root / "promotion.json", unresolved)
        save_json(root / "repeat-plan.json", promoted)
    return {"state": "ready", "tasks": len(promoted), "unresolved": unresolved}


METRICS = ("prefix_kl", "clarified_kl", "kl", "mae", "violation", "spearman", "mean_specification")


def _finalists(root, seeds):
    finalists, unresolved = {}, read(root / "promotion.json") if (root / "promotion.json").exists() else {}
    planned = _read_plan(root, "repeat")
    results = _grouped(_phase_results(root, planned), is_result=True)
    for (cell, arch), tasks in _grouped(planned).items():
        key = f"{cell}:{arch}"
        runs = results[cell, arch]
        if len(runs) != len(tasks):
            unresolved[key] = "repeat has unfinished trials"
            continue
        by_rank = defaultdict(list)
        for result in runs:
            if "metrics" in result:
                by_rank[result["task"]["rank"]].append(result)
        choices = []
        for rank, repeats in by_rank.items():
            if len(repeats) != seeds:
                continue
            repeats.sort(key=lambda r: r["task"]["id"])
            fit = repeats[0]["task"]
            summaries = {}
            for metric in METRICS:
                sample = [r["metrics"][metric] for r in repeats]
                complete = all(value is not None for value in sample)
                summaries[metric] = mean(sample) if complete else None
                summaries[f"{metric}_sd"] = stdev(sample) if complete and seeds > 1 else None
            choices.append({
                "id": rank, "config": fit["config"], "dataset": fit["dataset"], "architecture": arch,
                "parameters": repeats[0]["metrics"]["parameters"], "metrics": summaries,
                "scores": [r["metrics"]["kl"] for r in repeats], "fits": [r["task"] for r in repeats],
                "checkpoints": [r["checkpoint"] for r in repeats],
                "best_epochs": [r["metrics"]["best_epoch"] for r in repeats],
            })
        if choices:
            finalists[key] = one_standard_error(choices)
        else:
            unresolved[key] = "no configuration finished all repeat seeds"
    return finalists, unresolved


def _memory_probe(root, metadata, device):
    dataset = max(metadata["datasets"], key=lambda ds: ds["t"] + ds["k"])
    intent = _build_experiment(dataset["intent"], device=device, dtype=torch.float64)
    count = 128
    lengths = torch.full((count,), dataset["t"] + dataset["k"], dtype=torch.long)
    rng = torch.Generator(device=device).manual_seed(metadata["profile"]["seed"])
    batch = intent.sample([dataset["t"]] * count, dataset["k"], generator=rng)
    torch.cuda.reset_peak_memory_stats(device)
    for config in (
        {"type": "transformer", "layers": 6, "heads": 8, "feedforward": 1024, "position": "rope", "causal": True},
        {"type": "lstm", "layers": 4, "bidirectional": True},
    ):
        spec = {"model": {"width": 256, "dropout": 0.1, "normalize_continuous": True, **config}}
        model = build_model(intent, spec, dataset, device)
        opt = torch.optim.AdamW(model.parameters())
        loss = cross_entropy(model(batch.trajectory.observations, lengths, batch.anchors), batch.targets)
        loss.backward()
        opt.step()
        torch.cuda.synchronize(device)
        del model, opt, loss
    peak = torch.cuda.max_memory_reserved(device)
    save_json(root / "memory-probe.json", {
        "device": torch.cuda.get_device_name(device), "batch": count, "sequence_length": int(lengths[0]),
        "peak_reserved_mib": peak / 2**20, "fits_shard_budget": peak <= 36 * 2**30,
    })
    if peak > 36 * 2**30:
        raise ValueError("longest-input probe exceeded the four-shard memory budget")


def _benchmark(root, device, profile_name):
    if not (root / "repeat-plan.json").exists():
        return {"state": "skipped", "reason": "promotion did not publish a repeat plan"}
    metadata = _suite(root)
    finalists, _ = _finalists(root, metadata["profile"]["seeds"])
    tasks = []
    for ds in metadata["datasets"]:
        cell = ds["cell_id"]
        fits = [finalists[f"{cell}:{arch}"]["fits"][0] for arch in ARCHITECTURES if f"{cell}:{arch}" in finalists]
        if len(fits) == len(ARCHITECTURES):
            tasks.append({"id": f"benchmark-{cell}", "kind": "benchmark", "cell_id": cell, "fits": fits})
    if profile_name == "smoke" and device.type == "cuda":
        _memory_probe(root, metadata, device)
    with lock(root / "control.lock"):
        _publish_queue(root, "benchmark", tasks)
        save_json(root / "benchmark-plan.json", tasks)
    return {"state": "returned", **work(root, "gpu", device, expected_phase="benchmark")}


def _write_csv(root, name, rows, empty_fields):
    if rows:
        write_table(root / name, rows)
    else:
        atomic(root / name, lambda stream: stream.write((",".join(empty_fields) + "\n").encode()))


def _trial_rows(root, phase):
    tasks = _read_plan(root, phase)
    results = {result["task"]["id"]: result for result in _phase_results(root, tasks)}
    rows, unfinished = [], []
    for task in tasks:
        ds = task["dataset"]
        result = results.get(task["id"])
        if result is None:
            state = "unfinished"
            owner_path = root / "tasks" / task["id"] / "owner.json"
            owner = read(owner_path)["job"] if owner_path.exists() else None
            unfinished.append({"task": task["id"], "phase": phase, "last_job": owner})
            result = {}
        else:
            state = result.get("status", "complete")
        rows.append({
            "task": task["id"], "candidate": ds["candidate"], "construction": ds["intent"]["type"],
            "t": ds["t"], "k": ds["k"], "displacement": ds["displacement"], "architecture": task["architecture"],
            "rank": task["rank"], "seed": task["seed"], "status": state,
            "config": json.dumps(task["config"], sort_keys=True), "checkpoint": result.get("checkpoint", ""),
            "error": result.get("error", ""), **result.get("metrics", {}),
        })
    _write_csv(root, f"{phase}.csv", rows, ("task", "candidate", "t", "k", "architecture", "status"))
    counts = {state: sum(r["status"] == state for r in rows) for state in ("complete", "diverged", "unfinished")}
    return unfinished, counts


def _job_states(jobs):
    if not jobs:
        return {}
    try:
        output = subprocess.check_output(
            ["sacct", "-n", "-X", "-P", "-j", ",".join(jobs.values()), "--format=JobIDRaw,State,ExitCode"],
            text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return {fields[0]: {"state": fields[1], "exit_code": fields[2]}
            for line in output.splitlines() if len(fields := line.split("|")) >= 3}


def _fmt(value, digits=5):
    return "—" if value is None else f"{value:.{digits}g}"


def _report_markdown(report):
    lines = ["# Predictor architecture and hyperparameter sweep", "",
             f"**Suite status** · {report['status']}", "",
             f"{report['train_size']:,} training episodes per process. Architecture recommendations are provisional at this budget.",
             "", "| Process | Prefix | Lookahead | Prior oracle | Transformer KL | LSTM KL | Provisional choice | Status |",
             "|---|---:|---:|---|---:|---:|---|---|"]
    for cell in report["cells"]:
        def score(architecture):
            model = cell["finalists"].get(architecture)
            if model is None:
                return "—"
            scores = model["metrics"]
            sd = scores["kl_sd"]
            return _fmt(scores["kl"]) if sd is None else f"{_fmt(scores['kl'])} ± {_fmt(sd)}"
        prior = "Exploratory" if cell["prior_oracle_failures"] else "Passed"
        lines.append(f"| {cell['candidate']} | {cell['t']} | {cell['k']} | {prior} | {score('transformer')} | "
                     f"{score('lstm')} | {cell['architecture'] or '—'} | {cell['status']} |")
    lines.extend(["", "Run details and checkpoint locations are in [the JSON report](report.json), "
                  "[search trials](search.csv), [repeat trials](repeat.csv), and [finalists](finalists.csv).", ""])
    if report["unfinished"] or report["stage_errors"]:
        lines.append(f"{len(report['unfinished'])} tasks are unfinished. The JSON report lists the task and Slurm job IDs.")
    return "\n".join(lines) + "\n"


def _finalize(root, jobs, config, profile_name, provenance):
    path = root / "suite.json"
    if path.exists():
        # The finalizer can still publish an incident report if a code change halted workers.
        metadata = read(path)
    else:
        planned = plan(config, profile_name)
        metadata = {key: planned[key] for key in ("datasets", "profile", "prior_oracle")}
        metadata["revisions"] = provenance
    profile = metadata["profile"]
    slurm = _job_states(jobs)
    stage_errors = [{"role": role, "job": job, **slurm[job]}
                    for role, job in jobs.items()
                    if role != "report" and job in slurm and slurm[job]["state"] != "COMPLETED"]
    events = {path.stem: read(path) for path in sorted((root / "jobs").glob("*.json"))}
    for role, event in events.items():
        if event["state"] == "error":
            stage_errors.append({"role": role, **event})
    if not (root / "search-plan.json").exists():
        stage_errors.append({"role": "prepare", "error": "no search plan was published"})
    probe_path = root / "memory-probe.json"
    memory_probe = read(probe_path) if probe_path.exists() else None
    if profile_name == "smoke" and jobs:
        if events.get("search-1", {}).get("restart", 0) < 1:
            stage_errors.append({"role": "search-1", "error": "the Slurm smoke test did not observe a requeue"})
        if not memory_probe or not memory_probe["fits_shard_budget"]:
            stage_errors.append({"role": "benchmark", "error": "the Slurm smoke memory probe did not pass"})

    finished, unresolved = _finalists(root, profile["seeds"])
    benchmark_plan = _read_plan(root, "benchmark")
    timing = {r["task"]["cell_id"]: r for r in _phase_results(root, benchmark_plan)}
    unfinished, trial_counts = [], {}
    for phase in ("search", "repeat"):
        missing, trial_counts[phase] = _trial_rows(root, phase)
        unfinished.extend(missing)
    unfinished.extend({"task": t["id"], "phase": "benchmark", "last_job": jobs.get("benchmark")}
                      for t in benchmark_plan if t["cell_id"] not in timing)
    cells, rows = [], []
    for ds in metadata["datasets"]:
        cell = ds["cell_id"]
        entry = {key: ds[key] for key in ("cell_id", "candidate", "t", "k", "displacement", "prior_oracle_failures")}
        entry["construction"] = ds["intent"]["type"]
        finalists = {arch: finished[f"{cell}:{arch}"] for arch in ARCHITECTURES if f"{cell}:{arch}" in finished}
        bench = timing.get(cell)
        choice = None
        failure_gates = {}
        if len(finalists) == len(ARCHITECTURES) and bench:
            metrics = {arch: fit["metrics"] for arch, fit in finalists.items()}
            spec = metrics["transformer"]["mean_specification"]
            choice, failure_gates = architecture_choice(metrics, bench["latency_ms"], spec)
            status = "selected" if choice else "no architecture passed"
        elif len(finalists) == len(ARCHITECTURES):
            status = "benchmark unavailable"
        else:
            status = "finalist unavailable"
        entry.update(
            architecture=choice, status=status, gate_failures=failure_gates,
            benchmark_device=bench["device"] if bench else None,
            unresolved={arch: unresolved.get(f"{cell}:{arch}", "no completed finalist")
                        for arch in ARCHITECTURES if arch not in finalists},
            finalists={},
        )
        for arch in ARCHITECTURES:
            if arch not in finalists:
                rows.append({**entry, "architecture": arch, "status": entry["unresolved"][arch], "finalists": ""})
                continue
            fit = finalists[arch]
            model = {key: fit[key] for key in ("config", "parameters", "metrics", "checkpoints", "best_epochs")}
            model["latency_ms"] = bench["latency_ms"][arch] if bench else None
            model["gate_failures"] = failure_gates.get(arch)
            entry["finalists"][arch] = model
            rows.append({
                "cell_id": cell, "candidate": ds["candidate"], "construction": ds["intent"]["type"],
                "t": ds["t"], "k": ds["k"], "displacement": ds["displacement"], "architecture": arch,
                "status": status, "provisional_choice": choice, "prior_oracle_failures": ds["prior_oracle_failures"],
                "predictor_gate_failures": model["gate_failures"], "latency_ms": model["latency_ms"],
                "parameters": model["parameters"], "best_epochs": model["best_epochs"],
                "checkpoints": model["checkpoints"], "config": json.dumps(model["config"], sort_keys=True),
                **model["metrics"],
            })
        cells.append(entry)
    _write_csv(root, "finalists.csv", rows, ("candidate", "k", "architecture", "status"))
    status = ("incomplete" if unfinished or stage_errors else
              "unresolved" if any(cell["status"] != "selected" for cell in cells) else "complete")
    report = {
        "status": status, "profile": profile_name, "prior_oracle": metadata["prior_oracle"],
        "train_size": profile["train_size"], "validation_size": profile["validation_size"],
        "revisions": metadata["revisions"], "jobs": jobs, "slurm": slurm, "job_events": events,
        "trial_counts": trial_counts, "unfinished": unfinished, "stage_errors": stage_errors,
        "memory_probe": memory_probe, "cells": cells,
    }
    atomic(root / "report.md", lambda stream: stream.write(_report_markdown(report).encode()))
    save_json(root / "report.json", report)
    _publish_queue(root, "done", [])
    return {"state": status, "cells": len(cells)}


def run_stage(root, config, profile_name, action, role, device, jobs=None, revisions=None):
    job = os.environ.get("SLURM_JOB_ID")
    event = {"job": job, "role": role, "restart": int(os.environ.get("SLURM_RESTART_COUNT", "0")),
             "started_at": time()}
    path = root / "jobs" / f"{role}.json"
    save_json(path, {**event, "state": "running"})
    try:
        if action == "prepare":
            result = _prepare(root, config, profile_name, revisions or {})
        elif action in ("search", "repeat"):
            result = _run_worker(root, action, role, device, profile_name)
        elif action == "promote":
            result = _promote(root)
        elif action == "benchmark":
            result = _benchmark(root, device, profile_name)
        elif action == "report":
            result = _finalize(root, {**(jobs or {}), **({"report": job} if job else {})},
                               config, profile_name, revisions or {})
        else:
            raise ValueError(f"unknown predictor stage {action!r}")
    except Exception as error:
        save_json(path, {**event, "state": "error", "error": str(error), "finished_at": time()})
        raise
    save_json(path, {**event, **result, "finished_at": time()})
    return result
