import hashlib
import os
from pathlib import Path
from statistics import mean
from time import time

import torch

from ..config import _build_experiment
from ..experiments.data import stream_seed
from . import reporting
from .catalog import GROUPS, group_for, load_catalog
from .decisions import architecture_choice, one_standard_error, operating_points, split_intervals
from .oracle import oracle_sweep, select_datasets
from .predictors import (
    ARCHITECTURES, TrialDiverged, benchmark, evaluate, get_cohort, get_reference, load_model, search_configs,
    train_trial,
)
from .storage import digest, job_active, lock, read, save_json, save_tensor


def source_hash():
    package = Path(__file__).resolve().parents[1]
    sha = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        sha.update(str(path.relative_to(package)).encode() + b"\0" + path.read_bytes())
    return sha.hexdigest()


def _oracle_tasks(profile, catalog):
    tasks = []
    for name, candidate in sorted(catalog.items()):
        group = group_for(candidate)
        anchored = candidate["type"] == "anchored"
        lengths = sorted(set(profile["lengths"]) | ({32} if anchored else set()))
        for t in lengths:
            horizons = set(profile["horizons"]) if t in profile["lengths"] else {1}
            if t == 32 and anchored:
                horizons |= {16, 64}
            for delta in profile["displacements"] if anchored else [None]:
                if delta is not None and delta >= t:
                    continue
                label = f"{name}-t{t}" + (f"-d{delta:+d}" if delta is not None else "")
                tasks.append({"id": label, "kind": "oracle", "candidate": name, "group": group, "t": t,
                              "displacement": delta, "horizons": sorted(horizons)})
    return tasks


def _publish_queue(root, phase, tasks):
    save_json(root / "queue.json", {"phase": phase, "tasks": tasks})


def prepare(root, config, profile_name):
    profile, catalog = load_catalog(config, profile_name)
    metadata = {
        "input_hash": digest([profile_name, profile, catalog]),
        "source_hash": source_hash(), "profile_name": profile_name,
        "profile": profile, "catalog": catalog, "torch": str(torch.__version__),
    }
    lockfile = Path(__file__).resolve().parents[3] / "uv.lock"
    if lockfile.is_file():
        metadata["lock_hash"] = hashlib.sha256(lockfile.read_bytes()).hexdigest()
    revisions = root.parent.parent / "README.md"
    if revisions.is_file():
        metadata["cluster_provenance"] = revisions.read_text(encoding="utf-8")
    with lock(root / "control.lock"):
        path = root / "suite.json"
        if path.exists():
            existing = read(path)
            if any(existing.get(key) != metadata.get(key) for key in ("input_hash", "source_hash", "torch", "lock_hash")):
                raise ValueError("suite inputs changed; use a new suite ID")
        else:
            save_json(path, metadata)
        if not (root / "queue.json").exists():
            _publish_queue(root, "oracle", _oracle_tasks(profile, catalog))
    return {"suite": root.name, "profile": profile_name, "input_hash": metadata["input_hash"]}


def _suite(root):
    metadata = read(root / "suite.json")
    if metadata["source_hash"] != source_hash() or metadata["torch"] != str(torch.__version__):
        raise ValueError("suite source or Torch version changed; use the original environment or a new suite ID")
    return metadata


def _fit_task(profile, phase, dataset, arch, rank, config, seed_index, size, *, validation_size=None):
    group = dataset.get("cell_id", dataset["group"])
    validation_stream = "validation-final" if validation_size is not None else "validation"
    return {
        "id": f"{phase}-{group}-{arch}-{rank}-{size}-{seed_index}", "kind": "fit",
        "dataset": dataset, "architecture": arch, "rank": rank, "config": config,
        "seed": stream_seed(profile["seed"], f"model:{group}:{phase if phase in ('search', 'repeat') else 'scaling'}:{seed_index}"),
        "data_seed": profile["seed"], "train_size": size, "validation_stream": validation_stream,
        "validation_size": profile["validation_size"] if validation_size is None else validation_size,
    }


def _fit(root, path, task, profile, device, should_stop):
    dataset = task["dataset"]
    intent = _build_experiment(dataset["intent"], device=device, dtype=torch.float64)
    training = get_cohort(root, dataset, profile, "train", max([profile["train_size"], *profile["scaling_sizes"]]))
    stream = task["validation_stream"]
    validation = get_cohort(root, dataset, profile, stream, task["validation_size"])
    reference = get_reference(root, dataset, profile, stream, validation, intent, device, gains=True)
    return train_trial(path, task, profile, device, training, validation, reference, intent, should_stop)


def _evaluate_saved(root, path, task, profile, device):
    fit = task["fit"]
    dataset = fit["dataset"]
    model, intent = load_model(root, fit, profile, device)
    stream = task["kind"]
    cohort = get_cohort(root, dataset, profile, stream, task["size"])
    reference = get_reference(root, dataset, profile, stream, cohort, intent, device, gains=True)
    metrics, episodes = evaluate(model, intent, cohort, reference, dataset, profile, stream, device, rollouts=True)
    save_tensor(path / "episodes.pt", episodes)
    return {"metrics": metrics}


def _execute(root, path, task, metadata, device, should_stop):
    profile = metadata["profile"]
    kind = task["kind"]
    if kind == "oracle":
        spec = metadata["catalog"][task["candidate"]]
        if task["displacement"] is not None:
            spec = {**spec, "displacement": task["displacement"]}
        return oracle_sweep(spec, task, profile, device)
    if kind == "fit":
        return _fit(root, path, task, profile, device, should_stop)
    if kind == "benchmark":
        return benchmark(root, task["fits"], profile, device)
    return _evaluate_saved(root, path, task, profile, device)


def work(root, kind, device, limit=None, *, expected_phase=None):
    metadata = _suite(root)
    queue = read(root / "queue.json")
    if expected_phase is not None and queue["phase"] != expected_phase:
        return {"phase": queue["phase"], "completed_here": 0, "at_deadline": False}
    job = os.environ.get("SLURM_JOB_ID")
    deadline = int(os.environ.get("SLURM_JOB_END_TIME", "0"))
    should_stop = lambda: bool(deadline and deadline - time() < 300)
    finished = 0
    for task in queue["tasks"]:
        if should_stop() or (limit is not None and finished >= limit):
            break
        if kind != "all" and (task["kind"] == "oracle") != (kind == "oracle"):
            continue
        path = root / "tasks" / task["id"]
        result, owner = path / "result.json", path / "owner.json"
        if result.exists():
            continue
        with lock(path / "claim.lock", wait=False) as claimed:
            if not claimed or result.exists() or (owner.exists() and job_active(read(owner)["job"])):
                continue
            save_json(owner, {"job": job, "pid": os.getpid()})
            print(f"Running {task['id']} on {device}", flush=True)
            try:
                outputs = _execute(root, path, task, metadata, device, should_stop)
            except TrialDiverged as error:
                if queue["phase"] != "search" and metadata.get("mode") != "predictor":
                    raise
                outputs = {"status": "diverged", "error": str(error)}
            if outputs is None:
                break
            save_json(result, {"task": task, "task_hash": digest(task), "device": str(device), **outputs})
            owner.unlink(missing_ok=True)
            finished += 1
    return {"phase": queue["phase"], "completed_here": finished, "at_deadline": should_stop()}


def _phase_results(root, tasks):
    results = []
    for task in tasks:
        path = root / "tasks" / task["id"] / "result.json"
        if path.exists():
            result = read(path)
            if result["task_hash"] != digest(task):
                raise ValueError(f"result does not match {task['id']}")
            results.append(result)
    return results


def _finish(root, stage3, status):
    stage3["status"] = status
    save_json(root / "stage3.json", stage3)
    report = {
        "status": status, "profile": read(root / "suite.json")["profile_name"],
        "stage1": read(root / "stage1.json"), "stage2": read(root / "stage2.json"),
        "stage3": stage3,
    }
    save_json(root / "report.json", report)
    return "done", []


def _after_oracle(root, results, metadata):
    profile = metadata["profile"]
    smoke = metadata["profile_name"] == "smoke"
    rows = [row for result in results for row in result["rows"]]
    selection_rows = [row for row in rows if row["t"] in profile["lengths"]]
    selected = select_datasets(selection_rows, GROUPS, profile["horizons"], smoke)
    for row in rows:
        row.setdefault("failures", ["diagnostic_only"])
    reporting.oracle_reports(root, rows)
    datasets = []
    for row in selected:
        spec = metadata["catalog"][row["candidate"]]
        if row["displacement"] is not None:
            spec = {**spec, "displacement": row["displacement"]}
        datasets.append({**row, "intent": spec})
    missing = [group for group in GROUPS if group not in {row["group"] for row in datasets}]
    state = {"datasets": datasets, "missing_groups": missing, "smoke_fixture": smoke, "passed": not missing}
    save_json(root / "stage1.json", state)
    if missing:
        save_json(root / "report.json", {"status": "stage1_failed", "stage1": state})
        return "blocked", []
    return "search", [
        _fit_task(profile, "search", ds, arch, index, config, 0, profile["train_size"])
        for ds in datasets for arch in ARCHITECTURES
        for index, config in enumerate(search_configs(arch, ds["displacement"] is not None, profile, ds["group"]))
    ]


def _after_search(root, results, metadata):
    profile = metadata["profile"]
    tasks, incomplete = [], []
    reporting.write_table(root / "search.csv", [
        {"task": r["task"]["id"], "group": r["task"]["dataset"]["group"],
         "architecture": r["task"]["architecture"], "status": r.get("status", "complete"), **r.get("metrics", {})}
        for r in results
    ])
    for group in GROUPS:
        for arch in ARCHITECTURES:
            runs = [r for r in results if r["task"]["dataset"]["group"] == group
                    and r["task"]["architecture"] == arch and "metrics" in r]
            if len(runs) < profile["repeat_top"]:
                incomplete.append({"group": group, "architecture": arch, "completed": len(runs)})
                continue
            runs.sort(key=lambda r: (r["metrics"]["kl"], r["task"]["id"]))
            for run in runs[:profile["repeat_top"]]:
                fit = run["task"]
                tasks.extend(_fit_task(profile, "repeat", fit["dataset"], arch, fit["rank"], fit["config"], seed,
                                       profile["train_size"]) for seed in range(profile["seeds"]))
    if incomplete:
        stage2 = {"unresolved": "fewer successful search trials than the required repeat count", "groups": incomplete}
        save_json(root / "stage2.json", stage2)
        save_json(root / "report.json", {"status": "unresolved", "stage1": read(root / "stage1.json"), "stage2": stage2})
        return "blocked", []
    return "repeat", tasks


def _after_repeat(root, results, metadata):
    profile = metadata["profile"]
    candidates = {}
    for run in results:
        task = run["task"]
        group = (task["dataset"]["group"], task["architecture"])
        candidate = candidates.setdefault(group, {}).setdefault(task["rank"], {
            "id": task["rank"], "config": task["config"], "parameters": run["metrics"]["parameters"],
            "scores": [], "dataset": task["dataset"], "architecture": task["architecture"], "runs": [],
        })
        candidate["scores"].append(run["metrics"]["kl"])
        candidate["runs"].append(task["id"])
    finalists = [one_standard_error(list(runs.values())) for runs in candidates.values()]
    save_json(root / "stage2.json", {"finalists": finalists, "candidates": [item for group in candidates.values()
                                                                            for item in group.values()]})
    return "scale", [
        _fit_task(profile, "scale", fit["dataset"], fit["architecture"], fit["id"], fit["config"], seed, size)
        for fit in finalists for size in profile["scaling_sizes"] for seed in range(profile["seeds"])
    ]


def _metrics(runs):
    return {metric: (mean(run["metrics"][metric] for run in runs)
                     if all(run["metrics"][metric] is not None for run in runs) else None)
            for metric in ("prefix_kl", "clarified_kl", "kl", "violation", "spearman", "mae")}


def _after_scale(root, results, metadata):
    profile = metadata["profile"]
    sizes = profile["scaling_sizes"]
    stage3 = {"groups": {}, "validation_size": None, "test_size": None}
    tasks, rows = [], []
    for group in GROUPS:
        group_runs = [r for r in results if r["task"]["dataset"]["group"] == group]
        dataset = group_runs[0]["task"]["dataset"]
        curves = {arch: {} for arch in ARCHITECTURES}
        for arch in ARCHITECTURES:
            for size in sizes:
                runs = [r for r in group_runs if r["task"]["architecture"] == arch and r["task"]["train_size"] == size]
                metrics = _metrics(runs)
                curves[arch][size] = metrics["kl"]
                rows.append({"group": group, "architecture": arch, "size": size, **metrics})
        low, high = operating_points(list(curves.values()), sizes, dataset["specification"])
        if (low is None or high is None) and metadata["profile_name"] == "smoke":
            low, high = sizes[0], sizes[1]
        entry = {"n_low": low, "n_high": high, "architecture": None}
        stage3["groups"][group] = entry
        if low is None or high is None:
            entry["unresolved"] = "no supported low/high operating points"
            continue
        for run in group_runs:
            fit = run["task"]
            if fit["train_size"] == high:
                tasks.append({"id": "size-" + fit["id"], "kind": "sizing", "fit": fit, "size": profile["pool_size"]})
    reporting.scaling_reports(root, rows)
    if not tasks:
        return _finish(root, stage3, "unresolved")
    save_json(root / "stage3-progress.json", stage3)
    return "sizing", tasks


def _after_sizing(root, results, metadata):
    profile = metadata["profile"]
    stage3 = read(root / "stage3-progress.json")
    eligible = set(profile["split_sizes"])
    grouped = {}
    for run in results:
        fit = run["task"]["fit"]
        grouped.setdefault((fit["dataset"]["group"], fit["architecture"]), []).append(run)
    for (group, arch), runs in grouped.items():
        samples = [torch.load(root / "tasks" / run["task"]["id"] / "episodes.pt", weights_only=True) for run in runs]
        avg = {key: torch.stack([sample[key] for sample in samples]).mean(dim=0) for key in ("kl", "violation")}
        records = split_intervals(avg["kl"], avg["violation"], profile, f"{group}:{arch}")
        stage3["groups"][group].setdefault("split_intervals", {})[arch] = records
        eligible &= {record["size"] for record in records if record["passes"]}
    if not eligible and metadata["profile_name"] == "smoke":
        eligible.add(profile["split_sizes"][0])
    if not eligible:
        stage3["unresolved"] = "no common validation size meets the KL confidence interval criterion"
        return _finish(root, stage3, "unresolved")
    validation_size = min(eligible)
    stage3.update(validation_size=validation_size, test_size=2 * validation_size)
    save_json(root / "stage3-progress.json", stage3)
    return "refit", [
        _fit_task(profile, "refit", fit["dataset"], fit["architecture"], fit["id"], fit["config"], seed,
                  stage3["groups"][fit["dataset"]["group"]]["n_high"], validation_size=validation_size)
        for fit in read(root / "stage2.json")["finalists"]
        if (fit["dataset"]["group"], fit["architecture"]) in grouped
        for seed in range(profile["seeds"])
    ]


def _after_refit(root, results):
    stage3 = read(root / "stage3-progress.json")
    tasks = []
    for group, entry in stage3["groups"].items():
        if "unresolved" in entry:
            continue
        fits = {arch: sorted([r for r in results if r["task"]["dataset"]["group"] == group
                              and r["task"]["architecture"] == arch], key=lambda r: r["task"]["id"])
                for arch in ARCHITECTURES}
        entry["validation_metrics"] = {arch: _metrics(runs) for arch, runs in fits.items()}
        entry["refits"] = {arch: [r["task"] for r in runs] for arch, runs in fits.items()}
        tasks.append({"id": f"benchmark-{group}", "kind": "benchmark", "group": group,
                      "fits": [runs[0]["task"] for runs in fits.values()]})
    save_json(root / "stage3-progress.json", stage3)
    return "benchmark", tasks


def _after_benchmark(root, results, metadata):
    stage3 = read(root / "stage3-progress.json")
    tasks = []
    for run in results:
        entry = stage3["groups"][run["task"]["group"]]
        specification = run["task"]["fits"][0]["dataset"]["specification"]
        latency = run["latency_ms"]
        winner, failures = architecture_choice(entry["validation_metrics"], latency, specification)
        if winner is None and metadata["profile_name"] == "smoke":
            winner = min(ARCHITECTURES, key=lambda arch: entry["validation_metrics"][arch]["kl"])
        entry.update(architecture=winner, gate_failures=failures, latency_ms=latency, benchmark_device=run["device"])
        if winner is None:
            entry["unresolved"] = "no architecture passed all validation gates"
            continue
        tasks.extend({"id": "test-" + fit["id"], "kind": "test", "fit": fit, "size": stage3["test_size"]}
                     for fit in entry["refits"][winner])
    if not tasks:
        return _finish(root, stage3, "unresolved")
    save_json(root / "stage3-progress.json", stage3)
    return "test", tasks


def collect(root):
    metadata = _suite(root)
    with lock(root / "control.lock"):
        queue = read(root / "queue.json")
        phase = queue["phase"]
        if phase in ("blocked", "done"):
            return {"phase": phase}
        results = _phase_results(root, queue["tasks"])
        if len(results) != len(queue["tasks"]):
            return {"phase": phase, "finished": len(results), "total": len(queue["tasks"])}
        save_json(root / "manifests" / f"{phase}.json", {"phase": phase, "results": [r["task"]["id"] for r in results]})
        if phase == "oracle":
            next_phase, tasks = _after_oracle(root, results, metadata)
        elif phase == "search":
            next_phase, tasks = _after_search(root, results, metadata)
        elif phase == "repeat":
            next_phase, tasks = _after_repeat(root, results, metadata)
        elif phase == "scale":
            next_phase, tasks = _after_scale(root, results, metadata)
        elif phase == "sizing":
            next_phase, tasks = _after_sizing(root, results, metadata)
        elif phase == "refit":
            next_phase, tasks = _after_refit(root, results)
        elif phase == "benchmark":
            next_phase, tasks = _after_benchmark(root, results, metadata)
        else:
            stage3 = read(root / "stage3-progress.json")
            for group, entry in stage3["groups"].items():
                runs = [r for r in results if r["task"]["fit"]["dataset"]["group"] == group]
                if runs:
                    entry["test_metrics"] = _metrics(runs)
            status = "unresolved" if any("unresolved" in e for e in stage3["groups"].values()) else "complete"
            next_phase, tasks = _finish(root, stage3, status)
        _publish_queue(root, next_phase, tasks)
        return {"phase": next_phase, "tasks": len(tasks)}
