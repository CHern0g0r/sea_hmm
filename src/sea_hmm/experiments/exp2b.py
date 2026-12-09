"""Train on uniformly sampled input lengths and evaluate every lookahead horizon."""

import argparse
import csv
import re
from dataclasses import asdict, replace
from itertools import chain
from math import sqrt
from pathlib import Path
from time import perf_counter

import torch
import yaml

from ..config import _read_yaml
from ..selection import reporting
from ..selection.convergence import (
    BATCH1_BASE_PROCESSES,
    checkpoint_posteriors,
    load_base_cases,
    prefix_belief,
    prefix_intent_posterior,
)
from ..selection.oracle import kl
from ..selection.storage import digest, lock, save_json
from . import exp2
from .data import episode_batches, load_dataset, random_stream
from .sea import _extensions, _log_mean, _log_predictions, entropy
from .tracking import new_session
from .training import sampled_lookaheads, train_members

OBJECTIVE = "uniform_lookahead_one_view"
PROFILES = {**exp2.PROFILES, "production": replace(exp2.PROFILES["production"], sizes=(100, 100_000))}
PILOT_PROCESSES = {"anchored_gaussian", "anchored_mess3"}
GAINS = ("direct_gain", "self_consistent_gain", "ensemble_l1", "ensemble_l2")


def matrix(cases, profile):
    return [
        exp2.Cell(case.name, model, size, 3)
        for case in cases if profile != "pilot" or case.name in PILOT_PROCESSES
        for model in exp2.MODELS for size in PROFILES[profile].sizes
    ]


def design_id(case, base_model, profile, seed):
    return digest({"version": 1, "objective": OBJECTIVE, "process": asdict(case), "model": base_model,
                   "profile": asdict(PROFILES[profile]), "seed": seed})


def score_horizon(prefix, extensions, oracle_prefix, oracle_extensions, specification):
    scores = exp2.estimate(prefix, extensions, oracle_prefix, specification)
    del scores["prefix_excess_risk"]
    scores.update(
        single_kl=kl(oracle_extensions, extensions[:, 0]).mean(dim=1),
        ensemble_kl=kl(oracle_extensions, _log_mean(extensions, dim=1)).mean(dim=1),
        oracle_gain=kl(oracle_extensions, oracle_prefix[:, None].log()).mean(dim=1),
    )
    scores["oracle_gap"] = specification - scores["oracle_gain"]
    return scores


@torch.inference_mode()
def evaluate_cell(intent, members, test, config, pool):
    """Use Exp2's suffix stream and incrementally filter the same paths at every horizon."""
    rng = random_stream(config.seed, "exp2:continuations")
    t, = config.data.prefix_lengths
    k = config.data.lookahead
    results = [{} for _ in range(k + 1)]
    head = intent.target_probs
    head_entropy = entropy(head)
    for index, batch in enumerate(episode_batches(test, exp2.EVALUATION_PREFIX_BATCH), start=1):
        flat, full_lengths, anchors, weights = _extensions(intent, batch, pool, rng, None)
        suffixes = flat.unflatten(0, weights.shape)[:, :, t:]
        observations = batch.observations[:, :t].contiguous()
        belief = prefix_belief(intent, observations)
        posterior = prefix_intent_posterior(intent, observations, belief)
        oracle_prefix = posterior @ head
        specification = entropy(oracle_prefix) - posterior @ head_entropy
        prefix = _log_predictions(members, observations, batch.prefix_lengths, batch.anchors, config).cpu()
        checkpoints = checkpoint_posteriors(intent, belief, suffixes, tuple(range(1, k + 1)))
        references = chain((oracle_prefix[:, None],), (point.intent @ head for point in checkpoints))
        for horizon, oracle_extensions in enumerate(references):
            if horizon == 0:
                extensions = prefix.unsqueeze(2)
            else:
                lengths = full_lengths - (k - horizon)
                extensions = exp2.extension_log_predictions(members, flat, lengths, anchors, weights.shape, config)
            scores = score_horizon(prefix, extensions, oracle_prefix, oracle_extensions, specification)
            for name, values in scores.items():
                if not torch.isfinite(values).all():
                    raise ValueError(f"nonfinite exp2b score at horizon {horizon}: {name}")
                results[horizon].setdefault(name, []).append(values)
        if index % 16 == 0:
            print(f"Evaluated {min(index * exp2.EVALUATION_PREFIX_BATCH, len(test))}/{len(test)} prefixes", flush=True)
    return [{name: torch.cat(batches) for name, batches in result.items()} for result in results]


def horizon_summary(scores):
    result = {name: float(values.mean()) for name, values in scores.items()}
    specification = scores["specification"]
    result["oracle_recovery"] = (
        result["oracle_gain"] / result["specification"] if result["specification"] > exp2.TOLERANCE else None
    )
    for name in GAINS:
        gain = scores[name]
        oracle_delta = gain - scores["oracle_gain"]
        excess = gain - specification
        overshoot = excess > exp2.TOLERANCE
        result.update({
            f"{name}_oracle_bias": float(oracle_delta.mean()),
            f"{name}_oracle_mae": float(oracle_delta.abs().mean()),
            f"{name}_specification_mae": float((excess).abs().mean()),
            f"{name}_recovery": (
                result[name] / result["specification"] if result["specification"] > exp2.TOLERANCE else None
            ),
            f"{name}_negative_rate": float((gain < -exp2.TOLERANCE).double().mean()),
            f"{name}_overshoot_rate": float(overshoot.double().mean()),
            f"{name}_mean_overshoot_given_violation": float(excess[overshoot].mean()) if overshoot.any() else None,
        })
    return result


def matched_baseline(cell, case, base_model, seed, baseline_root):
    expected = exp2.design_id(case, base_model, "production", seed)
    match = exp2.completed_attempt(cell, expected, "production", baseline_root)
    baseline = exp2.PROFILES["production"]
    if match is None or (match["episodes"], match["horizon"], match["draws"]) != (
        baseline.test_size, case.lookahead, baseline.draws
    ):
        raise ValueError(f"missing compatible Experiment 2 endpoint cell {cell.path} in {baseline_root}")
    return (baseline_root / match["metrics_path"]).with_name("per_episode.csv")


def paired_endpoints(path, test, scores):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    anchors = [""] * len(test) if test.anchors is None else list(map(str, test.anchors.tolist()))
    reference = scores[0]["specification"]
    identity = [(str(i), str(t), a) for i, (t, a) in enumerate(zip(test.prefix_lengths.tolist(), anchors))]
    if [(row["episode"], row["prefix_length"], row["anchor"]) for row in rows] != identity:
        raise ValueError(f"Experiment 2 prefix identities differ in {path}")
    original_spec = reference.new_tensor([float(row["specification"]) for row in rows])
    if not torch.allclose(reference, original_spec, atol=exp2.TOLERANCE, rtol=0):
        raise ValueError(f"Experiment 2 oracle prefixes differ in {path}")
    comparison = []
    metrics = [(0, "single_kl", "prefix_excess_risk")] + [(len(scores) - 1, name, name) for name in GAINS]
    for horizon, metric, original_name in metrics:
        current = scores[horizon][metric]
        original = current.new_tensor([float(row[original_name]) for row in rows])
        delta = current - original
        comparison.append({
            "horizon": horizon, "metric": metric, "exp2": float(original.mean()), "exp2b": float(current.mean()),
            "paired_delta": float(delta.mean()), "paired_se": float(delta.std(unbiased=False) / sqrt(len(delta))),
        })
    return comparison


def run_cell(case, cell, base_model, profile, seed, root, attempt, device, baseline_root):
    config, pool = exp2.cell_config(case, cell, base_model, profile, seed, root, attempt, device,
                                   settings=PROFILES[profile])
    config = replace(config, tensorboard=replace(config.tensorboard, enabled=True))
    baseline = None
    started = perf_counter()
    intent = case.build()
    if profile == "smoke":
        training, validation, test = exp2.fixed_splits(intent, config, pool)
    else:
        dataset = baseline_root / "cohorts" / pool.data.dataset_path.name
        pool = replace(pool, data=replace(pool.data, dataset_path=dataset))
        config = replace(config, data=replace(config.data, dataset_path=dataset))
        if profile == "production":
            baseline = matched_baseline(cell, case, base_model, seed, baseline_root)
        splits = load_dataset(pool, mmap=True)
        training = splits["train"].select(slice(0, cell.train_size))
        validation, test = splits["validation"], splits["test"]
    data_seconds = perf_counter() - started

    output = config.output_dir
    output.mkdir(parents=True, exist_ok=False)
    (output / "resolved.yaml").write_text(yaml.safe_dump(config.snapshot(), sort_keys=False), encoding="utf-8")
    started = perf_counter()
    members, history = train_members(intent, config, training, validation, tracking_session=new_session(config),
                                     variable_lookahead=True)
    training_seconds = perf_counter() - started
    save_json(output / "training_history.json", history)
    if config.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(config.device)
    started = perf_counter()
    scores = evaluate_cell(intent, members, test, config, pool)
    evaluation_seconds = perf_counter() - started
    comparison = [] if baseline is None else paired_endpoints(baseline, test, scores)

    with (output / "per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("horizon", "episode", "prefix_length", "anchor", *scores[0]))
        anchors = [""] * len(test) if test.anchors is None else test.anchors.tolist()
        for h, values in enumerate(scores):
            writer.writerows(zip([h] * len(test), range(len(test)), test.prefix_lengths.tolist(), anchors,
                                 *(values[name].tolist() for name in scores[0])))
    validation_draws = sampled_lookaheads(config, len(validation), "validation")
    save_json(output / "metrics.json", {
        "objective": OBJECTIVE, "cell": asdict(cell), "profile": profile,
        "design_id": design_id(case, base_model, profile, seed), "episodes": len(test),
        "draws": config.evaluation.num_continuations, "tolerance_nats": exp2.TOLERANCE,
        "horizons": [{"horizon": h, **horizon_summary(values)} for h, values in enumerate(scores)],
        "validation_lookahead_counts": torch.bincount(validation_draws, minlength=case.lookahead + 1).tolist(),
        "exp2_endpoint_comparison": comparison, "exp2_baseline_scores": None if baseline is None else str(baseline),
        "timing_seconds": {"data": data_seconds, "training": training_seconds, "evaluation": evaluation_seconds},
        "training_peak_cuda_mib": max((row["peak_cuda_mib"] for row in history if "peak_cuda_mib" in row), default=None),
        "evaluation_peak_cuda_mib": (
            torch.cuda.max_memory_allocated(config.device) / 2**20 if config.device.type == "cuda" else None
        ),
    })
    print(f"Metrics written to {output / 'metrics.json'}", flush=True)


def completed_cell(cell, case, base_model, profile, seed, root):
    result = exp2.completed_attempt(cell, design_id(case, base_model, profile, seed), profile, root)
    if result is None or result.get("objective") != OBJECTIVE:
        return None
    episodes = PROFILES[profile].test_size
    horizons = [row["horizon"] for row in result.get("horizons", [])]
    if result.get("episodes") != episodes or horizons != list(range(case.lookahead + 1)):
        return None
    path = (root / result["metrics_path"]).with_name("per_episode.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"horizon", "episode", "single_kl", "ensemble_kl", "oracle_gain", *GAINS} <= set(reader.fieldnames or []):
            return None
        count = 0
        for row in reader:
            if (row["horizon"], row["episode"]) != tuple(map(str, divmod(count, episodes))):
                return None
            count += 1
    return result if count == episodes * (case.lookahead + 1) else None


def summarize(cells, cases, models, profile, seed, root):
    completed, missing, horizons, comparison = [], [], [], []
    gain_labels = {"direct_gain": "Direct", "self_consistent_gain": "Self-consistent",
                   "ensemble_l1": "Within-member ensemble", "ensemble_l2": "Marginal ensemble",
                   "oracle_gain": "Finite-horizon HMM gain", "specification": "Exact specification uncertainty"}
    for cell in cells:
        result = completed_cell(cell, cases[cell.process], models[cell.model], profile, seed, root)
        if result is None:
            missing.append(asdict(cell))
            continue
        completed.append(result)
        horizons.extend({**result["cell"], **row} for row in result["horizons"])
        comparison.extend({**result["cell"], **row} for row in result["exp2_endpoint_comparison"])
        title = f"{cell.process} / {cell.model} / N={cell.train_size}"
        figures = root / "figures"
        name = f"{cell.process}-{cell.model}-{cell.train_size}"
        series = result["horizons"]
        reporting.line_plot(figures / f"{name}-gain.svg", title, "Lookahead (tokens)", "Gain (nats)", {
            label: [(row["horizon"], row[key]) for row in series] for key, label in gain_labels.items()
        }, continuous_x=True)
        reporting.line_plot(figures / f"{name}-kl.svg", title, "Lookahead (tokens)", "Oracle-to-model KL (nats)", {
            label: [(row["horizon"], row[key]) for row in series]
            for key, label in (("single_kl", "Member 0"), ("ensemble_kl", "Ensemble mean"))
        }, continuous_x=True)
    reporting.write_table(root / "horizons.csv", horizons)
    reporting.write_table(root / "exp2_endpoint_comparison.csv", comparison)
    save_json(root / "summary.json", {
        "objective": OBJECTIVE, "profile": profile, "seed": seed, "expected_cells": len(cells),
        "completed": completed, "missing": missing, "status": "incomplete" if missing else "complete",
    })
    print(f"{len(completed)}/{len(cells)} cells complete. Summary at {root / 'summary.json'}")
    return not missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=Path("cfg"))
    parser.add_argument("--profile", choices=PROFILES, default="production")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline-root", type=Path, help="Original Experiment 2 suite, including cohorts")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List process, model, training size, and ensemble size as TSV")
    for command in ("run-process", "smoke", "summarize"):
        sub = commands.add_parser(command)
        sub.add_argument("--root", type=Path, required=True)
        if command != "summarize":
            sub.add_argument("--attempt", required=True)
            sub.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
        if command == "run-process":
            sub.add_argument("process")
            sub.add_argument("model", choices=exp2.MODELS)
    args = parser.parse_args()
    try:
        if args.seed < 0:
            raise ValueError("seed must be nonnegative")
        profile = "smoke" if args.command == "smoke" else args.profile
        cases = {case.name: case for case in load_base_cases(args.config_root, names=BATCH1_BASE_PROCESSES)}
        cells = matrix(list(cases.values()), profile)
        if args.command == "list":
            for cell in cells:
                print(cell.process, cell.model, cell.train_size, cell.members, sep="\t")
            return
        models = {name: _read_yaml(args.config_root / "models" / "base" / f"{name}.yaml") for name in exp2.MODELS}
        root = args.root.resolve()
        if args.command != "summarize":
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.attempt):
                raise ValueError("attempt must begin with a letter or digit and contain only letters, digits, ., _, or -")
            baseline_root = None if args.baseline_root is None else args.baseline_root.resolve()
            if profile != "smoke" and (baseline_root is None or baseline_root == root):
                raise ValueError("Exp2b training requires a separate --baseline-root for the original Experiment 2 suite")
            selected = cells
            if args.command == "run-process":
                selected = [cell for cell in cells if (cell.process, cell.model) == (args.process, args.model)]
            if not selected:
                raise ValueError(f"requested configuration is absent from the {profile} matrix")
            for cell in selected:
                case, base_model = cases[cell.process], models[cell.model]
                with lock(root / cell.path / ".run.lock"):
                    completed = completed_cell(cell, case, base_model, profile, args.seed, root)
                    if completed is None:
                        run_cell(case, cell, base_model, profile, args.seed, root, args.attempt, args.device, baseline_root)
                    else:
                        print(f"Using completed {completed['metrics_path']}", flush=True)
        if args.command in ("smoke", "summarize") and not summarize(cells, cases, models, profile, args.seed, root):
            raise SystemExit(1)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
