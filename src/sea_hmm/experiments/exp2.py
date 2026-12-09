"""Run the learned-predictor and ensemble comparisons from Experiment 2."""

import argparse
import csv
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import torch
import yaml
from torch import Tensor

from ..config import _read_yaml
from ..selection.convergence import BATCH1_BASE_PROCESSES, BaseCase, load_base_cases
from ..selection.storage import digest, lock, read, save_json
from .config import RunConfig, parse_run_config
from .data import Episodes, Intent, episode_batches, load_dataset, random_stream, save_dataset, stream_seed
from .sea import _extensions, _log_predictions, entropy
from .training import train_members

MODELS = ("lstm", "transformer")
PRODUCTION_SIZES = (100, 1_000, 10_000, 100_000)
TOLERANCE = 1e-10
EVALUATION_PREFIX_BATCH = 16


@dataclass(frozen=True)
class Profile:
    sizes: tuple[int, ...]
    epochs: int
    batch_size: int
    validation_size: int
    test_size: int
    draws: int


PROFILES = {
    "production": Profile(PRODUCTION_SIZES, 100, 128, 1024, 1024, 128),
    "smoke": Profile((16, 32), 1, 8, 8, 8, 4),
    "pilot": Profile((100_000,), 1, 128, 1024, 1024, 128),
}


@dataclass(frozen=True)
class Cell:
    process: str
    model: str
    train_size: int
    members: int

    @property
    def path(self) -> Path:
        return Path("cells", self.process, self.model, f"n-{self.train_size}")


def matrix(cases: list[BaseCase], profile: str) -> list[Cell]:
    settings = PROFILES[profile]
    if profile == "pilot":
        cases = [max(cases, key=lambda case: case.prefix_length + case.lookahead)]
    return [
        Cell(case.name, model, size, 3 if size in (settings.sizes[0], settings.sizes[-1]) else 1)
        for case in cases for model in MODELS for size in settings.sizes
    ]


def cell_config(case: BaseCase, cell: Cell, base_model: dict, profile: str, seed: int, root: Path,
                attempt: str, device: str, *, settings: Profile | None = None) -> tuple[RunConfig, RunConfig]:
    settings = settings or PROFILES[profile]
    cohort_id = digest({
        "version": 1, "process": asdict(case), "seed": seed, "train_size": settings.sizes[-1],
        "validation_size": settings.validation_size, "test_size": settings.test_size,
    })
    model = base_model["model"]
    if model["type"] != cell.model:
        raise ValueError(f"{cell.model} base model declares type {model['type']!r}")
    config = parse_run_config({
        "intent": case.config, "device": device, "seed": stream_seed(seed, case.name),
        "output_dir": str(root / cell.path / attempt),
        "data": {
            "mode": "pre_generated", "dataset_path": str(root / "cohorts" / f"{case.name}-{cohort_id}.pt"),
            "prefix_lengths": [case.prefix_length], "lookahead": case.lookahead,
            "train_size": cell.train_size, "validation_size": settings.validation_size, "test_size": settings.test_size,
        },
        "model": model,
        "training": {
            **{name: value for name, value in base_model.items() if name != "model"},
            "epochs": settings.epochs, "batch_size": settings.batch_size,
            "ensemble_size": cell.members, "patience": 10,
        },
        "evaluation": {
            "modes": ["single", "ensemble"] if cell.members > 1 else ["single"],
            "continuation_method": "sample", "num_continuations": settings.draws, "batch_size": settings.batch_size,
        },
    }, root)
    pool = replace(config, device=torch.device("cpu"), data=replace(config.data, train_size=settings.sizes[-1]))
    return config, pool


def fixed_splits(intent: Intent, config: RunConfig, pool: RunConfig) -> tuple[Episodes, Episodes, Episodes]:
    path = pool.data.dataset_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with lock(path.with_suffix(".lock")):
            if not path.exists():
                save_dataset(intent, pool)
    splits = load_dataset(pool, mmap=True)
    return splits["train"].select(slice(0, config.data.train_size)), splits["validation"], splits["test"]


def estimate(log_prefix: Tensor, log_extensions: Tensor, oracle_prefix: Tensor, specification: Tensor) -> dict[str, Tensor]:
    """Score predictions shaped [prefix, member, label] and [prefix, member, draw, label]."""
    prefix = log_prefix[:, 0]
    extensions = log_extensions.exp()
    rollout_means = extensions.mean(dim=2)
    extension_entropy = entropy(extensions).mean(dim=2)
    member_gain = entropy(rollout_means) - extension_entropy
    scores = {
        "specification": specification,
        "prefix_excess_risk": -torch.where(oracle_prefix > 0, oracle_prefix * prefix, 0).sum(-1)
        - entropy(oracle_prefix),
        "direct_gain": entropy(prefix.exp()) - extension_entropy[:, 0],
        "self_consistent_gain": member_gain[:, 0],
    }
    if extensions.shape[1] > 1:
        averaged_extensions = extensions.mean(dim=1)
        mixture_entropy = entropy(averaged_extensions.mean(dim=1))
        within_gain = member_gain.mean(dim=1)
        marginal_gain = mixture_entropy - entropy(averaged_extensions).mean(dim=1)
        scores.update(
            ensemble_l1=within_gain,
            ensemble_l2=marginal_gain,
            ensemble_gap=within_gain - marginal_gain,
            epistemic_disagreement=mixture_entropy - entropy(rollout_means).mean(dim=1),
            ensemble_l1_absolute_error=(within_gain - specification).abs(),
            ensemble_l2_absolute_error=(marginal_gain - specification).abs(),
        )
    return scores


def extension_log_predictions(members, observations, lengths, anchors, shape, config):
    chunks = []
    for start in range(0, len(lengths), config.evaluation.batch_size):
        chunk = slice(start, start + config.evaluation.batch_size)
        markers = None if anchors is None else anchors[chunk]
        chunks.append(_log_predictions(members, observations[chunk], lengths[chunk], markers, config).cpu())
    return torch.cat(chunks).unflatten(0, shape).transpose(1, 2)


@torch.inference_mode()
def evaluate_cell(intent: Intent, members: list, test: Episodes, config: RunConfig, pool: RunConfig) -> dict:
    rng = random_stream(config.seed, "exp2:continuations")
    results: dict[str, list[Tensor]] = {}
    for batch in episode_batches(test, EVALUATION_PREFIX_BATCH):
        # CPU sampling uses the same RNG, batch boundaries, and HMM on every worker.
        observations, lengths, anchors, weights = _extensions(intent, batch, pool, rng, None)
        extended = extension_log_predictions(members, observations, lengths, anchors, weights.shape, config)
        prefix = _log_predictions(members, batch.observations, batch.prefix_lengths, batch.anchors, config).cpu()
        anchor_args = {} if batch.anchors is None else {"anchors": batch.anchors}
        posterior = intent.intent_posterior(batch.observations, lengths=batch.prefix_lengths, **anchor_args)
        head = intent.target_probs
        oracle = posterior @ head
        specification = entropy(oracle) - posterior @ entropy(head)
        for name, values in estimate(prefix, extended, oracle, specification).items():
            if not torch.isfinite(values).all():
                raise ValueError(f"nonfinite Experiment 2 score: {name}")
            results.setdefault(name, []).append(values)
    return {name: torch.cat(values) for name, values in results.items()}


def score_summary(scores: dict[str, Tensor]) -> dict:
    metrics = {name: float(values.mean()) for name, values in scores.items()}
    for name in ("direct", "self_consistent"):
        gain = scores[f"{name}_gain"]
        excess = gain - scores["specification"]
        violations = excess > TOLERANCE
        metrics[f"{name}_negative_rate"] = float((gain < -TOLERANCE).double().mean())
        metrics[f"{name}_violation_rate"] = float(violations.double().mean())
        metrics[f"{name}_mean_overshoot"] = float(torch.where(violations, excess, 0).mean())
        metrics[f"{name}_mean_overshoot_given_violation"] = float(excess[violations].mean()) if violations.any() else None
    return metrics


def design_id(case: BaseCase, base_model: dict, profile: str, seed: int) -> str:
    return digest({"version": 1, "process": asdict(case), "model": base_model,
                   "profile": asdict(PROFILES[profile]), "seed": seed})


def run_cell(case: BaseCase, cell: Cell, base_model: dict, profile: str, seed: int, root: Path,
             attempt: str, device: str) -> None:
    config, pool = cell_config(case, cell, base_model, profile, seed, root, attempt, device)
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=False)
    (output / "resolved.yaml").write_text(yaml.safe_dump(config.snapshot(), sort_keys=False), encoding="utf-8")
    intent = case.build()
    started = perf_counter()
    training, validation, test = fixed_splits(intent, config, pool)
    data_seconds = perf_counter() - started
    if config.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(config.device)
    started = perf_counter()
    members, history = train_members(intent, config, training, validation)
    training_seconds = perf_counter() - started
    save_json(output / "training_history.json", history)
    started = perf_counter()
    scores = evaluate_cell(intent, members, test, config, pool)
    evaluation_seconds = perf_counter() - started

    with (output / "per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("episode", "prefix_length", "anchor", *scores))
        anchors = [""] * len(test) if test.anchors is None else test.anchors.tolist()
        writer.writerows(zip(range(len(test)), test.prefix_lengths.tolist(), anchors,
                             *(values.tolist() for values in scores.values())))
    save_json(output / "metrics.json", {
        "cell": asdict(cell), "profile": profile, "design_id": design_id(case, base_model, profile, seed),
        "episodes": len(test), "horizon": case.lookahead, "draws": config.evaluation.num_continuations,
        "tolerance_nats": TOLERANCE, "scores": score_summary(scores),
        "timing_seconds": {"data": data_seconds, "training": training_seconds, "evaluation": evaluation_seconds},
        "peak_cuda_mib": (torch.cuda.max_memory_allocated(config.device) / 2**20
                          if config.device.type == "cuda" else None),
    })
    print(f"Metrics written to {output / 'metrics.json'}", flush=True)


def completed_attempt(cell: Cell, expected: str, profile: str, root: Path) -> dict | None:
    attempts = sorted((root / cell.path).glob("*/metrics.json"),
                      key=lambda path: (path.stat().st_mtime_ns, path.parent.name), reverse=True)
    for path in attempts:
        metrics = read(path)
        if (metrics.get("design_id") != expected or metrics.get("cell") != asdict(cell)
                or metrics.get("profile") != profile):
            continue
        artifacts = ["resolved.yaml", "per_episode.csv", "training_history.json"]
        artifacts.extend(f"checkpoints/member_{member}.pt" for member in range(cell.members))
        if all((path.parent / artifact).is_file() for artifact in artifacts):
            return {"metrics_path": str(path.relative_to(root)), **metrics}
    return None


def run_process(cells: list[Cell], case: BaseCase, base_model: dict, profile: str, seed: int,
                root: Path, attempt: str, device: str) -> None:
    expected = design_id(case, base_model, profile, seed)
    for cell in cells:
        directory = root / cell.path
        directory.mkdir(parents=True, exist_ok=True)
        with lock(directory / ".run.lock"):
            completed = completed_attempt(cell, expected, profile, root)
            if completed is not None:
                print(f"Using completed {completed['metrics_path']}", flush=True)
                continue
            run_cell(case, cell, base_model, profile, seed, root, attempt, device)


def summarize(cells: list[Cell], cases: dict, models: dict, profile: str, seed: int, root: Path) -> dict:
    completed, missing = [], []
    for cell in cells:
        expected = design_id(cases[cell.process], models[cell.model], profile, seed)
        result = completed_attempt(cell, expected, profile, root)
        if result is None:
            missing.append(asdict(cell))
        else:
            completed.append(result)
    summary = {"profile": profile, "seed": seed, "expected_cells": len(cells), "completed": completed,
               "missing": missing, "status": "incomplete" if missing else "complete"}
    save_json(root / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=Path("cfg"))
    parser.add_argument("--profile", choices=PROFILES, default="production")
    parser.add_argument("--seed", type=int, default=42)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List process, model, training size, and ensemble size as TSV")
    for command in ("run", "run-process", "smoke", "summarize"):
        sub = commands.add_parser(command)
        sub.add_argument("--root", type=Path, required=True)
        if command != "summarize":
            sub.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
            sub.add_argument("--attempt", required=True)
        if command in ("run", "run-process"):
            sub.add_argument("process")
            sub.add_argument("model", choices=MODELS)
        if command == "run":
            sub.add_argument("train_size", type=int)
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

        models = {name: _read_yaml(args.config_root / "models" / "base" / f"{name}.yaml") for name in MODELS}
        root = args.root.resolve()
        if args.command != "summarize":
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.attempt):
                raise ValueError("attempt must begin with a letter or digit and contain only letters, digits, ., _, or -")
            if args.command in ("run", "run-process"):
                selected = [cell for cell in cells if (cell.process, cell.model) == (args.process, args.model)]
                if args.command == "run":
                    selected = [cell for cell in selected if cell.train_size == args.train_size]
                if not selected:
                    raise ValueError(f"requested configuration is absent from the {profile} matrix")
            else:
                selected = cells
            if args.command == "run-process":
                run_process(selected, cases[args.process], models[args.model], profile,
                            args.seed, root, args.attempt, args.device)
            else:
                for cell in selected:
                    run_cell(cases[cell.process], cell, models[cell.model], profile,
                             args.seed, root, args.attempt, args.device)
        if args.command in ("smoke", "summarize"):
            summary = summarize(cells, cases, models, profile, args.seed, root)
            print(f"{len(summary['completed'])}/{len(cells)} cells complete. Summary at {root / 'summary.json'}")
            if summary["missing"]:
                raise SystemExit(1)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
