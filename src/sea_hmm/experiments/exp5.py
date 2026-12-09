"""Experiment 5. Train member pools and measure uncertainty across N and M."""

import argparse
from dataclasses import asdict, dataclass
from itertools import groupby, product
from math import isfinite
from pathlib import Path

import torch

from ..config import _read_yaml
from ..selection import reporting
from ..selection.convergence import BaseCase, load_base_cases
from ..selection.oracle import predict
from ..selection.predictors import spearman
from ..selection.storage import digest, lock, read, save_json
from . import exp2
from .data import episode_batches, random_stream
from .ensemble import load_artifact, prefix_scores, publish_artifact, train_member
from .exp2b import OBJECTIVE

SEED = 42
PRODUCTION = exp2.Profile((200, 500, 1_000, 5_000, 20_000, 100_000), 100, 128, 1024, 1024, 128)
SMOKE = exp2.Profile((16, 32), 1, 8, 20, 20, 4)
SMOKE_CASES = ("anchored_mess3", "static_gaussian_dynamics_only")
ENSEMBLE_SIZES = (2, 3, 5, 8, 12, 20, 40)
SMOKE_ENSEMBLE_SIZES = (2, 3, 4)
RISKS = ("ensemble_kl", "member_kl")


@dataclass(frozen=True)
class Suite:
    root: Path
    cases: dict[str, BaseCase]
    models: dict[str, dict]
    profile: str
    seed: int = SEED

    @property
    def settings(self) -> exp2.Profile:
        return SMOKE if self.profile == "smoke" else PRODUCTION

    @property
    def sizes(self) -> tuple[int, ...]:
        return SMOKE_ENSEMBLE_SIZES if self.profile == "smoke" else ENSEMBLE_SIZES

    @property
    def repetitions(self) -> int:
        return 6 if self.profile == "smoke" else 100

    def cells(self) -> list[exp2.Cell]:
        # Start the most expensive sizes first to reduce the tail of the queue.
        return [
            exp2.Cell(case, model, size, self.sizes[-1])
            for size, case, model in product(reversed(self.settings.sizes), self.cases, exp2.MODELS)
        ]

    def design(self) -> dict:
        return {
            "version": 1, "objective": OBJECTIVE, "profile": self.profile, "seed": self.seed,
            "settings": asdict(self.settings), "sizes": self.sizes, "subset_repetitions": self.repetitions,
            "cases": {name: asdict(case) for name, case in self.cases.items()}, "models": self.models,
        }

    def identity(self) -> str:
        return digest(self.design())

    def prepare(self) -> None:
        path = self.root / "design.json"
        with lock(path.with_suffix(".lock")):
            if path.is_file():
                self.verify()
            else:
                save_json(path, {"identity": self.identity(), "design": self.design()})

    def verify(self) -> None:
        path = self.root / "design.json"
        if not path.is_file():
            raise ValueError(f"missing Experiment 5 suite design in {self.root}")
        manifest = read(path)
        if not (manifest["identity"] == self.identity() == digest(manifest["design"])):
            raise ValueError(f"incompatible Experiment 5 suite design in {self.root}")

    def config(self, cell, device="cpu"):
        return exp2.cell_config(
            self.cases[cell.process], cell, self.models[cell.model], self.profile, self.seed,
            self.root, "training", device, settings=self.settings,
        )

    def member_path(self, cell, member):
        return self.root / cell.path / f"member-{member:02d}.pt"

    def member_identity(self, cell, member):
        return digest({"suite": self.identity(), "cell": asdict(cell), "member": member})

    def load_member(self, cell, member):
        return load_artifact(self.member_path(cell, member), self.member_identity(cell, member))


def load_suite(root, config_root, profile, seed=SEED):
    cases = load_base_cases(config_root, names=SMOKE_CASES if profile == "smoke" else None)
    models = {model: _read_yaml(config_root / "models" / "base" / f"{model}.yaml") for model in exp2.MODELS}
    return Suite(root.resolve(), {case.name: case for case in cases}, models, profile, seed)


def work(suite: Suite, device: str, *, limit: int | None = None) -> int:
    suite.prepare()
    completed = 0
    for cell in suite.cells():
        def run(member):
            config, pool = suite.config(cell, device)
            intent = suite.cases[cell.process].build()
            train, val, test = exp2.fixed_splits(intent, config, pool)
            return train_member(
                intent, config, train, val, member, f"exp5:{cell.model}:{cell.train_size}",
                prediction_splits={"validation": val, "test": test},
            )

        for member in range(cell.members):
            path = suite.member_path(cell, member)
            if publish_artifact(path, suite.member_identity(cell, member), lambda: run(member)):
                completed += 1
                if completed == limit:
                    return completed
    return completed


def member_subsets(suite: Suite, cell: exp2.Cell):
    rng = random_stream(suite.seed, f"exp5:subsets:{cell.process}:{cell.model}:{cell.train_size}")
    for size in suite.sizes:
        if size == cell.members:
            yield size, 0, list(range(size))
        else:
            for draw in range(suite.repetitions):
                yield size, draw, torch.randperm(cell.members, generator=rng)[:size].sort().values.tolist()


def _metrics(scores):
    bald = scores["bald"]
    return {
        **{key: float(scores[key].mean()) for key in ("bald", *RISKS)},
        **{f"spearman_{risk}": spearman(bald, scores[risk]) for risk in RISKS},
        **{f"signed_error_{risk}": float((bald - scores[risk]).mean()) for risk in RISKS},
    }


def _mean(values):
    finite = [value for value in values if value is not None]
    return sum(finite) / len(finite) if finite else None


def select_size(rows, sizes):
    by_size = {row["members"]: row for row in rows}
    reference = by_size[sizes[-1]]["spearman_member_kl"]
    if reference is None or reference <= 0:
        return sizes[-1], "nonpositive_or_undefined_full_pool_spearman"
    for size in sizes[:-1]:
        row = by_size[size]
        correlation = row["spearman_member_kl"]
        cv = row["bald_cv"]
        if (correlation is not None and row["defined_member_correlations"] == row["draws"]
                and correlation >= .98 * reference and cv is not None and cv < .05):
            return size, None
    return sizes[-1], "no_smaller_size_qualified"


def _size_summary(rows, bald):
    means = torch.tensor([row["bald"] for row in rows], dtype=torch.float64)
    variance = 0.0 if len(rows) == 1 else float(means.var(unbiased=True))
    prefix_variance = 0.0 if len(rows) == 1 else float(torch.stack(bald).var(dim=0, unbiased=True).mean())
    result = {name: _mean(row[name] for row in rows) for name in _metrics_fields()}
    result.update(
        draws=len(rows), defined_member_correlations=sum(row["spearman_member_kl"] is not None for row in rows),
        defined_ensemble_correlations=sum(row["spearman_ensemble_kl"] is not None for row in rows),
        bald_cv=variance**.5 / result["bald"] if result["bald"] > 0 else None,
        variance_mean_bald=variance, mean_prefix_bald_variance=prefix_variance,
        ensemble_kl_over_bald=result["ensemble_kl"] / result["bald"] if result["bald"] > 0 else None,
    )
    return result


def _metrics_fields():
    return ("bald", *RISKS, *(f"{metric}_{risk}" for metric in ("spearman", "signed_error") for risk in RISKS))


def summarize_cell(suite, cell, split):
    config, pool = suite.config(cell)
    intent = suite.cases[cell.process].build()
    _, validation, test = exp2.fixed_splits(intent, config, pool)
    episodes = validation if split == "validation" else test
    t, = config.data.prefix_lengths
    truth = torch.cat([
        predict(intent, batch.observations[:, :t].contiguous(), batch.anchors)
        for batch in episode_batches(episodes, config.evaluation.batch_size)
    ])
    predictions = torch.stack([suite.load_member(cell, i)["predictions"][split] for i in range(cell.members)], dim=1)
    if predictions.shape != (len(episodes), cell.members, truth.shape[-1]) or not torch.isfinite(predictions).all():
        raise ValueError(f"invalid {split} predictions for {cell.path}")
    keys = {"process": cell.process, "architecture": cell.model, "train_size": cell.train_size, "split": split}
    all_rows, summaries = [], []
    for size, subsets in groupby(member_subsets(suite, cell), key=lambda subset: subset[0]):
        size_rows, bald = [], []
        for _, draw, indices in subsets:
            scores = prefix_scores(predictions[:, indices], truth)
            size_rows.append({**keys, "members": size, "draw": draw, "member_ids": " ".join(map(str, indices)),
                              **_metrics(scores)})
            bald.append(scores["bald"])
        factor = 1 / size - 1 / cell.members
        summary = _size_summary(size_rows, bald)
        summaries.append({**keys, "members": size, **summary, "finite_pool_factor": factor,
                          "adjusted_prefix_variance": summary["mean_prefix_bald_variance"] / (1 - size / cell.members)
                          if factor else None})
        all_rows.extend(size_rows)
    return all_rows, summaries


def _slope(points):
    points = [(x, y) for x, y in points if isfinite(x) and isfinite(y) and x > 0 and y > 0]
    if len(points) < 2:
        return None
    x, y = torch.tensor(points, dtype=torch.float64).log().T
    x = x - x.mean()
    return float((x @ (y - y.mean())) / (x @ x))


def _reports(suite, rows):
    scaling, saturation = [], []
    for process, model in product(suite.cases, exp2.MODELS):
        test = sorted((row for row in rows if row["process"] == process and row["architecture"] == model
                       and row["split"] == "test"), key=lambda row: row["train_size"])
        full = [row for row in test if row["members"] == suite.sizes[-1]]
        scaling_row = {"process": process, "architecture": model}
        for metric in ("member_kl", "bald"):
            slope = _slope([(row["train_size"], row[metric]) for row in full])
            scaling_row[f"{metric}_gamma"] = None if slope is None else -slope
        scaling.append(scaling_row)
        reporting.line_plot(
            suite.root / "figures" / f"risk-ratio-{process}-{model}.svg",
            f"Ensemble excess risk divided by BALD for {process}, {model}", "Training episodes", "Risk ratio",
            {f"M={size}": [(row["train_size"], row["ensemble_kl_over_bald"]) for row in test
                          if row["members"] == size] for size in suite.sizes}, log_x=True,
        )
        for size in suite.settings.sizes:
            group = [row for row in test if row["train_size"] == size and row["finite_pool_factor"] > 0]
            saturation.append({"process": process, "architecture": model, "train_size": size,
                               "adjusted_variance_slope": _slope([
                                   (row["members"], row["adjusted_prefix_variance"]) for row in group
                               ])})
    reporting.write_table(suite.root / "scaling.csv", scaling)
    reporting.write_table(suite.root / "saturation.csv", saturation)


def summarize(suite: Suite) -> dict:
    suite.verify()
    missing = [str(cell.path / f"member-{member:02d}.pt") for cell in suite.cells()
               for member in range(cell.members) if not suite.member_path(cell, member).is_file()]
    if missing:
        raise ValueError(f"Experiment 5 still needs {len(missing)} members, starting with {', '.join(missing[:4])}")
    rows, summaries, selections = [], [], []
    manifest = []
    for cell in suite.cells():
        val_rows, val = summarize_cell(suite, cell, "validation")
        size, fallback = select_size(val, suite.sizes)
        test_rows, test = summarize_cell(suite, cell, "test")
        rows.extend(val_rows + test_rows)
        summaries.extend(val + test)
        selection = {"cell": asdict(cell), "selected_m": size, "fallback": fallback,
                     "validation": next(row for row in val if row["members"] == size),
                     "test": next(row for row in test if row["members"] == size)}
        config, _ = suite.config(cell)
        manifest.append({
            **selection, "cohort": str(config.data.dataset_path.relative_to(suite.root)),
            "members": [{"id": i, "path": str(suite.member_path(cell, i).relative_to(suite.root)),
                         "identity": suite.member_identity(cell, i)} for i in range(cell.members)],
        })
        selections.append({**selection["test"], "selected_m": size, "fallback": fallback})
    reporting.write_table(suite.root / "subsets.csv", rows)
    reporting.write_table(suite.root / "metrics.csv", summaries)
    reporting.write_table(suite.root / "selected.csv", selections)
    _reports(suite, summaries)
    result = {"suite_identity": suite.identity(), "cells": manifest}
    save_json(suite.root / "selection.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "prepare", "work", "summarize", "smoke"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config-root", type=Path, default=Path("cfg"))
    parser.add_argument("--profile", choices=("production", "smoke"), default="production")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and (args.limit <= 0 or args.command != "work"):
        parser.error("--limit must be positive and used with work")
    try:
        suite = load_suite(args.root, args.config_root, "smoke" if args.command == "smoke" else args.profile, args.seed)
        if args.command == "list":
            for cell in suite.cells():
                print(cell.process, cell.model, cell.train_size, cell.members, sep="\t")
        if args.command == "prepare":
            suite.prepare()
        if args.command in ("work", "smoke"):
            print(f"Published {work(suite, args.device, limit=args.limit)} member artifacts", flush=True)
        if args.command in ("summarize", "smoke"):
            summarize(suite)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
