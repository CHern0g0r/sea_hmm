"""Experiment 7 command line and suite orchestration."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from itertools import product
from math import isinf
from pathlib import Path
from time import perf_counter

import torch

from ..config import _read_yaml
from ..selection import reporting, residual_temperature
from ..selection.convergence import BaseCase, load_base_cases
from ..selection.storage import digest, lock, read, save_json
from . import exp2, exp7_reporting, exp7_scores
from .data import materialize_split, random_stream, stream_seed
from .ensemble import load_artifact, publish_artifact, restore_member, train_member

PROCESSES = ("anchored_mess3", "static_gaussian_mean_separated")
BINARY_SPLITS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
UNIFORM_SPLITS = (1, 2, 4, 8)
CHANNELS = {
    "anchored_mess3": (1 / 3, 0.40, 0.55, 0.70, 0.85, 0.95, 0.98),
    "static_gaussian_mean_separated": (0.0, 0.05, 0.25, 0.5, 1.0, 2.0, 3.0),
}
BASE_CHANNEL = {PROCESSES[0]: 0.85, PROCESSES[1]: 1.0}


@dataclass(frozen=True)
class Profile:
    training: exp2.Profile
    members: int
    horizons: tuple[int, ...]
    checkpoints: tuple[int, ...]
    splits: tuple[float, ...]
    temperature_prefixes: int
    temperature_draws: int
    bootstraps: int


PROFILES = {
    "production": Profile(
        exp2.Profile((200, 1_000, 5_000, 25_000, 100_000), 50, 128, 1024, 1024, 128),
        20, (1, 2, 4, 8, 16, 32), (1, 2, 5, 10, 25, 50), BINARY_SPLITS, 5_000, 256, 2_000,
    ),
    "smoke": Profile(
        exp2.Profile((16, 32), 2, 8, 8, 8, 4),
        2, (1, 4), (1, 2), (0.0, 0.5), 8, 4, 200,
    ),
}


@dataclass(frozen=True)
class Cell:
    process: str
    model: str
    size: int
    control: str = "base"
    value: float | None = None

    @property
    def variant(self):
        return self.process if self.value is None else f"{self.process}-{self.control}-{self.value:.12g}"


def split_labels(episodes, rho, seed, split):
    rng = random_stream(seed, f"exp7:subclass:{split}")
    uniforms = torch.rand(len(episodes), generator=rng, dtype=torch.float64)
    return replace(episodes, targets=episodes.targets * 2 + (uniforms < rho).long())


def with_channel(case, value, name):
    config = deepcopy(case.config)
    if case.name == "anchored_mess3":
        emissions = torch.full((3, 3), (1 - value) / 2, dtype=torch.float64)
        emissions.fill_diagonal_(value)
        config["hmm"]["emissions"] = emissions.tolist()
    else:
        for component in config["components"]:
            # YAML anchors can alias fields between components. Replace each row table independently.
            means = component["emissions"]["means"]
            component["emissions"]["means"] = [[switch, offset * value] for switch, offset in means]
    return replace(case, name=name, config=config)


class Suite:
    def __init__(self, root: Path, config_root: Path, profile: str, seed: int):
        self.root = root.resolve()
        self.profile = profile
        self.settings = PROFILES[profile]
        self.seed = seed
        self.cases = {case.name: case for case in load_base_cases(config_root, names=PROCESSES)}
        self.models = {model: _read_yaml(config_root / "models" / "base" / f"{model}.yaml") for model in exp2.MODELS}
        design = {
            "version": 1, "profile": profile, "seed": seed, "settings": asdict(self.settings),
            "cases": {name: asdict(case) for name, case in self.cases.items()}, "models": self.models,
            "cells": [asdict(cell) for cell in self.cells()],
            "ensemble_reference": "Fixed size for every condition in the selected profile",
            "objective": "uniform_lookahead_one_view",
        }
        self.identity = digest(design)
        self.design = {"identity": self.identity, "design": design}

    @property
    def high(self):
        return self.settings.training.sizes[-1]

    def channel_values(self, process):
        values = CHANNELS[process]
        return values if self.profile == "production" else (values[0], BASE_CHANNEL[process], values[-1])

    def cells(self):
        for process, model in product(PROCESSES, exp2.MODELS):
            yield from (Cell(process, model, size) for size in reversed(self.settings.training.sizes))
            yield from (Cell(process, model, self.high, "residual", rho) for rho in self.settings.splits)
            yield from (Cell(process, model, self.high, "specification", value)
                        for value in self.channel_values(process) if value != BASE_CHANNEL[process])

    def prepare(self):
        path = self.root / "design.json"
        with lock(path.with_suffix(".lock")):
            if path.exists():
                manifest = read(path)
                if not (manifest["identity"] == self.identity == digest(manifest["design"])):
                    raise ValueError(f"incompatible Experiment 7 design in {self.root}")
            else:
                save_json(path, self.design)

    def case(self, cell) -> BaseCase:
        base = self.cases[cell.process]
        if cell.control == "specification":
            return with_channel(base, cell.value, cell.variant)
        if cell.control == "residual":
            head = exp7_scores.split_probabilities(base.build().target_probs, (1 - cell.value, cell.value))
            return replace(base, name=cell.variant, config={**base.config, "target_probs": head.tolist()})
        return base

    def configs(self, cell, case, device):
        config, pool = exp2.cell_config(
            case, exp2.Cell(cell.variant, cell.model, cell.size, self.settings.members),
            self.models[cell.model], self.profile, self.seed, self.root, "training", device,
            settings=self.settings.training,
        )
        # Member initialization, shuffles, and evaluation draws use the base process stream.
        seed = stream_seed(self.seed, cell.process)
        return replace(config, seed=seed, training=replace(config.training, patience=None)), replace(pool, seed=seed)

    def dataset(self, cell, device="cpu"):
        case = self.case(cell)
        intent = case.build()
        config, pool = self.configs(cell, case, device)
        if cell.control == "residual":
            coarse = self.cases[cell.process]
            coarse_config, coarse_pool = self.configs(replace(cell, control="base", value=None), coarse, device)
            splits = exp2.fixed_splits(coarse.build(), coarse_config, coarse_pool)
            splits = tuple(split_labels(episodes, cell.value, config.seed, name)
                           for name, episodes in zip(("train", "validation", "test"), splits, strict=True))
        else:
            splits = exp2.fixed_splits(intent, config, pool)
        return intent, config, pool, splits

    def path(self, cell):
        return self.root / "cells" / cell.variant / cell.model / f"n-{cell.size}"

    def artifact_identity(self, cell, **key):
        return digest({"suite": self.identity, "cell": asdict(cell), **key})

    def member_path(self, cell, member):
        return self.path(cell) / f"member-{member:02d}.pt"

    def score_path(self, cell):
        return self.path(cell) / "scores.pt"

    def snapshot_epochs(self, cell):
        return self.settings.checkpoints if cell.control == "base" and cell.size == self.high else ()


def work(suite, device, limit):
    suite.prepare()
    completed = 0
    for cell in suite.cells():
        dataset = None
        for member in range(suite.settings.members):
            path = suite.member_path(cell, member)
            identity = suite.artifact_identity(cell, member=member)
            if path.exists():
                load_artifact(path, identity)
                continue

            def train():
                nonlocal dataset
                if dataset is None:
                    dataset = suite.dataset(cell, device)
                intent, config, _, (training, validation, _) = dataset
                started = perf_counter()
                artifact = train_member(
                    intent, config, training, validation, member, f"exp7:{cell.model}",
                    snapshot_epochs=suite.snapshot_epochs(cell),
                )
                return {**artifact, "training_seconds": perf_counter() - started}

            if publish_artifact(path, identity, train):
                completed += 1
                if completed == limit:
                    return completed
    return completed


def oracle(suite):
    suite.prepare()
    rows = []
    temperature_rows = []
    for process, base in suite.cases.items():
        for value in suite.channel_values(process):
            label = {} if value == BASE_CHANNEL[process] else {"control": "specification", "value": value}
            cell = Cell(process, "lstm", suite.high, **label)
            case = suite.case(cell)
            intent = case.build()
            _, pool = suite.configs(cell, case, "cpu")
            for split in ("validation", "test"):
                episodes = materialize_split(intent, pool, split)
                checks = exp7_scores.channel_check(
                    intent, episodes, overlap=value == CHANNELS[process][0], informative=value == CHANNELS[process][-1],
                )
                rows.append({"process": process, "split": split, "control": "specification", "value": value, **checks})
                if value != BASE_CHANNEL[process]:
                    continue
                head = intent.target_probs
                posterior = exp7_scores.posterior_for(intent, episodes)
                p = posterior @ head
                fixed_predictors = torch.stack((p.roll(1, dims=-1), 0.7 * p + 0.3 / p.shape[-1]), dim=1).log()
                controls = [
                    ("residual_binary", rho, (1 - rho, rho)) for rho in BINARY_SPLITS
                ] + [("residual_uniform", m, (1 / m,) * m) for m in UNIFORM_SPLITS]
                for control, setting, fractions in controls:
                    checks = exp7_scores.residual_check(posterior, head, fractions, fixed_predictors)
                    rows.append({"process": process, "split": split, "control": control, "value": setting, **checks})

        temperatures = residual_temperature.TEMPERATURES
        reference = residual_temperature.evaluate_case(
            base, temperatures, suite.settings.temperature_prefixes, suite.settings.temperature_draws
        )
        summaries = []
        for temperature in temperatures:
            group = [row for row in reference if row["temperature"] == temperature]
            summary = residual_temperature.summarize(group)
            summary["temperature"] = "inf" if isinf(temperature) else temperature
            summaries.append(summary)
        cold, warm = summaries[0], summaries[-1]
        if warm["residual"] <= cold["residual"] or warm["specification"] >= cold["specification"]:
            raise ValueError(f"{process}: temperature endpoints failed to move both oracle terms")
        temperature_rows.extend(summaries)

    exp7_reporting.write_csv(suite.root / "oracle_checks.csv", rows)
    reporting.write_table(suite.root / "temperature.csv", temperature_rows)
    save_json(suite.root / "oracle.json", {"identity": suite.identity, "checks": len(rows)})


def load_scores(suite, cell, device, *, wait=True):
    path = suite.score_path(cell)
    identity = suite.artifact_identity(cell, scores=True)
    if path.exists():
        return load_artifact(path, identity)

    def score():
        intent, config, pool, (_, validation, test) = suite.dataset(cell, device)
        artifacts = [
            load_artifact(suite.member_path(cell, member), suite.artifact_identity(cell, member=member))
            for member in range(suite.settings.members)
        ]
        variants = ("best", *suite.snapshot_epochs(cell))
        evaluations = {}
        for variant in variants:
            states = [a["checkpoint"] if variant == "best" else a["snapshots"][variant] for a in artifacts]
            members = [restore_member(intent, config, {"checkpoint": state}) for state in states]
            horizons = suite.settings.horizons
            if cell.control != "base" or variant != "best":
                horizons = horizons[-1:]
            factorized = suite.settings.splits if variant == "best" and suite.snapshot_epochs(cell) else ()
            evaluations[variant] = {
                split: exp7_scores.evaluate(intent, members, episodes, config, pool, horizons, split, factorized)
                for split, episodes in (("validation", validation), ("test", test))
            }
            selected = [state["epoch"] for state in states]
            evaluations[variant]["training"] = {
                "selected_epochs": selected,
                "optimizer_steps_to_weights": sum(a["history"][epoch - 1]["optimizer_steps"]
                                                  for a, epoch in zip(artifacts, selected, strict=True)),
                "training_run_optimizer_steps": sum(a["history"][-1]["optimizer_steps"] for a in artifacts),
                "training_run_seconds": sum(a["training_seconds"] for a in artifacts),
            }
        return {"evaluations": evaluations}

    publish_artifact(path, identity, score, wait=wait)
    if not wait and not path.is_file():
        return None
    return load_artifact(path, identity)


def require_artifacts(paths, stage):
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"{len(missing)} Experiment 7 artifacts are missing. Run {stage} first. First: {missing[0]}")


def score_cells(suite, device):
    suite.prepare()
    cells = list(suite.cells())
    require_artifacts(
        (suite.member_path(cell, member) for cell in cells for member in range(suite.settings.members)), "work"
    )
    for cell in cells:
        if load_scores(suite, cell, device, wait=False) is not None:
            print(f"Scores ready for {cell.variant}/{cell.model}/n-{cell.size}", flush=True)


def summarize(suite, device, cached_only):
    suite.prepare()
    marker = suite.root / "oracle.json"
    if not marker.is_file() or read(marker)["identity"] != suite.identity:
        raise ValueError("run the Experiment 7 oracle command before summarizing")
    if cached_only:
        require_artifacts((suite.score_path(cell) for cell in suite.cells()), "score")

    def load(cell):
        if cached_only:
            return load_artifact(suite.score_path(cell), suite.artifact_identity(cell, scores=True))
        return load_scores(suite, cell, device)

    exp7_reporting.summarize(suite, load, BASE_CHANNEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("oracle", "work", "score", "summarize"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--config-root", type=Path, default=Path("cfg"))
    parser.add_argument("--profile", choices=PROFILES, default="production")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="Maximum new member artifacts to train in this invocation")
    parser.add_argument("--cached-only", action="store_true", help="Require scores published by the score command")
    args = parser.parse_args()
    if args.limit is not None and (args.command != "work" or args.limit < 1):
        parser.error("--limit requires the work command and a positive integer")
    if args.cached_only and args.command != "summarize":
        parser.error("--cached-only requires the summarize command")
    suite = Suite(args.root, args.config_root, args.profile, args.seed)
    if args.command == "oracle":
        oracle(suite)
    elif args.command == "work":
        count = work(suite, args.device, args.limit)
        print(f"Published {count} new member artifacts")
    elif args.command == "score":
        score_cells(suite, args.device)
    else:
        summarize(suite, args.device, args.cached_only)


if __name__ == "__main__":
    main()
