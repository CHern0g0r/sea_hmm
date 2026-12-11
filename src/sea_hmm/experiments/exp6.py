"""Experiment 6. Calibrate process shifts and evaluate OOD detectors."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from itertools import product
from pathlib import Path

import torch

from ..config import _build_experiment
from ..data.intent import _draw_targets
from ..selection.convergence import BaseCase
from ..selection.oracle import posterior
from ..selection.storage import digest, lock, read, save_json
from . import exp2, exp5, exp6_shifts, ood_reporting
from .data import Episodes, episode_batches, load_dataset, random_stream
from .ensemble import load_artifact, prefix_scores, publish_artifact, restore_member, train_member
from .sea import _extensions, _log_predictions, entropy

OOD_CASES = (
    "anchored_mess3", "static_mess3_smooth_tr", "static_mess3_smooth_em", "static_mess3_three_class",
    "anchored_gaussian", "static_gaussian_dynamics_only", "static_gaussian_mean_separated",
)
TRAIN_SIZES = (5_000, 100_000)
SHIFTS = exp6_shifts.SHIFTS
DETECTORS = ("bald", "total_entropy", "member_entropy", "specification_l2", "oracle_llr")
PREFIX_BATCH = 8
SCORE_BATCH_SIZE = 512


@dataclass(frozen=True)
class Condition:
    case: BaseCase
    control: str

    @property
    def key(self) -> str:
        return f"{self.case.name}/{self.control}"

    @property
    def shift_key(self) -> str:
        return f"{self.case.name}/t{self.case.prefix_length}"


def conditions(cases):
    result = []
    for name in OOD_CASES:
        if name not in cases:
            continue
        case = cases[name]
        result.append(Condition(case, "main"))
        if case.prefix_length != 32:
            result.append(Condition(replace(case, prefix_length=32), "matched"))
        residual = replace(case, config=exp6_shifts.residual_config(case.config))
        result.append(Condition(residual, "residual"))
    return result


@dataclass(frozen=True)
class Suite:
    root: Path
    source: exp5.Suite

    def __post_init__(self):
        if self.root.resolve() == self.source.root.resolve():
            raise ValueError("Experiment 6 requires its own suite directory")
        expected = exp5.SMOKE_CASES if self.smoke else OOD_CASES
        missing = set(expected).difference(self.source.cases)
        if missing:
            raise ValueError(f"missing Experiment 6 ID cases {', '.join(sorted(missing))}")

    @property
    def smoke(self):
        return self.source.profile == "smoke"

    @property
    def train_sizes(self):
        return self.source.settings.sizes if self.smoke else TRAIN_SIZES

    @property
    def bootstraps(self):
        return 40 if self.smoke else 1_000

    @property
    def pilot_settings(self):
        return (4096, 8192, 10) if self.smoke else (16_384, 50_000, 12)

    @cached_property
    def selection(self):
        self.source.verify()
        path = self.source.root / "selection.json"
        if not path.is_file():
            raise ValueError(f"missing Experiment 5 selection manifest {path}")
        manifest = read(path)
        if manifest["suite_identity"] != self.source.identity():
            raise ValueError(f"incompatible Experiment 5 selection manifest {path}")
        by_cell = {}
        for row in manifest["cells"]:
            cell = exp2.Cell(**row["cell"])
            if cell.process not in OOD_CASES or cell.train_size not in self.train_sizes:
                continue
            expected_cfg, _ = self.source.config(cell)
            expected_cohort = str(expected_cfg.data.dataset_path.relative_to(self.source.root))
            if (cell in by_cell or cell.members != self.source.sizes[-1]
                    or row["selected_m"] not in self.source.sizes or row["cohort"] != expected_cohort):
                raise ValueError(f"incompatible Experiment 5 selection for {cell.path}")
            for member in range(cell.members):
                entry = {"id": member, "identity": self.source.member_identity(cell, member),
                         "path": str(self.source.member_path(cell, member).relative_to(self.source.root))}
                if member >= len(row["members"]) or row["members"][member] != entry:
                    raise ValueError(f"incompatible Experiment 5 member {member} for {cell.path}")
            if len(row["members"]) != cell.members:
                raise ValueError(f"incorrect member count in Experiment 5 selection for {cell.path}")
            by_cell[cell] = row
        expected = {self.main_cell(name, model, size) for name, model, size in product(
            set(self.source.cases).intersection(OOD_CASES), exp2.MODELS, self.train_sizes
        )}
        if by_cell.keys() != expected:
            raise ValueError("Experiment 5 selection does not cover every required ID condition")
        return by_cell

    @cached_property
    def identity(self):
        return digest({"version": 1, "source": self.source.identity(), "selection": list(self.selection.values()),
                       "cases": [asdict(c) for c in conditions(self.source.cases)], "shifts": SHIFTS,
                       "draws": self.source.settings.draws, "bootstraps": self.bootstraps,
                       "pilot": self.pilot_settings, "distance_target": exp6_shifts.TARGET,
                       "distance_tolerance": exp6_shifts.TOLERANCE})

    @cached_property
    def frozen(self):
        path = self.root / "shifts.json"
        if not path.is_file():
            raise ValueError(f"missing frozen Experiment 6 shifts {path}")
        manifest = read(path)
        if manifest["identity"] != self.identity or digest(manifest["variants"]) != manifest["variant_identity"]:
            raise ValueError(f"incompatible frozen Experiment 6 shifts {path}")
        expected = {condition.shift_key for condition in conditions(self.source.cases)}
        if manifest["variants"].keys() != expected or any(set(v) != set(SHIFTS) for v in manifest["variants"].values()):
            raise ValueError(f"incomplete frozen Experiment 6 shifts {path}")
        return manifest

    def main_cell(self, name, model, size):
        return exp2.Cell(name, model, size, self.source.sizes[-1])

    def member_sizes(self, name, model, size):
        selected = {arch: self.selection[self.main_cell(name, arch, size)]["selected_m"] for arch in exp2.MODELS}
        return {"specific": selected[model], "equal": max(selected.values())}

    def config(self, condition, model, size, device="cpu"):
        cell = self.main_cell(condition.case.name, model, size)
        output = self.root / condition.key / model / f"n-{size}"
        if condition.control != "matched":
            config, pool = self.source.config(cell, device)
        else:
            config, pool = exp2.cell_config(
                condition.case, cell, self.source.models[model], self.source.profile, self.source.seed,
                self.root, "training", device, settings=self.source.settings,
            )
        return replace(config, intent=condition.case.config, output_dir=output), pool

    def key(self, **fields):
        return digest({"suite": self.identity, "shifts": self.frozen["variant_identity"], **fields})

    def member_path(self, condition, model, size, member):
        return self.root / condition.key / model / f"n-{size}" / f"member-{member:02d}.pt"

    def member_identity(self, condition, model, size, member):
        return self.key(condition=condition.key, architecture=model, train_size=size, member=member)

    def score_path(self, condition, model, size, shift):
        return self.root / condition.key / model / f"n-{size}" / f"scores-{shift}.pt"

    def score_identity(self, condition, model, size, shift):
        return self.key(condition=condition.key, architecture=model, train_size=size, shift=shift)


def freeze(suite: Suite):
    identity = suite.identity
    path = suite.root / "shifts.json"
    with lock(path.with_suffix(".lock")):
        if path.is_file():
            return suite.frozen
        variants = {}
        for condition in conditions(suite.source.cases):
            if condition.shift_key in variants:
                continue
            case = condition.case
            variants[condition.shift_key] = {}
            for kind in exp6_shifts.SHIFT_TYPES:
                print(f"Calibrating {condition.shift_key} {kind}", flush=True)
                variants[condition.shift_key].update(
                    exp6_shifts.calibrate(case, kind, suite.source.seed, *suite.pilot_settings)
                )
        result = {"identity": identity, "variant_identity": digest(variants), "variants": variants}
        save_json(path, result)
    return result


def _relabel(episodes, intent, seed, stream):
    rng = random_stream(seed, stream)
    return replace(episodes, targets=_draw_targets(intent.target_probs, episodes.latent_ids, rng))


def _id_splits(suite, condition, model, size, device):
    config, pool = suite.config(condition, model, size, device)
    intent = condition.case.build()
    if condition.control == "matched":
        return config, intent, exp2.fixed_splits(intent, config, pool)
    stored = load_dataset(pool, mmap=True)
    if condition.control == "residual":
        stored = {split: _relabel(episodes, intent, config.seed, f"exp6:residual:{split}")
                  for split, episodes in stored.items()}
    return config, intent, (stored["train"].select(slice(0, size)), stored["validation"], stored["test"])


def _cells(suite):
    return product(conditions(suite.source.cases), exp2.MODELS, reversed(suite.train_sizes))


def train(suite: Suite, device, limit=None):
    _ = suite.frozen
    completed = 0
    for condition, model, size in _cells(suite):
        if condition.control == "main":
            continue

        def fit(member):
            config, intent, splits = _id_splits(suite, condition, model, size, device)
            return train_member(
                intent, config, splits[0], splits[1], member, f"exp6:{condition.control}:{model}:{size}",
            )

        for member in range(suite.member_sizes(condition.case.name, model, size)["equal"]):
            path = suite.member_path(condition, model, size, member)
            if publish_artifact(path, suite.member_identity(condition, model, size, member), lambda: fit(member)):
                completed += 1
                if completed == limit:
                    return completed
    return completed


def _ood_cohort(suite, condition, shift, shifted):
    case = condition.case
    path = suite.root / "cohorts" / condition.shift_key / f"{shift}.pt"
    identity = suite.key(cohort=condition.shift_key, shift=shift)
    count = suite.source.settings.test_size
    t, k = case.prefix_length, case.lookahead
    rng = random_stream(suite.source.seed, f"exp6:heldout:{condition.shift_key}:{shift}")
    publish_artifact(
        path, identity,
        lambda: {"episodes": Episodes.from_sample(shifted.sample([t] * count, k, generator=rng), t + k).tensors()},
        wait=True,
    )
    return Episodes(**load_artifact(path, identity)["episodes"])


def _models(suite, condition, model, size, config, intent):
    result = []
    for member in range(suite.member_sizes(condition.case.name, model, size)["equal"]):
        if condition.control == "main":
            record = suite.source.load_member(suite.main_cell(condition.case.name, model, size), member)
        else:
            record = load_artifact(suite.member_path(condition, model, size, member),
                                   suite.member_identity(condition, model, size, member))
        result.append(restore_member(intent, config, record))
    return result


@torch.inference_mode()
def _score_cohort(suite, condition, model, size, shift, device, batch_size):
    config, id_intent, (_, _, id_test) = _id_splits(suite, condition, model, size, device)
    config = replace(config, evaluation=replace(config.evaluation, batch_size=batch_size))
    cpu_config = replace(config, device=torch.device("cpu"))
    models = _models(suite, condition, model, size, config, id_intent)
    sizes = suite.member_sizes(condition.case.name, model, size)
    variants = suite.frozen["variants"][condition.shift_key]
    needed_shifts = SHIFTS if shift == "id" else (shift,)
    intents = {
        name: _build_experiment({**variants[name]["config"], "target_probs": id_intent.target_probs.tolist()},
                                device="cpu", dtype=torch.float64)
        for name in needed_shifts
    }
    # Store the shared OOD observation cohort using the base head, then relabel for the residual control.
    if shift == "id":
        episodes = id_test
    else:
        shared_intent = _build_experiment(variants[shift]["config"], device="cpu", dtype=torch.float64)
        episodes = _ood_cohort(suite, condition, shift, shared_intent)
        if condition.control == "residual":
            episodes = _relabel(episodes, intents[shift], suite.source.seed,
                                f"exp6:head:{condition.shift_key}:{shift}")
    t = condition.case.prefix_length
    rng = random_stream(suite.source.seed, f"exp6:continuations:{condition.shift_key}:{shift}")
    scores = {count: {name: [] for name in DETECTORS[:-1]} for count in set(sizes.values())}
    llr = {name: [] for name in needed_shifts}
    residual, specification = [], []
    for batch in episode_batches(episodes, PREFIX_BATCH):
        prefix = batch.observations[:, :t].contiguous()
        log_predictions = _log_predictions(models, prefix, batch.prefix_lengths, batch.anchors, config).cpu()
        flat, lengths, anchors, weights = _extensions(id_intent, batch, cpu_config, rng, None)
        extended = exp2.extension_log_predictions(models, flat, lengths, anchors, weights.shape, config).exp()
        for count, fields in scores.items():
            current = prefix_scores(log_predictions[:, :count])
            marginal = extended[:, :count].mean(dim=1)
            mean_marginal = (marginal * weights[..., None]).sum(dim=1)
            current["specification_l2"] = (
                entropy(mean_marginal) - (entropy(marginal) * weights).sum(dim=1)
            ).clamp_min(0)
            for name, values in current.items():
                fields[name].append(values)
        baseline = id_intent.log_likelihood(prefix)
        for name, intent in intents.items():
            llr[name].append(intent.log_likelihood(prefix) - baseline)
        if shift == "id":
            latent = posterior(id_intent, prefix, batch.anchors)
            head = id_intent.target_probs
            residual.append(latent @ entropy(head))
            specification.append(entropy(latent @ head) - residual[-1])
    shared = {"llr": {name: torch.cat(values) for name, values in llr.items()}}
    if shift == "id":
        shared.update(residual=torch.cat(residual), specification=torch.cat(specification))
    return {"evaluation_batch_size": batch_size,
            "scores": {count: {name: torch.cat(values) for name, values in fields.items()}
                       for count, fields in scores.items()}, **shared}


def score(suite: Suite, device, limit=None, *, batch_size=SCORE_BATCH_SIZE):
    _ = suite.frozen
    completed = 0
    for condition, model, size in _cells(suite):
        for shift in ("id", *SHIFTS):
            path = suite.score_path(condition, model, size, shift)
            if publish_artifact(path, suite.score_identity(condition, model, size, shift),
                                lambda: _score_cohort(suite, condition, model, size, shift, device, batch_size)):
                completed += 1
                if completed == limit:
                    return completed
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "calibrate", "train", "score", "summarize", "smoke"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--exp5-root", type=Path)
    parser.add_argument("--config-root", type=Path, default=Path("cfg"))
    parser.add_argument("--profile", choices=("production", "smoke"), default="production")
    parser.add_argument("--seed", type=int, default=exp5.SEED)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--score-batch-size", type=int, help=f"inference batch size (default {SCORE_BATCH_SIZE})")
    args = parser.parse_args()
    if args.limit is not None and (args.limit <= 0 or args.command not in ("train", "score")):
        parser.error("--limit requires a positive value and a train or score command")
    if args.score_batch_size is not None and (args.score_batch_size <= 0 or args.command not in ("score", "smoke")):
        parser.error("--score-batch-size requires a positive value and a score or smoke command")
    if args.exp5_root is None and args.command not in ("smoke", "list"):
        parser.error("--exp5-root is required")
    experiment5_root = args.exp5_root or args.root / "exp5"
    profile = "smoke" if args.command == "smoke" else args.profile
    try:
        suite = Suite(args.root.resolve(), exp5.load_suite(experiment5_root, args.config_root, profile, args.seed))
        if args.command == "list":
            for condition, model, size in _cells(suite):
                print(condition.key, condition.case.prefix_length, model, size, sep="\t")
        if args.command == "smoke" and args.exp5_root is None:
            exp5.work(suite.source, args.device)
            exp5.summarize(suite.source)
        if args.command in ("calibrate", "smoke"):
            freeze(suite)
        if args.command in ("train", "smoke"):
            print(f"Published {train(suite, args.device, args.limit)} control members", flush=True)
        if args.command in ("score", "smoke"):
            batch_size = args.score_batch_size or SCORE_BATCH_SIZE
            print(f"Scoring up to {batch_size} sequences per inference batch", flush=True)
            print(f"Published {score(suite, args.device, args.limit, batch_size=batch_size)} score artifacts", flush=True)
        if args.command in ("summarize", "smoke"):
            ood_reporting.summarize(suite, _cells(suite), SHIFTS, DETECTORS)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
