"""Estimator coupling and compute order on static CpG and anchored Mess3."""

import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

from ..selection.catalog import load_catalog
from ..selection.convergence import BaseCase
from ..selection.storage import digest, lock, read, save_json
from . import exp2, exp5, exp7, exp8_scores
from .data import load_dataset, stream_seed
from .ensemble import load_artifact, publish_artifact, restore_member, train_member

MESS = "anchored_mess3"
CPG = "static_cpg"
SPLITS = ("validation", "test")
HORIZONS = (1, 2, 4, 8)
MEMBERS = range(3)


class Suite:
    def __init__(self, root, source, config_root, profile, seed):
        self.root = root.resolve()
        self.source = exp7.Suite(source, config_root, profile, seed)
        if self.root == self.source.root or self.root.is_relative_to(self.source.root):
            raise ValueError("Experiment 8 needs a separate output directory from Experiment 7")
        settings = self.source.settings.training
        sizes = exp5.PRODUCTION.sizes if profile == "production" else (12, 32)
        self.training = replace(settings, sizes=sizes)
        self.epochs = self.source.settings.checkpoints
        _, catalog = load_catalog(config_root / "selection.yaml", "production")
        self.cases = {MESS: self.source.cases[MESS], CPG: BaseCase(CPG, catalog["b2-cpg"], 16, 8)}
        self.design = dict(version=1, cases={p: asdict(c) for p, c in self.cases.items()},
                           source_suite=str(self.source.root), source_design=self.source.identity,
                           profile=profile, seed=seed, settings=asdict(self.training), horizons=HORIZONS,
                           members=list(MEMBERS), snapshots=self.epochs)
        self.identity = digest(self.design)

    def cells(self):
        return [exp7.Cell(p, m, n) for n, p, m in product(reversed(self.training.sizes), self.cases, exp2.MODELS)]

    def variants(self, cell):
        return ("best", *self.epochs) if cell.size == self.training.sizes[-1] else ("best",)

    def reused(self, cell, member):
        return (cell.process == MESS and cell.size in self.source.settings.training.sizes
                and member < self.source.settings.members)

    def member(self, cell, member):
        if self.reused(cell, member):
            return self.source.member_path(cell, member), self.source.artifact_identity(cell, member=member)
        return self.artifact(cell, f"member-{member:02d}")

    def artifact(self, cell, name):
        rel = Path("cells", cell.process, cell.model, f"n-{cell.size}", name + ".pt")
        return self.root / rel, digest([self.identity, str(rel)])

    def cache(self, process, split):
        return self.root / "cache" / f"{process}-{split}.pt", digest([self.identity, process, split])

    def configs(self, cell, device):
        case = self.cases[cell.process]
        config, pool = exp2.cell_config(case, exp2.Cell(case.name, cell.model, cell.size, len(MEMBERS)),
                                        self.source.models[cell.model], self.source.profile, self.source.seed,
                                        self.root, "training", device, settings=self.training)
        if cell.process == MESS:
            _, source_pool = self.source.configs(cell, case, "cpu")
            if (pool.data.dataset_path.name != source_pool.data.dataset_path.name
                    or pool.dataset_metadata() != source_pool.dataset_metadata()):
                raise ValueError("Experiment 7 cohort configuration mismatch")
            pool = source_pool
        return replace(config, training=replace(config.training, patience=None)), pool

    def splits(self, cell, pool):
        data = load_dataset(pool, mmap=True)
        return data["train"].select(slice(0, cell.size)), data["validation"], data["test"]

    def stream(self, cell):
        return f"exp7:{cell.model}" if cell.process == MESS else f"exp8:{cell.model}"

    def verify_ready(self):
        manifest = read(self.root / "design.json")
        if manifest.get("identity") != self.identity or digest(manifest["design"]) != self.identity:
            raise ValueError("incompatible Experiment 8 manifest")
        for process, split in product(self.cases, SPLITS):
            path, identity = self.cache(process, split)
            cache = load_artifact(path, identity)
            if (cache["prefix_digest"] != exp8_scores.fingerprint(cache["prefix"], cache["anchors"])
                    or cache["draw_digest"] != exp8_scores.fingerprint(cache["suffix"])):
                raise ValueError(f"invalid shared draws in {path}")


def checked_member(suite, cell, member):
    path, identity = suite.member(cell, member)
    artifact = load_artifact(path, identity)
    config, _ = suite.configs(cell, "cpu")
    seed = stream_seed(config.seed, f"{suite.stream(cell)}:member:{member}")
    best = min(artifact["history"], key=lambda r: r["validation_nll"])["epoch"]
    if artifact["member"] != member or artifact["checkpoint"]["epoch"] != best:
        raise ValueError(f"invalid best checkpoint in {path}")
    for variant in suite.variants(cell):
        state = artifact["checkpoint"] if variant == "best" else artifact["snapshots"][variant]
        if state["seed"] != seed or (variant != "best" and state["epoch"] != variant):
            raise ValueError(f"invalid member seed or epoch in {path}")
    return artifact


def prepare(suite):
    with lock(suite.root / "prepare.lock"):
        _prepare(suite)


def _prepare(suite):
    source = read(suite.source.root / "design.json")
    if source["identity"] != suite.source.identity or digest(source["design"]) != suite.source.identity:
        raise ValueError("incompatible Experiment 7 source design")
    manifest = suite.root / "design.json"
    if manifest.exists() and read(manifest)["identity"] != suite.identity:
        raise ValueError("output directory belongs to a different suite")
    for cell in suite.cells():
        for member in MEMBERS:
            if suite.reused(cell, member):
                artifact = checked_member(suite, cell, member)
                config, _ = suite.configs(cell, "cpu")
                restore_member(suite.cases[cell.process].build(), config, artifact)
    for process, case in suite.cases.items():
        cell = exp7.Cell(process, "lstm", suite.training.sizes[-1])
        config, pool = suite.configs(cell, "cpu")
        intent = case.build()
        if process == CPG:
            exp2.fixed_splits(intent, config, pool)
        _, validation, test = suite.splits(cell, pool)
        for split, episodes in zip(SPLITS, (validation, test), strict=True):
            publish_artifact(*suite.cache(process, split),
                             lambda: exp8_scores.make_cache(intent, episodes, config.seed, split,
                                                            suite.training.draws, HORIZONS), wait=True)
    save_json(manifest, {"identity": suite.identity, "design": suite.design})
    suite.verify_ready()


def work(suite, device):
    suite.verify_ready()
    for cell in suite.cells():
        config, pool = suite.configs(cell, device)
        dataset = None

        def train(member):
            nonlocal dataset
            if dataset is None:
                dataset = suite.splits(cell, pool)
            return train_member(suite.cases[cell.process].build(), config, *dataset[:2], member, suite.stream(cell),
                                snapshot_epochs=suite.variants(cell)[1:])

        for member in MEMBERS:
            if not suite.reused(cell, member):
                path, identity = suite.member(cell, member)
                if path.exists():
                    checked_member(suite, cell, member)
                else:
                    publish_artifact(path, identity, lambda: train(member))


def score(suite, device):
    suite.verify_ready()
    for cell in suite.cells():
        for member in MEMBERS:
            checked_member(suite, cell, member)
    for cell in suite.cells():
        intent = suite.cases[cell.process].build()
        config, _ = suite.configs(cell, device)
        artifacts = [checked_member(suite, cell, m) for m in MEMBERS]
        for variant in suite.variants(cell):
            def evaluate():
                models, provenance = [], []
                for m, artifact in enumerate(artifacts):
                    state = artifact["checkpoint"] if variant == "best" else artifact["snapshots"][variant]
                    models.append(restore_member(intent, config, {"checkpoint": state}))
                    path, identity = suite.member(cell, m)
                    epoch = state["epoch"]
                    provenance.append(dict(member=m, identity=identity, path=str(path), epoch=epoch, seed=state["seed"],
                                           source_suite=str(suite.source.root if suite.reused(cell, m) else suite.root),
                                           optimizer_steps=artifact["history"][epoch - 1]["optimizer_steps"]))
                splits, fingerprints = {}, {}
                for split in SPLITS:
                    cache = load_artifact(*suite.cache(cell.process, split))
                    splits[split] = exp8_scores.evaluate(models, config, cache, HORIZONS)
                    fingerprints[split] = [cache["prefix_digest"], cache["draw_digest"]]
                return dict(provenance=provenance, splits=splits, fingerprints=fingerprints)

            path, identity = suite.artifact(cell, f"scores-{variant}")
            if path.exists():
                load_artifact(path, identity)
            else:
                publish_artifact(path, identity, evaluate)


def smoke_source(suite):
    """Create the small source ensemble inside a standalone smoke output directory."""
    if suite.source.profile != "smoke" or suite.source.root != suite.root / "smoke-source":
        raise ValueError("standalone fixture requires a suite-local smoke source")
    suite.source.prepare()
    for model in exp2.MODELS:
        cell = exp7.Cell(MESS, model, suite.source.high)
        intent, config, _, (train, validation, _) = suite.source.dataset(cell)
        for member in range(suite.source.settings.members):
            publish_artifact(*suite.member(cell, member),
                             lambda: train_member(intent, config, train, validation, member, suite.stream(cell),
                                                  snapshot_epochs=suite.epochs), wait=True)


def main():
    from .exp8_reporting import summarize
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "work", "score", "summarize", "smoke"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--exp7-root", type=Path, help="read-only Experiment 7 suite, optional for standalone smoke")
    parser.add_argument("--config-root", type=Path, default=Path("cfg"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=["production", "smoke"], default="production")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = parser.parse_args()
    profile = "smoke" if args.command == "smoke" else args.profile
    if args.exp7_root is None and args.command != "smoke":
        parser.error("--exp7-root is required for separate stages")
    suite = Suite(args.root, args.exp7_root or args.root / "smoke-source", args.config_root, profile, args.seed)
    if args.exp7_root is None:
        smoke_source(suite)
    if args.command in ("prepare", "smoke"):
        prepare(suite)
    if args.command in ("work", "smoke"):
        work(suite, args.device)
    if args.command in ("score", "smoke"):
        score(suite, args.device)
    if args.command in ("summarize", "smoke"):
        summarize(suite)


if __name__ == "__main__":
    main()
