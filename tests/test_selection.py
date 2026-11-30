from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from threading import Barrier

import pytest
import torch
from torch.nn.functional import kl_div

from sea_hmm.config import _build_experiment
from sea_hmm.data import AnchoredIntent
from sea_hmm.experiments.config import ModelConfig
from sea_hmm.experiments.models import SequenceClassifier
from sea_hmm.hmm import StateEmittingHMM
from sea_hmm.selection import workflow
from sea_hmm.selection.catalog import GROUPS, load_catalog
from sea_hmm.selection.decisions import architecture_choice, operating_points, split_intervals
from sea_hmm.selection.oracle import combined, continuation_oracle, kl, select_datasets
from sea_hmm.selection.predictors import search_configs, spearman
from sea_hmm.selection.storage import read, save_json


CATALOG = Path(__file__).resolve().parents[1] / "cfg" / "selection.yaml"


def test_vector_gaussian_likelihood_and_catalog_marginals():
    _, catalog = load_catalog(CATALOG, "production")
    mixture = _build_experiment(catalog["b5-dynamics"], device="cpu", dtype=torch.float64)
    hmm = mixture.components[0]
    x = torch.tensor([[0.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    means, stds = hmm._means, hmm._stds
    emissions = torch.distributions.Normal(means, stds).log_prob(x[:, None, :]).sum(-1).exp()
    likelihood = sum(hmm._initial[i] * emissions[0, i] * hmm._transition[i, j] * emissions[1, j]
                     for i, j in product(range(2), repeat=2))
    torch.testing.assert_close(hmm.log_likelihood(x)[0].exp(), likelihood)
    pair = mixture.sample([2, 4], 2)
    assert pair.trajectory.observations.shape == (2, 6, 2)
    assert mixture.sample_continuations(x, 3, num_samples=4).shape == (1, 4, 3, 2)
    for model in mixture.components:
        torch.testing.assert_close(model._initial, hmm._initial)
        torch.testing.assert_close(model._means, means)
        torch.testing.assert_close(model._stds, stds)

    cpg = _build_experiment(catalog["b2-cpg"], device="cpu", dtype=torch.float64)
    marginals, transitions = [], []
    for component in cpg.components:
        torch.testing.assert_close(component._initial @ component._transition, component._initial)
        marginals.append(component._initial @ component._categorical)
        transitions.append(float(component._transition[5, 6]))
    torch.testing.assert_close(marginals[0], marginals[1])
    torch.testing.assert_close(marginals[1], marginals[2])
    assert transitions[0] < transitions[1] < transitions[2]
    cross = _build_experiment(catalog["b3-cross-topology"], device="cpu", dtype=torch.float64)
    assert all(component.num_symbols == 4 for component in cross.components)
    assert cross.intent_posterior(torch.tensor([3, 3, 3]))[0, 0] == 0
    assert set(catalog) >= {"b1-mess3", "b2-cpg", "b3-cross-topology", "b4-separation-1", "b5-dynamics"}


def test_future_anchor_beyond_sampled_observations():
    hmm = StateEmittingHMM([[0.0, 1.0], [1.0, 0.0]], categorical=[[1, 0], [0, 1]],
                           initial_probs=[1, 0], device="cpu")
    experiment = AnchoredIntent(hmm, [[1, 0], [0, 1]], displacement=-3)
    batch = experiment.sample([1, 3], 1)
    assert batch.anchors.tolist() == [3, 5]
    assert batch.trajectory.lengths.tolist() == [2, 4]
    assert batch.latent_ids.tolist() == [1, 1]
    assert batch.targets.tolist() == [1, 1]
    for lengths in (batch.prefix_lengths, batch.trajectory.lengths):
        actual = experiment.intent_posterior(batch.trajectory.observations, lengths=lengths, anchors=batch.anchors)
        torch.testing.assert_close(actual, hmm._initial.new_tensor([[0, 1], [0, 1]]))


def test_exact_lookahead_and_both_kl_views():
    _, catalog = load_catalog(CATALOG, "production")
    for name in ("a-mess3", "b1-mess3"):
        spec = catalog[name]
        intent = _build_experiment(spec, device="cpu", dtype=torch.float64)
        prefix = torch.tensor([[1, 2]])
        suffixes = torch.arange(3).reshape(1, 3, 1)
        x = combined(prefix, suffixes).flatten(0, 1)
        kwargs = {"anchors": 1} if name == "a-mess3" else {}
        anchors = torch.tensor([1]) if kwargs else None
        short = intent.predict_target(prefix, **kwargs)
        long = intent.predict_target(x, **kwargs)
        short_model = torch.full_like(short, 1 / 3).log()
        long_model = torch.tensor([[0.1, 0.1, 0.8]], dtype=torch.float64).expand_as(long).log()
        torch.testing.assert_close(kl(short, short_model), kl_div(short_model, short, reduction="none").sum(-1))
        torch.testing.assert_close(kl(long, long_model), kl_div(long_model, long, reduction="none").sum(-1))
        probs = intent.log_likelihood(x).softmax(0)
        expected = (kl_div(short.expand_as(long).log(), long, reduction="none").sum(-1) * probs).sum()
        actual, = continuation_oracle(intent, prefix, suffixes, anchors, short, exact=True)
        torch.testing.assert_close(actual[0], expected)


def test_padded_models_and_cached_rollouts():
    options = (
        ModelConfig("transformer", 8, 2, 0, heads=2, position="rope", causal=True),
        ModelConfig("transformer", 8, 2, 0, heads=2, position="sinusoidal"),
        ModelConfig("lstm", 8, 2, 0, bidirectional=True, normalize_continuous=True),
    )
    for config in options:
        model = SequenceClassifier(config, num_symbols=None, num_targets=3, max_length=5,
                                   anchored=True, feature_shape=(2,)).eval()
        x = torch.randn(2, 3, 2)
        extra = torch.full((2, 2, 2), float("nan"))
        lengths, anchors = torch.tensor([3, 3]), torch.tensor([1, 4])
        with torch.no_grad():
            torch.testing.assert_close(model(x, lengths, anchors),
                                       model(torch.cat((x, extra), dim=1), lengths, anchors))
    model = SequenceClassifier(ModelConfig("lstm", 8, 2, 0), num_symbols=3,
                               num_targets=3, max_length=5, anchored=False).eval()
    prefix = torch.randint(3, (2, 3))
    suffix = torch.randint(3, (2, 4, 2))
    with torch.no_grad():
        expected = model(combined(prefix, suffix).flatten(0, 1), torch.full((8,), 5)).reshape(2, 4, 3)
        torch.testing.assert_close(model.cached_rollouts(prefix, suffix), expected)


def _rows(groups, candidate, shift, *, specification=0.2, t=8, end=2):
    return [{"candidate": candidate, "group": group, "t": t, "k": k, "displacement": shift,
             "specification": specification, "iqr": 0.11, "residual_ratio": 0.5,
             "efficiency": 0.3 if k == 1 else 0.9}
            for group in groups for k in (1, end)]


def test_gate_preferences_tie_break_and_production_block(tmp_path):
    group = GROUPS[0]
    rows = (_rows([group], "second", 0) + _rows([group], "first", 0) + _rows([group], "first", 2)
            + _rows([group], "diagnostic", 0, end=64))
    assert [r["candidate"] for r in select_datasets(rows, [group], [1, 2])] == ["first"]
    assert select_datasets(rows, [group], [1, 2])[0]["displacement"] == 0
    rows = _rows(GROUPS[:1], "failed", 0, specification=0.1)
    metadata = {"profile_name": "production", "profile": {"lengths": [8], "horizons": [1, 2]}, "catalog": {}}
    assert workflow._after_oracle(tmp_path, [{"rows": rows}], metadata) == ("blocked", [])
    assert read(tmp_path / "report.json")["status"] == "stage1_failed"
    assert read(tmp_path / "stage1.json")["missing_groups"] == list(GROUPS)
    assert not (tmp_path / "stage2.json").exists()


def test_operating_points_bootstrap_and_ties():
    curves = [{10: 0.2, 30: 0.08, 100: 0.075}, {10: 0.19, 30: 0.05, 100: 0.05}]
    assert operating_points(curves, [10, 30, 100], 0.2) == (10, 30)
    profile = {"split_sizes": [12], "seed": 20, "bootstraps": 50}
    records = split_intervals(torch.full((20,), 0.1), torch.zeros(20), profile, "fixture")
    assert records[0]["passes"]
    assert records[0]["violation"]["upper"] == 0
    assert spearman(torch.tensor([1, 1, 2]), torch.tensor([1, 1, 3])) == pytest.approx(1)
    scores = {"prefix_kl": 0.01, "clarified_kl": 0.01, "kl": 0.01, "violation": 0, "spearman": 0.98}
    winner, failures = architecture_choice({"transformer": scores, "lstm": scores},
                                           {"transformer": 2, "lstm": 1}, 0.5)
    assert winner == "lstm"
    assert not any(failures.values())


def test_concurrent_workers_claim_unique_tasks(tmp_path, monkeypatch):
    root = tmp_path / "suite"
    workflow.prepare(root, CATALOG, "smoke")
    queue = read(root / "queue.json")
    queue["tasks"] = queue["tasks"][:2]
    save_json(root / "queue.json", queue)
    barrier = Barrier(2)

    def run(*args):
        barrier.wait(timeout=10)
        return {"rows": []}

    monkeypatch.setattr(workflow, "_execute", run)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(workflow.work, root, "all", torch.device("cpu"), 1) for _ in range(2)]
        assert [job.result()["completed_here"] for job in jobs] == [1, 1]
    assert workflow.work(root, "all", torch.device("cpu"))["completed_here"] == 0


def test_epoch_resume_preserves_result(tmp_path):
    profile, catalog = load_catalog(CATALOG, "smoke")
    profile.update(epochs=3, patience=3)
    ds = {"group": "static-discrete", "t": 8, "k": 1, "intent": catalog["b1-mess3"]}
    configuration, = search_configs("lstm", False, profile, ds["group"])
    task = workflow._fit_task(profile, "search", ds, "lstm", 0, configuration, 0, 4)
    first = tmp_path / "first"
    second = tmp_path / "second"
    claimed = first / "tasks" / task["id"]
    retry = second / "tasks" / task["id"]
    device = torch.device("cpu")
    timer = iter([False, True])
    assert workflow._fit(first, claimed, task, profile, device, lambda: next(timer)) is None
    checkpoint = torch.load(claimed / "resume.pt", weights_only=True)
    assert checkpoint["epoch"] == 1
    resumed = workflow._fit(first, claimed, task, profile, device, lambda: False)
    uninterrupted = workflow._fit(second, retry, task, profile, device, lambda: False)
    assert resumed["metrics"] == uninterrupted["metrics"]
    for event_a, event_b in zip(resumed["history"], uninterrupted["history"]):
        assert {k: v for k, v in event_a.items() if k != "seconds"} == {
            k: v for k, v in event_b.items() if k != "seconds"
        }


def test_smoke_handoff(tmp_path):
    root = tmp_path / "smoke"
    workflow.prepare(root, CATALOG, "smoke")
    for phase in ("oracle", "search", "repeat", "scale", "sizing", "refit", "benchmark", "test"):
        assert workflow.work(root, "all", torch.device("cpu"))["phase"] == phase
        state = workflow.collect(root)
    assert state["phase"] == "done"
    report = read(root / "report.json")
    assert report["status"] == "complete"
    assert report["stage1"]["smoke_fixture"]
    assert len(report["stage2"]["finalists"]) == 8
    assert report["stage3"]["test_size"] == 2 * report["stage3"]["validation_size"]
    assert all(entry["test_metrics"]["clarified_kl"] >= 0 for entry in report["stage3"]["groups"].values())
    assert (root / "oracle.csv").is_file()
    assert (root / "scaling-static-discrete-kl.svg").is_file()
