from itertools import product
from pathlib import Path

import pytest
import torch

from sea_hmm.experiments import exp2, exp7, exp8
from sea_hmm.experiments.data import observation_model
from sea_hmm.experiments.ensemble import load_artifact, publish_artifact, train_member
from sea_hmm.experiments.exp8_reporting import order_comparisons, summarize, threshold
from sea_hmm.experiments.exp8_scores import make_cache
from sea_hmm.selection.oracle import kl
from sea_hmm.selection.storage import read

CONFIG = Path(__file__).resolve().parents[1] / "cfg"


def suite(tmp_path, profile="smoke"):
    return exp8.Suite(tmp_path / "exp8", tmp_path / "exp7", CONFIG, profile, 42)


def test_matrix(tmp_path):
    run = suite(tmp_path, "production")
    assert len(run.cells()) == 24
    assert sum(run.reused(c, m) for c in run.cells() for m in exp8.MEMBERS) == 24
    assert sum(len(run.variants(c)) for c in run.cells()) == 48
    for p, t, maximum in ((exp8.CPG, 16, 8), (exp8.MESS, 32, 32)):
        case = run.cases[p]
        assert (case.prefix_length, case.lookahead) == (t, maximum)
    assert run.cases[exp8.CPG].config["target_probs"][0] == [.85, .075, .075]


def test_cutoff_and_order():
    bald = torch.tensor([.1, .1, .2])
    assert threshold(bald, torch.tensor([False, True, False])) is None
    assert threshold(bald, torch.tensor([False, False, True])) == pytest.approx(.1)
    assert threshold(torch.arange(20), torch.arange(20) == 0) == 19
    rows = [dict(process="p", model="m", k=1, estimator="l2", variant=e, split=s,
                 steps=e*100, mae=1/e, violation_rate=rate)
            for e, rate in ((1, .1), (2, .05), (5, .02)) for s in exp8.SPLITS]
    result, = order_comparisons(rows)
    assert (result["selected_epoch"], result["earlier_epoch"], result["additional_steps"]) == (2, 1, 100)
    assert order_comparisons(rows[:2])[0]["status"] == "no_qualifying_epoch"


@pytest.mark.parametrize("process", (exp8.MESS, exp8.CPG))
def test_sampled_gain_against_enumerated_joint(tmp_path, process):
    run = suite(tmp_path)
    cell = exp7.Cell(process, "lstm", 32)
    config, pool = run.configs(cell, "cpu")
    intent = run.cases[process].build()
    _, val, _ = exp2.fixed_splits(intent, config, pool)
    episodes = val.select(slice(0, 3))
    cache = make_cache(intent, episodes, 42, "validation", 2048, (1, 2, 4))
    x = cache["prefix"]
    anchors = episodes.anchors
    if process == exp8.MESS:
        assert (anchors == x.shape[1] + 1).all()
    alphabet = range(observation_model(intent).num_symbols)
    for k in (1, 2, 4):
        suffix = torch.tensor(list(product(alphabet, repeat=k)))
        flat = torch.cat((x[:, None].expand(-1, len(suffix), -1),
                          suffix[None].expand(len(x), -1, -1)), dim=2).flatten(0, 1)
        markers = {} if anchors is None else {"anchors": anchors.repeat_interleave(len(suffix))}
        truth = intent.predict_target(flat, **markers).unflatten(0, (len(x), len(suffix)))
        weights = intent.log_likelihood(flat).reshape(len(x), -1).softmax(dim=1)
        exact = (weights * kl(truth, cache["truth"][:, None].log())).sum(1)
        mean, se, _ = cache["oracle"][k].unbind(1)
        assert ((mean - exact).abs() <= 6 * se + 1e-10).all()


def test_smoke_reuse_and_recovery(tmp_path):
    run = suite(tmp_path)
    run.source.prepare()
    with pytest.raises(FileNotFoundError):
        exp8.prepare(run)
    for model in exp2.MODELS:
        cell = exp7.Cell(exp8.MESS, model, 32)
        intent, config, _, (train, val, _) = run.source.dataset(cell)
        for m in range(run.source.settings.members):
            publish_artifact(*run.member(cell, m),
                             lambda: train_member(intent, config, train, val, m, run.stream(cell),
                                                  snapshot_epochs=run.epochs))
    exp8.prepare(run)
    with pytest.raises(FileNotFoundError):
        exp8.score(run, "cpu")
    exp8.work(run, "cpu")
    with pytest.raises(ValueError, match="missing Experiment 8 score"):
        summarize(run)
    exp8.score(run, "cpu")
    cell = exp7.Cell(exp8.MESS, "lstm", 32)
    best, identity = run.artifact(cell, "scores-best")
    time = best.stat().st_mtime_ns
    missing, _ = run.artifact(cell, "scores-2")
    missing.unlink()
    exp8.score(run, "cpu")
    assert missing.exists() and best.stat().st_mtime_ns == time
    artifact = load_artifact(best, identity)
    assert [m["path"] for m in artifact["provenance"]][:2] == [str(run.source.member_path(cell, m)) for m in (0, 1)]
    for split in exp8.SPLITS:
        cache = load_artifact(*run.cache(exp8.MESS, split))
        assert artifact["fingerprints"][split] == [cache["prefix_digest"], cache["draw_digest"]]
        for k, row in artifact["splits"][split].items():
            torch.testing.assert_close(row["gap"], row["l1"] - row["l2"])
            assert (row["gap"] >= -1e-10).all()
            assert torch.equal(row["bald"], artifact["splits"][split][1]["bald"])
    summarize(run)
    assert read(run.root / "report.json")["split_horizon_evaluations"] == 128
