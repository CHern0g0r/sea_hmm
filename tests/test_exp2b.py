import csv
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from sea_hmm.config import _read_yaml
from sea_hmm.experiments import exp2, exp2b
from sea_hmm.experiments.data import materialize_split, random_stream
from sea_hmm.experiments.models import SequenceClassifier
from sea_hmm.experiments.sea import _extensions
from sea_hmm.experiments.training import classifier_logits, sampled_lookaheads
from sea_hmm.selection.convergence import BATCH1_BASE_PROCESSES
from sea_hmm.selection.oracle import kl

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "cfg"


def configuration(tmp_path, process="anchored_cpg", model="lstm"):
    case = next(case for case in exp2.load_base_cases(CONFIG_ROOT) if case.name == process)
    base = _read_yaml(CONFIG_ROOT / "models" / "base" / f"{model}.yaml")
    cell = exp2.Cell(case.name, model, 16, 3)
    config, pool = exp2.cell_config(case, cell, base, "smoke", 42, tmp_path, "test", "cpu")
    return case, base, cell, config, pool


def test_matrix_and_nested_cutoffs(tmp_path):
    cases = exp2.load_base_cases(CONFIG_ROOT, names=BATCH1_BASE_PROCESSES)
    cells = exp2b.matrix(cases, "production")
    assert len(cells) == len({cell.path for cell in cells}) == 20
    assert sum(cell.members for cell in cells) == 60
    assert {cell.train_size for cell in cells} == {100, 100_000}
    pilots = exp2b.matrix(cases, "pilot")
    assert {cell.process for cell in pilots} == {"anchored_gaussian", "anchored_mess3"}
    assert len(pilots) == 4

    case, base, _, config, _ = configuration(tmp_path)
    full = sampled_lookaheads(config, 100_000, "train:1")
    torch.testing.assert_close(full[:100], sampled_lookaheads(config, 100, "train:1"))
    assert set(full.tolist()) == set(range(case.lookahead + 1))
    assert not torch.equal(full[:100], sampled_lookaheads(config, 100, "train:2"))
    assert not torch.equal(full[:100], sampled_lookaheads(config, 100, "validation"))
    assert exp2b.design_id(case, base, "production", 42) != exp2.design_id(case, base, "production", 42)


@pytest.mark.parametrize("model_type", ["lstm", "transformer"])
def test_truncated_inputs_mask_hidden_tokens_and_keep_anchor(tmp_path, model_type):
    case, _, _, config, _ = configuration(tmp_path, model=model_type)
    intent = case.build()
    test = materialize_split(intent, config, "test")
    anchors = test.anchors[:2]
    prefix = test.prefix_lengths[:2]
    lengths = prefix + torch.tensor([0, 2])
    observations = test.observations[:2]
    masked = (torch.arange(observations.shape[1]) >= lengths[:, None])
    modified = observations.masked_fill(masked, 999)
    model = SequenceClassifier(config.model, num_symbols=intent.hmm.num_symbols,
                               num_targets=intent.target_probs.shape[1],
                               max_length=case.prefix_length + case.lookahead, anchored=True).eval()
    assert anchors[0] >= lengths[0] and anchors[1] < lengths[1]
    with torch.inference_mode():
        logit = classifier_logits(model, observations, lengths, anchors, config.device)
        same = classifier_logits(model, modified, lengths, anchors, config.device)
    torch.testing.assert_close(logit, same)


@pytest.mark.parametrize("process", ["anchored_cpg", "anchored_gaussian", "static_gaussian_dynamics_only"])
def test_shared_rollout_horizons_match_direct_hmm(tmp_path, monkeypatch, process):
    case, _, _, config, pool = configuration(tmp_path, process)
    intent = case.build()
    test = materialize_split(intent, config, "test").select(slice(0, 2))
    rng = random_stream(config.seed, "exp2:continuations")
    full, lengths, anchors, weights = _extensions(intent, test, pool, rng, None)
    expected = []
    target_args = {} if test.anchors is None else {"anchors": test.anchors}
    unextended = intent.predict_target(test.observations, lengths=test.prefix_lengths, **target_args)
    seen = []

    def uniform_logits(members, observations, input_lengths, input_anchors, config):
        width = int(input_lengths.max())
        expected.append((observations[:, :width].clone(), input_lengths.clone(), input_anchors))
        count = intent.target_probs.shape[1]
        return torch.full((len(observations), len(members), count), 1 / count, dtype=torch.float64).log()

    sample = intent.sample_continuations

    def record_sample(*args, **kwargs):
        seen.append(True)
        return sample(*args, **kwargs)

    monkeypatch.setattr(intent, "sample_continuations", record_sample)
    monkeypatch.setattr(exp2b, "_log_predictions", uniform_logits)
    monkeypatch.setattr(exp2, "_log_predictions", uniform_logits)
    scores = exp2b.evaluate_cell(intent, [None] * 3, test, config, pool)

    assert len(seen) == 1
    assert len(expected) == len(scores) == case.lookahead + 1
    for key in (*exp2b.GAINS, "oracle_gain"):
        assert torch.equal(scores[0][key], torch.zeros_like(scores[0][key]))
    for h, (observations, input_lengths, input_anchors) in enumerate(expected[1:], start=1):
        torch.testing.assert_close(input_lengths, lengths - (case.lookahead - h))
        torch.testing.assert_close(observations, full[:, :case.prefix_length + h])
        if anchors is not None:
            torch.testing.assert_close(input_anchors, anchors)
        extended = intent.predict_target(observations, lengths=input_lengths,
                                         **({} if anchors is None else {"anchors": anchors}))
        original = unextended.repeat_interleave(weights.shape[1], dim=0)
        expected_gain = kl(extended, original.log()).reshape(weights.shape).mean(dim=1)
        torch.testing.assert_close(scores[h]["oracle_gain"], expected_gain, atol=1e-10, rtol=0)


def test_variable_trainer_and_complete_horizon_output(tmp_path, monkeypatch):
    case, base, cell, _, _ = configuration(tmp_path)
    # Tiny sizes preserve the real trainer, evaluator, and TensorBoard code paths.
    tiny = replace(exp2b.PROFILES["smoke"], sizes=(4, 8), batch_size=4, validation_size=4, test_size=2, draws=2,
                   epochs=2)
    monkeypatch.setitem(exp2b.PROFILES, "smoke", tiny)
    cell = replace(cell, train_size=4)
    exp2b.run_cell(case, cell, base, "smoke", 42, tmp_path, "test", "cpu", None)
    complete = exp2b.completed_cell(cell, case, base, "smoke", 42, tmp_path)
    assert complete is not None
    output = (tmp_path / complete["metrics_path"]).parent
    history = exp2.read(output / "training_history.json")
    for epoch in (1, 2):
        counts = [row["train_lookahead_counts"] for row in history if row["epoch"] == epoch]
        assert len(counts) == 3 and counts[0] == counts[1] == counts[2]
        assert sum(counts[0]) == cell.train_size
    assert sum(complete["validation_lookahead_counts"]) == tiny.validation_size
    session, = (output / "tensorboard").iterdir()
    events = EventAccumulator(str(session / "member_0")).Reload()
    for tag in ("loss/train_nll", "loss/validation_nll"):
        assert [event.step for event in events.Scalars(tag)] == [1, 2]
    with (output / "per_episode.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (case.lookahead + 1) * tiny.test_size
    assert exp2b.summarize([cell], {case.name: case}, {cell.model: base}, "smoke", 42, tmp_path)
    assert len(list((tmp_path / "figures").glob("*.svg"))) == 2
    with (output / "per_episode.csv").open("a", encoding="utf-8") as stream:
        stream.write("0,0\n")
    assert exp2b.completed_cell(cell, case, base, "smoke", 42, tmp_path) is None


def test_production_reuses_original_cohort_and_pairs_saved_endpoints(tmp_path, monkeypatch):
    case, base, cell, _, _ = configuration(tmp_path, model="transformer")
    cell = replace(cell, train_size=4)
    tiny = replace(exp2.PROFILES["production"], sizes=(4, 8), batch_size=4, validation_size=4,
                   test_size=2, draws=2, epochs=1)
    monkeypatch.setitem(exp2.PROFILES, "production", tiny)
    monkeypatch.setitem(exp2b.PROFILES, "production", tiny)
    baseline = tmp_path / "original"
    exp2.run_cell(case, cell, base, "production", 42, baseline, "fixed", "cpu")
    cohort, = (baseline / "cohorts").glob("*.pt")
    modified_at = cohort.stat().st_mtime_ns
    root = tmp_path / "variable"
    exp2b.run_cell(case, cell, base, "production", 42, root, "variable", "cpu", baseline)
    assert cohort.stat().st_mtime_ns == modified_at
    assert not (root / "cohorts").exists()
    assert exp2b.summarize([cell], {case.name: case}, {cell.model: base}, "production", 42, root)
    with (root / "exp2_endpoint_comparison.csv").open(newline="", encoding="utf-8") as stream:
        comparisons = list(csv.DictReader(stream))
    assert [(int(row["horizon"]), row["metric"]) for row in comparisons] == [
        (0, "single_kl"), *((case.lookahead, metric) for metric in exp2b.GAINS)
    ]
    for row in comparisons:
        assert float(row["exp2b"]) - float(row["exp2"]) == pytest.approx(float(row["paired_delta"]))
