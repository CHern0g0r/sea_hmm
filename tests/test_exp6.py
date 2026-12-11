from dataclasses import replace
from pathlib import Path

import pytest
import torch

from sea_hmm.config import _build_experiment
from sea_hmm.experiments import exp2, exp5, exp6
from sea_hmm.experiments.data import generate_batches, random_stream
from sea_hmm.experiments.ensemble import load_artifact, publish_artifact
from sea_hmm.experiments.exp6_shifts import residual_config, shifted_config
from sea_hmm.experiments.models import SequenceClassifier
from sea_hmm.experiments.ood_metrics import binary_metrics, hard_indices, paired_intervals
from sea_hmm.experiments.sea import _extensions
from sea_hmm.experiments.training import model_arguments
from sea_hmm.selection.convergence import load_base_cases
from sea_hmm.selection.storage import read, save_json

CONFIG = Path(__file__).resolve().parents[1] / "cfg"


def build(config):
    return _build_experiment(config, device="cpu", dtype=torch.float64)


def components(intent):
    return (intent.hmm,) if hasattr(intent, "hmm") else intent.components


def test_production_controls_and_stationary_dynamics_shifts():
    cases = {case.name: case for case in load_base_cases(CONFIG)}
    conditions = exp6.conditions(cases)
    assert len(conditions) == 17
    assert {c.case.name for c in conditions if c.control == "matched"} == {
        "anchored_gaussian", "static_gaussian_dynamics_only", "static_gaussian_mean_separated",
    }
    for condition in conditions:
        case = condition.case
        if condition.control != "main":
            continue
        original = case.build()
        for severity in ("near", "far"):
            changed = build(shifted_config(case.config, "dynamics", severity))
            assert torch.equal(original.target_probs, changed.target_probs)
            x = original.sample([1] * 15, case.lookahead, generator=torch.Generator().manual_seed(5))
            prefix = x.trajectory.observations[:, :1]
            assert torch.allclose(original.log_likelihood(prefix), changed.log_likelihood(prefix))
            for old, new in zip(components(original), components(changed)):
                diagonal = old._transition.diag()
                if severity == "near":
                    expected = diagonal - .05
                elif "mess3" in case.name:
                    expected = .05 * diagonal
                    cycle = torch.eye(3, dtype=torch.float64).roll(1, dims=1)
                    assert torch.allclose(new._transition, .05 * old._transition + .95 * cycle)
                else:
                    expected = .05 + .15 * diagonal
                assert torch.allclose(new._transition.diag(), expected)


def test_shifted_mixture_likelihood_and_repeated_emission_components():
    case = load_base_cases(CONFIG, names=("static_mess3_three_class",))[0]
    shifted = build(shifted_config(case.config, "emissions", "far", .5))
    original = case.build()
    for old, new in zip(original.components, shifted.components):
        expected = .6 * old._categorical + .4 * old._categorical.new_tensor([.9, .05, .05])
        assert torch.allclose(new._categorical, expected)
        assert torch.equal(old._transition, new._transition)
    x = torch.tensor([[0, 1, 2], [0, 0, 2]])
    expected = torch.stack([c.log_likelihood(x) for c in shifted.components]).exp().mean(dim=0).log()
    assert torch.allclose(shifted.log_likelihood(x), expected)
    posterior = shifted.intent_posterior(x)
    assert torch.equal(posterior[:, 1], posterior[:, 2])

    residual = residual_config(case.config)
    assert residual["target_probs"][0] == [.60, .20, .20]
    assert residual["target_probs"][1:] == case.config["target_probs"][1:]


def test_gaussian_emission_coordinates():
    for case in load_base_cases(CONFIG, names=("anchored_gaussian", "static_gaussian_mean_separated")):
        altered = shifted_config(case.config, "emissions", "far", .5)
        old = case.config.get("components", [case.config.get("hmm")])
        new = altered.get("components", [altered.get("hmm")])
        for original, shifted in zip(old, new):
            previous, current = original["emissions"], shifted["emissions"]
            if isinstance(previous, dict):
                assert current["stds"] == previous["stds"]
                assert current["means"] == [[row[0] + 1.5, row[1]] for row in previous["means"]]
            else:
                assert current == [[mean + 1.5, std] for mean, std in previous]
            assert original["transition_probs"] == shifted["transition_probs"]


def test_tied_scores_and_paired_hard_id_metrics():
    ids = torch.tensor([0., 0., 1., 1.])
    ood = torch.tensor([1., 2.])
    expected = {"auroc": .875, "auprc": .8333333333333333, "fpr95": .5}
    assert binary_metrics(ids, ood) == pytest.approx(expected)
    assert binary_metrics(torch.zeros(9), torch.zeros(2)) == {"auroc": .5, "auprc": .5, "fpr95": 1.}
    hard = hard_indices(torch.tensor([.8, .9, .3, .4, .9, .9]))
    assert hard.tolist() == [1, 4]
    intervals = paired_intervals(ids, ids, ood, ood, torch.tensor([2]), torch.Generator().manual_seed(4), 12)
    assert set(intervals.values()) == {0.}


@pytest.mark.parametrize("process,architecture", [("anchored_gaussian", "lstm"), ("anchored_mess3", "transformer")])
@torch.inference_mode()
def test_larger_scoring_batches_preserve_continuation_predictions(tmp_path, process, architecture):
    suite = exp5.load_suite(tmp_path, CONFIG, "production")
    intent = suite.cases[process].build()
    config, _ = suite.config(exp2.Cell(process, architecture, 5000, 40))
    models = [SequenceClassifier(config.model, **model_arguments(intent, config)).eval() for _ in range(2)]
    batch = next(generate_batches(intent, config, 5, 5, "test"))
    values, lengths, anchors, weights = _extensions(intent, batch, config, random_stream(config.seed, "test"), None)
    assert weights.shape == (5, 128)
    original = exp2.extension_log_predictions(models, values, lengths, anchors, weights.shape, config)
    updated = replace(config, evaluation=replace(config.evaluation, batch_size=exp6.SCORE_BATCH_SIZE))
    actual = exp2.extension_log_predictions(models, values, lengths, anchors, weights.shape, updated)
    torch.testing.assert_close(actual, original, rtol=1e-6, atol=1e-6)


def test_failed_member_can_be_retried_and_incompatible_inputs_are_rejected(tmp_path):
    path = tmp_path / "member.pt"

    def interrupted():
        raise InterruptedError("worker terminated")

    with pytest.raises(InterruptedError):
        publish_artifact(path, "first", interrupted)
    assert not path.exists()
    assert publish_artifact(path, "first", lambda: {"member": 1})
    assert not publish_artifact(path, "first", interrupted)
    assert load_artifact(path, "first")["member"] == 1
    with pytest.raises(ValueError, match="incompatible artifact"):
        load_artifact(path, "second")

    source = exp5.load_suite(tmp_path / "source", CONFIG, "smoke")
    with pytest.raises(ValueError, match="requires its own suite directory"):
        exp6.Suite(source.root, source)
    source.prepare()
    save_json(source.root / "selection.json", {"suite_identity": "different-suite", "cells": []})
    with pytest.raises(ValueError, match="incompatible Experiment 5 selection"):
        exp6.freeze(exp6.Suite(tmp_path / "ood", source))
    design = read(source.root / "design.json")
    design["design"]["seed"] += 1
    save_json(source.root / "design.json", design)
    with pytest.raises(ValueError, match="incompatible Experiment 5 suite design"):
        source.verify()
