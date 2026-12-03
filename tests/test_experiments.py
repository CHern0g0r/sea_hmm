import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from sea_hmm.config import _build_experiment
from sea_hmm.data import AnchoredIntent
from sea_hmm.experiments.config import ModelConfig, load_run_config
from sea_hmm.experiments.data import Episodes, generate_batches, load_dataset, materialize_split, save_dataset
from sea_hmm.experiments.models import SequenceClassifier
from sea_hmm.experiments.sea import _score_extensions, continuation_terms, entropy, oracle_terms
from sea_hmm.hmm import StateEmittingHMM


RECIPES = Path(__file__).resolve().parents[1] / "cfg" / "exp" / "mock"


def _small_recipe(tmp_path, name, mode, device="cpu"):
    original = RECIPES / f"{name}.yaml"
    raw = yaml.safe_load(original.read_text(encoding="utf-8"))
    raw.update(intent=str((original.parent / raw["intent"]).resolve()), output_dir="output", device=device)
    raw["data"].update(
        mode=mode, dataset_path="episodes.pt", prefix_lengths=[3, 5], train_size=12, validation_size=5, test_size=4
    )
    raw["training"].update(epochs=1, batch_size=4, ensemble_size=2)
    raw["evaluation"].update(batch_size=3, num_continuations=5)
    raw["tensorboard"]["log_every_n_steps"] = 2
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _cli(tmp_path, command, config_path):
    result = subprocess.run(
        [sys.executable, "-m", "sea_hmm.experiments", command, str(config_path)],
        cwd=tmp_path, env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _assert_run(tmp_path, config_path):
    _cli(tmp_path, "run", config_path)
    output = tmp_path / "output"
    resolved = load_run_config(output / "resolved.yaml")
    original = load_run_config(config_path)
    assert resolved == original
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["episodes"] == original.data.test_size
    method = original.evaluation.continuation_method
    assert metrics["continuations"] == {"method": method, "count": 27 if method == "enumerate" else 5}
    assert metrics["single"]["epistemic_disagreement"] == 0
    assert metrics["oracle"]["total"] == pytest.approx(
        sum(metrics["oracle"][term] for term in ("residual", "specification", "excess_risk"))
    )
    assert metrics["ensemble"]["total"] == pytest.approx(sum(metrics["ensemble"][term] for term in (
        "effective_residual", "specification_lower_bound", "epistemic_disagreement"
    )))
    history = json.loads((output / "training_history.json").read_text(encoding="utf-8"))
    assert len(history) == 2 and history[0]["seed"] != history[1]["seed"]
    for member in range(2):
        checkpoint = torch.load(output / "checkpoints" / f"member_{member}.pt", weights_only=True)
        assert checkpoint["validation_nll"] == history[member]["validation_nll"]
        assert checkpoint["model"]["output.1.bias"].numel() == len(original.intent["target_probs"][0])
    with (output / "per_episode.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == original.data.test_size
    assert all("oracle.specification_gap" in row for row in rows)
    if original.intent["type"] == "anchored":
        assert all(int(row["anchor"]) == int(row["prefix_length"]) - 1 for row in rows)
    else:
        assert all(row["anchor"] == "" for row in rows)

    if original.tensorboard.enabled:
        _assert_tensorboard_events(output, original, metrics, history, rows)


def _assert_tensorboard_events(output, config, metrics, history, rows):
    session, = (output / "tensorboard").iterdir()
    assert {path.name for path in session.iterdir()} == {"member_0", "member_1", "summary"}
    for member, record in enumerate(history):
        events = EventAccumulator(str(session / f"member_{member}")).Reload()
        assert [event.step for event in events.Scalars("train/batch/combined/nll")] == [2, 3]
        assert [event.step for event in events.Scalars("train/epoch/combined/accuracy")] == [1]
        assert events.Scalars("train/epoch/combined/nll")[0].value == pytest.approx(record["train_nll"])
        assert events.Scalars("validation/epoch/combined/nll")[0].value == pytest.approx(record["validation_nll"])
        assert events.Scalars("run/best_epoch")[0].value == 1
        assert events.Scalars("optimizer/learning_rate")[0].value == pytest.approx(config.training.learning_rate)
        assert events.Scalars("performance/epoch_seconds")[0].value > 0
        assert events.Scalars("performance/train_episodes_per_second")[0].value > 0
        assert "run/member_seed/text_summary" in events.Tags()["tensors"]
        assert ("performance/peak_cuda_memory_mib" in events.Tags()["scalars"]) == (config.device.type == "cuda")
        for view in ("prefix", "full"):
            assert events.Scalars(f"validation/epoch/{view}/macro_f1")[0].step == 1
            assert events.Scalars(f"validation/epoch/{view}/balanced_accuracy")[0].step == 1

    summary = EventAccumulator(str(session / "summary")).Reload()
    for mode in config.evaluation.modes:
        for term, value in metrics[mode].items():
            assert summary.Scalars(f"sea/{mode}/{term}")[0].value == pytest.approx(value)
    assert summary.Scalars("run/lookahead")[0].value == config.data.lookahead
    assert summary.Scalars("run/continuation_count")[0].value == metrics["continuations"]["count"]
    assert "run/continuation_method/text_summary" in summary.Tags()["tensors"]
    for view in ("prefix", "full"):
        assert summary.Scalars(f"test/{view}/accuracy")[0].value == pytest.approx(
            metrics["classifier"][f"{view}_accuracy"]
        )
        assert summary.Scalars(f"test/{view}/brier")[0].value >= 0
        assert 0 <= summary.Scalars(f"test/{view}/ece")[0].value <= 1
        assert f"test/{view}/calibration/text_summary" in summary.Tags()["tensors"]
        assert f"test/{view}/confusion_matrix/text_summary" in summary.Tags()["tensors"]
        for label in range(len(config.intent["target_probs"][0])):
            support = sum(int(row["target"]) == label for row in rows)
            tag = f"test/{view}/class_{label}"
            assert summary.Scalars(f"{tag}/support")[0].value == support
            assert (f"{tag}/precision_recall" in summary.Tags()["tensors"]) == (0 < support < len(rows))


@pytest.mark.parametrize("name", ("static_mess3_transformer", "anchored_gaussian_lstm"))
@pytest.mark.parametrize("mode", ("pre_generated", "online"))
def test_recipe_cli(tmp_path, name, mode):
    path = _small_recipe(tmp_path, name, mode)
    if mode == "pre_generated":
        _cli(tmp_path, "generate", path)
        assert not (tmp_path / "output" / "tensorboard").exists()
    _assert_run(tmp_path, path)
    assert (tmp_path / "episodes.pt").exists() == (mode == "pre_generated")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("name", ("static_mess3_transformer", "anchored_gaussian_lstm"))
def test_cuda_recipe(tmp_path, name):
    _assert_run(tmp_path, _small_recipe(tmp_path, name, "online", "cuda"))


def test_tensorboard_reruns_and_disabled_tracking(tmp_path):
    path = _small_recipe(tmp_path, "anchored_gaussian_lstm", "online")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["training"]["epochs"] = 2
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "output"
    _cli(tmp_path, "run", path)
    first_session, = (output / "tensorboard").iterdir()
    events = EventAccumulator(str(first_session / "member_0")).Reload()
    assert [event.step for event in events.Scalars("train/batch/combined/nll")] == [2, 3, 5, 6]
    assert [event.step for event in events.Scalars("validation/epoch/combined/accuracy")] == [1, 2]
    validation = events.Scalars("validation/epoch/combined/nll")
    best_epoch = torch.load(output / "checkpoints/member_0.pt", weights_only=True)["epoch"]
    assert best_epoch == min(validation, key=lambda event: event.value).step
    _cli(tmp_path, "run", path)
    sessions = set((output / "tensorboard").iterdir())
    assert first_session in sessions and len(sessions) == 2

    config["output_dir"] = "disabled"
    config["tensorboard"]["enabled"] = False
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    _cli(tmp_path, "run", path)
    disabled = tmp_path / "disabled"
    assert not (disabled / "tensorboard").exists()
    for name in ("training_history.json", "metrics.json", "per_episode.csv"):
        assert (disabled / name).read_bytes() == (output / name).read_bytes()
    for member in (0, 1):
        name = f"checkpoints/member_{member}.pt"
        expected = torch.load(output / name, weights_only=True)
        actual = torch.load(disabled / name, weights_only=True)
        torch.testing.assert_close(actual.pop("model"), expected.pop("model"), atol=0, rtol=0)
        assert actual == expected

    config.pop("tensorboard")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert not load_run_config(path).tensorboard.enabled


def test_dataset_round_trip_and_seeded_splits(tmp_path):
    config = load_run_config(_small_recipe(tmp_path, "anchored_gaussian_lstm", "pre_generated"))
    intent = _build_experiment(config.intent, device=config.device, dtype=torch.float64)
    save_dataset(intent, config)
    splits = load_dataset(config)
    for name, episodes in splits.items():
        recreated = materialize_split(intent, config, name)
        for field, stored in episodes.tensors().items():
            torch.testing.assert_close(stored, recreated.tensors()[field])
    assert not torch.equal(splits["train"].observations[:4], splits["test"].observations)

    def first_batch(epoch):
        return next(generate_batches(intent, config, 12, 4, f"training-epoch:{epoch}"))

    torch.testing.assert_close(first_batch(1).observations, first_batch(1).observations)
    assert not torch.equal(first_batch(1).observations, first_batch(2).observations)
    with pytest.raises(ValueError, match="incompatible HMM or data settings"):
        load_dataset(replace(config, seed=config.seed + 1))


@pytest.mark.parametrize("kind", ("transformer", "lstm"))
def test_classifier_padding_and_anchor(kind):
    torch.manual_seed(42)
    classifier = SequenceClassifier(
        ModelConfig(kind, width=8, layers=1, dropout=0), num_symbols=None, num_targets=3,
        max_length=5, anchored=True
    ).eval()
    prefix = torch.tensor([[0.5, -1.0, 2.0]])
    padded = torch.tensor([[0.5, -1.0, 2.0, float("nan"), float("nan")]])
    lengths, anchor = torch.tensor([3]), torch.tensor([1])
    with torch.no_grad():
        original = classifier(prefix, lengths, anchor)
        torch.testing.assert_close(classifier(padded, lengths, anchor), original)
        assert not torch.allclose(classifier(padded, lengths, torch.tensor([0])), original)


def test_oracle_decomposition_with_perfect_clarification():
    posterior = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    targets = torch.eye(2, dtype=torch.float64)
    prediction = torch.tensor([[0.6, 0.4]], dtype=torch.float64)
    terms = oracle_terms(posterior, targets, prediction.log(), targets[None], posterior)
    torch.testing.assert_close(terms["residual"], posterior.new_zeros(1))
    torch.testing.assert_close(terms["specification"], entropy(posterior))
    torch.testing.assert_close(terms["specification_lower_bound"], entropy(posterior))
    torch.testing.assert_close(terms["specification_gap"], posterior.new_zeros(1))
    torch.testing.assert_close(terms["total"], -prediction.log().mean(dim=-1))
    torch.testing.assert_close(terms["excess_risk"], terms["total"] - entropy(posterior))


def test_weighted_ensemble_decomposition_and_single_model_reduction():
    predictions = torch.tensor([[[[0.95, 0.05], [0.5, 0.5]], [[0.8, 0.2], [0.1, 0.9]]]], dtype=torch.float64)
    weights = torch.tensor([[0.25, 0.75]], dtype=torch.float64)
    terms = continuation_terms(predictions.log(), weights)
    member_probs = (predictions * weights[:, None, :, None]).sum(dim=2)
    expected_residual = (entropy(predictions) * weights[:, None]).sum(dim=2).mean(dim=1)
    member_entropy = entropy(member_probs).mean(dim=1)
    ensemble_entropy = entropy(member_probs.mean(dim=1))
    torch.testing.assert_close(terms["effective_residual"], expected_residual)
    torch.testing.assert_close(terms["specification_lower_bound"], member_entropy - expected_residual)
    torch.testing.assert_close(terms["epistemic_disagreement"], ensemble_entropy - member_entropy)
    assert terms["epistemic_disagreement"].item() > 0
    single = continuation_terms(predictions[:, :1].log(), weights)
    assert single["epistemic_disagreement"].item() == 0
    torch.testing.assert_close(single["total"], single["effective_residual"] + single["specification_lower_bound"])


def test_weighted_enumeration_skips_impossible_suffixes(tmp_path):
    config = load_run_config(_small_recipe(tmp_path, "static_mess3_transformer", "online"))
    config = replace(
        config, data=replace(config.data, lookahead=2), evaluation=replace(config.evaluation, modes=["oracle"])
    )
    hmm = StateEmittingHMM([[1]], categorical=[[0.75, 0.25, 0]], device="cpu")
    intent = AnchoredIntent(hmm, [[1, 0]], anchor=0)
    batch = Episodes.from_sample(intent.sample([2, 3], 2), width=5)
    suffixes = list(product(range(3), repeat=2))
    oracle, _, weights = _score_extensions(intent, [], batch, config, None, torch.tensor(suffixes))
    probabilities = (0.75, 0.25, 0)
    expected = weights.new_tensor([probabilities[i] * probabilities[j] for i, j in suffixes])
    torch.testing.assert_close(weights, expected.expand(2, -1))
    assert (oracle[weights == 0] == 0).all()
    assert (oracle[..., 0][weights > 0] == 1).all()
