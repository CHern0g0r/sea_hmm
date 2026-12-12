from pathlib import Path

import pytest
import torch

from sea_hmm.experiments.exp7 import BASE_CHANNEL, CHANNELS, PROCESSES, Cell, Suite
from sea_hmm.experiments.exp7_reporting import comparison, sensitivity
from sea_hmm.experiments.exp7_scores import TOLERANCE, channel_check, posterior_for, residual_check

CONFIG = Path(__file__).resolve().parents[1] / "cfg"


def test_production_matrix(tmp_path):
    suite = Suite(tmp_path, CONFIG, "production", 42)
    cells = list(suite.cells())
    assert len(cells) == len(set(cells)) == 68
    assert len({suite.path(cell) for cell in cells}) == 68
    assert suite.settings.members == 20
    assert suite.settings.training.sizes == (200, 1_000, 5_000, 25_000, 100_000)
    assert suite.settings.horizons == (1, 2, 4, 8, 16, 32)
    assert suite.snapshot_epochs(cells[0]) == (1, 2, 5, 10, 25, 50)
    assert not suite.snapshot_epochs(cells[1])


@pytest.mark.parametrize("process", PROCESSES)
def test_paired_cohorts_and_exact_controls(tmp_path, process):
    suite = Suite(tmp_path, CONFIG, "smoke", 42)
    cell = Cell(process, "lstm", suite.high)
    intent, base_config, _, (train, val, test) = suite.dataset(cell)
    _, _, _, (small, small_val, small_test) = suite.dataset(Cell(process, "transformer", 16))
    assert torch.equal(train.observations[:len(small)], small.observations)
    assert torch.equal(train.targets[:len(small)], small.targets)
    assert torch.equal(val.observations, small_val.observations)
    assert torch.equal(test.targets, small_test.targets)
    split_intent, split_config, _, (_, _, unsplit) = suite.dataset(Cell(process, "lstm", suite.high, "residual", 0.0))
    _, _, _, (_, _, split) = suite.dataset(Cell(process, "lstm", suite.high, "residual", 0.5))
    assert base_config.seed == split_config.seed
    assert split_intent.target_probs.shape[-1] == 6
    assert (split_intent.target_probs[:, 1::2] == 0).all()
    assert torch.equal(test.observations, unsplit.observations) and torch.equal(test.observations, split.observations)
    assert torch.equal(test.targets * 2, unsplit.targets)
    assert torch.equal(test.targets, split.targets // 2)

    posterior = posterior_for(intent, test)
    head = intent.target_probs
    prediction = (posterior @ head).roll(1, dims=-1)[:, None].log()
    for fractions in ((1.0, 0.0), (0.7, 0.3), (0.125,) * 8):
        assert max(residual_check(posterior, head, fractions, prediction).values()) < TOLERANCE

    overlap = CHANNELS[process][0]
    shifted, _, _, (_, _, overlap_test) = suite.dataset(Cell(process, "lstm", suite.high, "specification", overlap))
    endpoint = channel_check(shifted, overlap_test, overlap=True, informative=False)
    assert endpoint["overlap_specification_error"] < TOLERANCE
    assert endpoint["specification"] > 0.4
    assert overlap != BASE_CHANNEL[process]


def test_first_move_uses_paired_mae_reduction(tmp_path):
    suite = Suite(tmp_path, CONFIG, "smoke", 42)
    costs = {name: 1 for name in (
        "training_run_seconds", "training_run_optimizer_steps", "inference_seconds", "predictor_token_positions",
        "residual_mae", "specification_mae", "epistemic_mae",
    )}
    errors = torch.ones((8, 3), dtype=torch.float64)
    conditions = {
        (16, 1): (errors, costs), (16, 4): (0.7 * errors, costs),
        (32, 1): (0.3 * errors, costs), (32, 4): (0.2 * errors, costs),
    }
    priority, grid, paths = comparison(suite, {("anchored_mess3", "lstm"): conditions})
    assert {row["priority"] for row in priority} == {"increase_training_data"}
    assert priority[0]["data_minus_suffix_reduction"] == pytest.approx(0.4)
    assert len(grid) == 4
    assert len(paths) == 6
    conditions[32, 1] = (0.7 * errors, costs)
    priority, _, _ = comparison(suite, {("anchored_mess3", "lstm"): conditions})
    assert {row["priority"] for row in priority} == {"no_clear_winner"}


def test_zero_sensitivity_span_reports_raw_spans():
    base = {"process": "anchored_mess3", "model": "lstm", "split": "test", "size": 32,
            "control": "base", "residual": 0.6, "specification": 0.2, "member_kl": 0.04}
    rows = [base, {**base, "control": "residual"}, {**base, "control": "residual", "specification": 0.3}]
    matrix = sensitivity(rows)
    result, = (row for row in matrix if row["sweep"] == "residual" and row["measured_component"] == "specification")
    assert result["ratio"] is None
    assert result["isolated"] is None
    assert result["span_nats"] == pytest.approx(0.1)
