import csv
import json
import subprocess
import sys
from math import log
from pathlib import Path

import pytest
import torch

from sea_hmm.config import _build_experiment
from sea_hmm.selection.assumption_stress import (
    CROSSING_WIDTH,
    LAMBDAS,
    _binary_config,
    crossings,
    enumerate_joint,
    leakage_scores,
    window_scores,
)

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "cfg"


def _binary_entropy(p):
    if p in (0, 1):
        return 0.0
    return -p * log(p) - (1 - p) * log(1 - p)


def test_binary_leakage_matches_closed_form_and_has_known_crossing():
    intent = _build_experiment(_binary_config(leaky=True), device="cpu", dtype=torch.float64)
    joint = enumerate_joint(intent, 1, 1)
    assert joint.prefixes.tolist() == [[0]]
    torch.testing.assert_close(joint.mass, torch.full((1, 2, 2), 0.25, dtype=torch.float64))
    copy = torch.eye(2, dtype=torch.float64)[None]
    placebo = torch.full((1, 1, 2), 0.5, dtype=torch.float64)

    def excess(mixing):
        scores = leakage_scores(joint.mass, intent.target_probs, copy, mixing)
        assert scores["gain"].item() == pytest.approx(log(2) - _binary_entropy(0.5 + mixing / 2), abs=1e-12)
        expected_spec = log(2) - _binary_entropy(0.5 + 0.4 * (1 - mixing))
        assert scores["specification"].item() == pytest.approx(expected_spec, abs=1e-12)
        assert scores["excess"].item() == pytest.approx(
            (scores["residual_information"] - scores["remaining_specification"]).item(), abs=1e-12,
        )
        control = leakage_scores(joint.mass, intent.target_probs, placebo, mixing)
        torch.testing.assert_close(control["target_probs"], scores["target_probs"], atol=1e-12, rtol=0)
        assert control["gain"].item() == pytest.approx(0, abs=1e-12)
        assert control["excess"].item() <= 1e-12
        return scores["excess"].item()

    values = [excess(mixing) for mixing in LAMBDAS]
    endpoint = leakage_scores(joint.mass, intent.target_probs, copy, 1)
    assert endpoint["gain"].item() == pytest.approx(log(2))
    assert endpoint["remaining_specification"].item() == pytest.approx(0, abs=1e-12)
    root, = crossings(values, excess)
    assert root["direction"] == "upward"
    assert root["lambda_low"] <= 4 / 9 <= root["lambda_high"]
    assert root["lambda_high"] - root["lambda_low"] <= CROSSING_WIDTH


def test_binary_window_uses_marginal_from_original_time_and_ignores_impossible_paths():
    intent = _build_experiment(_binary_config(leaky=False), device="cpu", dtype=torch.float64)
    joint = enumerate_joint(intent, 1, 1)
    torch.testing.assert_close(joint.mass[:, 0], torch.eye(2, dtype=torch.float64) / 2)
    assert (joint.mass[:, 1] == 0).all()
    scores = window_scores(joint, intent.target_probs)
    zero = torch.zeros(2, dtype=torch.float64)
    torch.testing.assert_close(scores["specification"], zero, atol=1e-12, rtol=0)
    torch.testing.assert_close(scores["prefix_aware_gain"], zero, atol=1e-12, rtol=0)
    torch.testing.assert_close(scores["window_divergence"], torch.full_like(zero, -log(0.36) / 2))
    torch.testing.assert_close(scores["forgetting_cost"], torch.full_like(zero, log(2) - _binary_entropy(0.9)))
    unshifted = window_scores(joint.at_horizon(0), intent.target_probs)
    for key in ("window_divergence", "prefix_aware_gain", "forgetting_cost"):
        torch.testing.assert_close(unshifted[key], zero, atol=1e-12, rtol=0)


def test_crossings_reports_both_directions_and_ignores_endpoint_equality():
    def excess(mixing):
        return (mixing - 0.2) * (mixing - 0.495) * (1 - mixing)

    found = crossings([excess(mixing) for mixing in LAMBDAS], excess)
    assert [root["direction"] for root in found] == ["downward", "upward"]
    for root, expected in zip(found, (0.2, 0.495)):
        assert root["lambda_low"] <= expected <= root["lambda_high"]
    assert crossings([0] * len(LAMBDAS), excess) == [{"status": "no_crossing"}]


def test_cli_emits_exact_mess3_results_and_controls(tmp_path):
    output = tmp_path / "experiment"
    subprocess.run([sys.executable, "-m", "sea_hmm.selection.assumption_stress", "--config-root", str(CONFIG_ROOT),
                    "--output", str(output)], check=True)
    manifest = json.loads((output / "config.json").read_text())
    assert manifest["mess3_anchors_zero_based"] == [0, 5]
    with (output / "leakage-crossings.csv").open() as stream:
        roots = list(csv.DictReader(stream))
    assert sum(row["case"] == "mess3" and row["law"] == "future_copy" for row in roots) == 82
    assert all(row["status"] == "no_crossing" for row in roots if row["law"] == "matched_control")
    with (output / "per_prefix" / "window.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(float(row["prefix_aware_excess"]) <= 1e-9 for row in rows)
    assert sum(float(row["prefix_mass"]) for row in rows
               if row["case"] == "mess3_first_anchor" and row["k"] == "2") == pytest.approx(1)
    assert any(float(row["excess"]) > 1e-9 for row in rows if row["case"] == "mess3_first_anchor")
    assert {path.name for path in output.glob("*.svg")} == {
        "leakage-excess.svg", "leakage-mechanism.svg", "leakage-violation-rate.svg", "window-excess.svg",
    }
