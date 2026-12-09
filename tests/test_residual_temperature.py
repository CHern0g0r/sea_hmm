import csv
import json
from math import inf, log
from pathlib import Path

import pytest
import torch

from sea_hmm.experiments.sea import entropy
from sea_hmm.selection.convergence import ConditionalPosterior
from sea_hmm.selection.residual_temperature import TEMPERATURES, run, score_head, temperature_head

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "cfg"


def test_temperature_endpoints_and_entropy_order():
    native = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]], dtype=torch.float64)
    grid = torch.stack([temperature_head(native, tau) for tau in TEMPERATURES])
    torch.testing.assert_close(grid[0], torch.eye(3, dtype=native.dtype))
    torch.testing.assert_close(grid[TEMPERATURES.index(1)], native, rtol=0, atol=0)
    torch.testing.assert_close(grid[-1], torch.full_like(native, 1 / 3))
    assert (entropy(grid).diff(dim=0) > 0).all()

    masked = torch.tensor([[0.5, 0.5, 0]], dtype=torch.float64)
    for tau in (0, 0.5, inf):
        torch.testing.assert_close(temperature_head(masked, tau), masked)


def test_exact_revelation_changes_specification_without_changing_residual():
    prefix_probs = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    posterior = ConditionalPosterior(
        intent=torch.eye(2, dtype=torch.float64)[None], endpoint_joint=None, weights=prefix_probs,
    )
    base = torch.tensor([[0.85, 0.15], [0.15, 0.85]], dtype=torch.float64)
    for tau in TEMPERATURES:
        head = temperature_head(base, tau)
        scores = score_head(posterior, head, prefix_probs)
        residual = entropy(head)[0].item()
        assert scores["residual"].item() == pytest.approx(residual)
        assert scores["gain"].item() == pytest.approx(log(2) - residual)
        assert scores["gain_kl"].item() == pytest.approx(scores["gain"].item())
        assert scores["residual_change"].item() == pytest.approx(0, abs=1e-12)


def test_small_sweep_uses_configured_horizons_and_reports_uniform_control(tmp_path):
    output = tmp_path / "sweep"
    run(CONFIG_ROOT, output, prefixes=3, draws=8)
    with (output / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {
        "anchored_cpg": 8, "anchored_gaussian": 16, "anchored_mess3": 32,
        "static_gaussian_dynamics_only": 32, "static_gaussian_mean_separated": 32,
    }
    assert {(row["case"], int(row["k"])) for row in rows} == set(expected.items())
    assert len(rows) == len(expected) * len(TEMPERATURES)
    for row in rows:
        assert abs(float(row["residual_change"])) < 1e-12
        if float(row["temperature"]) == 0:
            assert float(row["residual"]) == 0
        if float(row["temperature"]) == inf:
            assert float(row["gain_kl"]) == pytest.approx(0, abs=1e-12)
            assert float(row["specification"]) == pytest.approx(0, abs=1e-12)
            assert row["fraction_recovered"] == ""
    for path in (output / "per_prefix").glob("*.csv"):
        with path.open() as stream:
            prefixes = {(row["prefix_id"], row["temperature"]) for row in csv.DictReader(stream)}
        assert len(prefixes) == 3 * len(TEMPERATURES)
    assert len(list((output / "per_prefix").glob("*.csv"))) == len(expected)
    assert "inf" in json.loads((output / "config.json").read_text())["temperatures"]
    assert (output / "recovery-vs-residual.svg").stat().st_size > 0
