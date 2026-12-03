import csv
from pathlib import Path

import pytest
import torch

from sea_hmm.selection import predictor_sweep as sweep
from sea_hmm.selection.predictors import get_cohort
from sea_hmm.selection.storage import read


CONFIG = Path(__file__).resolve().parents[1] / "cfg" / "selection.yaml"


def test_production_plan_and_promotion(tmp_path, monkeypatch):
    planned = sweep.plan(CONFIG, "production")
    cells = planned["datasets"]
    search = planned["search"]
    assert len({row["cell_id"] for row in cells}) == 25
    assert {row["k"] for row in cells} == {2, 4, 8, 16, 32}
    assert {row["candidate"] for row in cells if not row["prior_oracle_failures"]} == {"a-cpg"}
    assert len({task["id"] for task in search}) == 1200
    assert planned["repeat_budget"] == 450

    monkeypatch.setattr(sweep, "_read_plan", lambda root, phase: search)
    monkeypatch.setattr(sweep, "_suite", lambda root: planned)
    monkeypatch.setattr(sweep, "_phase_results",
                        lambda root, tasks: [{"task": task, "metrics": {"kl": task["rank"]}} for task in tasks])
    assert sweep._promote(tmp_path) == {"state": "ready", "tasks": 450, "unresolved": {}}
    repeats = read(tmp_path / "repeat-plan.json")
    assert len({task["id"] for task in [*search, *repeats]}) == 1650
    assert {task["rank"] for task in repeats} == {0, 1, 2}
    first_cell = cells[0]["cell_id"]
    by_arch = {
        arch: {task["seed"] for task in repeats
               if task["dataset"]["cell_id"] == first_cell and task["architecture"] == arch}
        for arch in sweep.ARCHITECTURES
    }
    assert len(by_arch["lstm"]) == 3 and by_arch["lstm"] == by_arch["transformer"]
    assert by_arch["lstm"].isdisjoint(task["seed"] for task in search)


def test_common_trajectories_keep_future_anchor(tmp_path):
    planned = sweep.plan(CONFIG, "smoke")
    data = [ds for ds in planned["datasets"] if ds["candidate"] == "a-gaussian"]
    short, full = [get_cohort(tmp_path, ds, planned["profile"], "train", 12) for ds in data]
    assert len(list((tmp_path / "cohorts").glob("*.pt"))) == 1
    assert short.observations.shape == (12, 130)
    assert full.observations.shape == (12, 160)
    torch.testing.assert_close(short.observations, full.observations[:, :130])
    torch.testing.assert_close(short.targets, full.targets)
    torch.testing.assert_close(short.anchors, full.anchors)
    torch.testing.assert_close(short.latent_ids, full.hidden_states[torch.arange(12), full.anchors])
    assert (short.anchors >= short.lengths).all()
    validation = get_cohort(tmp_path, data[0], planned["profile"], "validation", 12)
    assert not torch.equal(short.observations, validation.observations)


def stage(root, role):
    return sweep.run_stage(root, CONFIG, "smoke", role.split("-")[0], role, torch.device("cpu"))


def test_reduced_predictor_chain(tmp_path):
    for role in ("prepare", "search-1", "promote", "repeat-1", "benchmark", "report"):
        state = stage(tmp_path, role)
    assert state["state"] in {"complete", "unresolved"}
    report = read(tmp_path / "report.json")
    assert len(report["cells"]) == 10
    assert not report["unfinished"]
    assert report["trial_counts"]["search"]["complete"] == 20
    assert report["trial_counts"]["repeat"]["complete"] == 20
    assert all(len(cell["finalists"]) == 2 for cell in report["cells"])
    assert all(model["latency_ms"] > 0 for cell in report["cells"] for model in cell["finalists"].values())
    assert (tmp_path / "report.md").is_file()
    with (tmp_path / "finalists.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 20


def test_final_report_after_worker_failure(tmp_path, monkeypatch):
    stage(tmp_path, "prepare")

    def fail(*args, **kwargs):
        raise RuntimeError("worker failed")

    with monkeypatch.context() as patch:
        patch.setattr(sweep, "work", fail)
        patch.setenv("SLURM_JOB_ID", "123")
        with pytest.raises(RuntimeError, match="worker failed"):
            stage(tmp_path, "search-1")
    for role in ("promote", "repeat-1", "benchmark", "report"):
        state = stage(tmp_path, role)
    report = read(tmp_path / "report.json")
    assert state["state"] == "incomplete"
    assert len(report["unfinished"]) == 20
    assert report["stage_errors"][0]["job"] == "123"
    assert all(cell["status"] == "finalist unavailable" for cell in report["cells"])


def test_worker_requeue_is_bounded(tmp_path, monkeypatch):
    stage(tmp_path, "prepare")
    monkeypatch.setenv("SLURM_JOB_ID", "321")
    monkeypatch.setattr(sweep, "work", lambda *args, **kwargs: {"at_deadline": True})
    assert stage(tmp_path, "search-1")["state"] == "requeue"
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    assert stage(tmp_path, "search-1")["state"] == "requeue"
    monkeypatch.setenv("SLURM_RESTART_COUNT", "2")
    assert stage(tmp_path, "search-1")["state"] == "returned"
