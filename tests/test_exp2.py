from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from sea_hmm.config import _read_yaml
from sea_hmm.experiments import exp2
from sea_hmm.experiments.optimization import build_optimizer
from sea_hmm.selection.convergence import BATCH1_BASE_PROCESSES

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "cfg"


def test_production_matrix_and_pilot():
    cases = exp2.load_base_cases(CONFIG_ROOT, names=BATCH1_BASE_PROCESSES)
    cells = exp2.matrix(cases, "production")
    assert len({cell.path for cell in cells}) == len(cells) == 40
    assert sum(cell.members for cell in cells) == 80
    for case in cases:
        for model in exp2.MODELS:
            assert [(cell.train_size, cell.members) for cell in cells if (cell.process, cell.model)
                    == (case.name, model)] == [(100, 3), (1000, 1), (10_000, 1), (100_000, 3)]
    assert {cell.process for cell in exp2.matrix(cases, "pilot")} == {"anchored_gaussian"}


def test_process_worker_skips_complete_cells_and_retries_missing_checkpoints(tmp_path, monkeypatch):
    case = exp2.load_base_cases(CONFIG_ROOT)[0]
    base = _read_yaml(CONFIG_ROOT / "models" / "base" / "lstm.yaml")
    cells = [cell for cell in exp2.matrix([case], "smoke") if cell.model == "lstm"]
    expected = exp2.design_id(case, base, "smoke", 42)

    for cell in cells:
        output = tmp_path / cell.path / "previous"
        (output / "checkpoints").mkdir(parents=True)
        for path in ("resolved.yaml", "per_episode.csv", "training_history.json"):
            (output / path).touch()
        count = cell.members - int(cell == cells[-1])
        for member in range(count):
            (output / "checkpoints" / f"member_{member}.pt").touch()
        exp2.save_json(output / "metrics.json", {"cell": asdict(cell), "profile": "smoke", "design_id": expected})

    ran = []
    monkeypatch.setattr(exp2, "run_cell", lambda case, cell, *args: ran.append(cell))
    exp2.run_process(cells, case, base, "smoke", 42, tmp_path, "retry", "cpu")

    assert ran == [cells[-1]]
    summary = exp2.summarize(cells, {case.name: case}, {"lstm": base}, "smoke", 42, tmp_path)
    assert summary["completed"][0]["cell"] == asdict(cells[0])
    assert summary["missing"] == [asdict(cells[-1])]


def test_fixed_cohorts_suffixes_and_anchors(tmp_path, monkeypatch):
    case = next(case for case in exp2.load_base_cases(CONFIG_ROOT) if case.name == "anchored_cpg")
    intent = case.build()
    captures = []

    def record_predictions(members, observations, lengths, anchors, config):
        captures.append((observations.clone(), lengths.clone(), anchors.clone()))
        return torch.full((len(lengths), len(members), intent.target_probs.shape[1]), 1 / 8).double().log()

    monkeypatch.setattr(exp2, "_log_predictions", record_predictions)
    splits, draws = {}, {}
    for model in exp2.MODELS:
        base = _read_yaml(CONFIG_ROOT / "models" / "base" / f"{model}.yaml")
        for size in (16, 32):
            cell = exp2.Cell(case.name, model, size, 3)
            config, pool = exp2.cell_config(case, cell, base, "smoke", 42, tmp_path, "test", "cpu")
            splits[model, size] = exp2.fixed_splits(intent, config, pool)
            test = splits[model, size][2]
            exp2.evaluate_cell(intent, [None] * cell.members, test, config, pool)
            obs, lengths, anchors = (torch.cat(parts) for parts in zip(*captures[:-1]))
            draws[model, size] = obs
            torch.testing.assert_close(lengths, test.lengths.repeat_interleave(4))
            torch.testing.assert_close(anchors, test.anchors.repeat_interleave(4))
            torch.testing.assert_close(anchors, torch.full_like(anchors, case.prefix_length + 1))
            torch.testing.assert_close(obs[:, :case.prefix_length],
                                       test.observations[:, :case.prefix_length].repeat_interleave(4, dim=0))
            torch.testing.assert_close(captures[-1][1], test.prefix_lengths)
            captures.clear()

    for key, (train, validation, test) in splits.items():
        torch.testing.assert_close(train.tensors(), splits["lstm", 32][0].select(slice(0, len(train))).tensors())
        torch.testing.assert_close(validation.tensors(), splits["lstm", 32][1].tensors())
        torch.testing.assert_close(test.tensors(), splits["lstm", 32][2].tensors())
        torch.testing.assert_close(draws[key], draws["lstm", 32])
    assert not torch.equal(splits["lstm", 32][1].observations, splits["lstm", 32][2].observations)


@pytest.mark.parametrize(("name", "optimizer_type", "scheduler_type"), [
    ("lstm", torch.optim.Adam, torch.optim.lr_scheduler.ReduceLROnPlateau),
    ("transformer", torch.optim.AdamW, torch.optim.lr_scheduler.SequentialLR),
])
def test_base_training_settings(tmp_path, name, optimizer_type, scheduler_type):
    case = exp2.load_base_cases(CONFIG_ROOT)[0]
    base = _read_yaml(CONFIG_ROOT / "models" / "base" / f"{name}.yaml")
    config, _ = exp2.cell_config(case, exp2.Cell(case.name, name, 16, 3), base, "smoke", 42, tmp_path, "test", "cpu")
    settings = config.training
    optimizer, schedule = build_optimizer(
        torch.nn.Linear(2, 2), optimizer=settings.optimizer, scheduler=settings.scheduler,
        learning_rate=settings.learning_rate, weight_decay=settings.weight_decay, epochs=10, steps=10,
    )
    assert isinstance(optimizer, optimizer_type)
    assert isinstance(schedule, scheduler_type)
    assert optimizer.defaults["lr"] == base["learning_rate"]
    assert optimizer.defaults["weight_decay"] == base["weight_decay"]
    initial_lr = optimizer.param_groups[0]["lr"]
    for _ in range(5):
        optimizer.step()
        if name == "lstm":
            schedule.step(1.0)
        else:
            schedule.step()
    assert optimizer.param_groups[0]["lr"] != initial_lr


def test_signed_gain_and_ensemble_marginalization():
    prefix = torch.tensor([[[0.99, 0.01], [0.5, 0.5]]], dtype=torch.float64)
    extensions = torch.tensor([[[[0.9, 0.1], [0.1, 0.9]], [[0.1, 0.9], [0.9, 0.1]]]], dtype=torch.float64)
    scores = exp2.estimate(prefix.log(), extensions.log(), prefix[:, 0], torch.tensor([0.1], dtype=torch.float64))
    assert scores["direct_gain"].item() < 0
    assert scores["self_consistent_gain"].item() > 0
    assert scores["prefix_excess_risk"].item() == pytest.approx(0)
    assert scores["ensemble_l1"].item() == pytest.approx(scores["self_consistent_gain"].item())
    assert scores["ensemble_l2"].item() == pytest.approx(0)
    assert scores["ensemble_gap"].item() > 0
    assert scores["epistemic_disagreement"].item() == pytest.approx(0)
    metrics = exp2.score_summary(scores)
    assert metrics["direct_negative_rate"] == 1
    assert metrics["direct_violation_rate"] == 0
    assert metrics["self_consistent_violation_rate"] == 1
    assert metrics["self_consistent_mean_overshoot_given_violation"] == pytest.approx(scores["ensemble_l1"].item() - 0.1)
