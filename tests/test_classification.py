import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from sea_hmm.experiments.classification import (
    class_metrics,
    confusion_matrix,
    multiclass_brier,
    pair_totals,
    top_label_calibration,
)
from sea_hmm.experiments.tracking import log_pair, open_writer


def test_class_scores_account_for_missing_labels():
    targets = torch.tensor([0, 0, 1, 1, 1])
    predictions = torch.tensor([0, 1, 1, 2, 1])
    confusion = confusion_matrix(targets, predictions, num_classes=3)
    assert confusion.tolist() == [[1, 1, 0], [0, 2, 1], [0, 0, 0]]
    scores = class_metrics(confusion)
    assert scores.support.tolist() == [2, 3, 0]
    assert scores.precision.tolist() == pytest.approx([1, 2 / 3, 0])
    assert scores.recall.tolist() == pytest.approx([1 / 2, 2 / 3, 0])
    assert scores.f1.tolist() == pytest.approx([2 / 3, 2 / 3, 0])
    assert scores.balanced_accuracy.item() == pytest.approx(7 / 12)
    assert scores.macro_f1.item() == pytest.approx(2 / 3)


def test_calibration_and_brier_with_empty_bins_and_full_confidence():
    probabilities = torch.tensor([[1.0, 0.0], [0.65, 0.35], [0.65, 0.35], [0.2, 0.8]])
    targets = torch.tensor([0, 0, 1, 0])
    calibration = top_label_calibration(probabilities, targets)
    assert calibration.counts.tolist() == [0, 0, 0, 0, 0, 0, 2, 0, 1, 1]
    assert calibration.confidence[6].item() == pytest.approx(0.65)
    assert calibration.accuracy[6].item() == 0.5
    assert calibration.accuracy[9].item() == 1
    assert calibration.ece.item() == pytest.approx(0.275)
    assert multiclass_brier(probabilities, targets).item() == pytest.approx(0.5925)
    assert multiclass_brier(torch.tensor([[0.1, 0.2, 0.7]]), torch.tensor([1])).item() == pytest.approx(1.14)


def test_batch_metrics_weight_examples_and_close_on_error(tmp_path):
    many = pair_totals(
        (torch.tensor(2.0), torch.tensor(4.0)), torch.tensor([[0, 1, 0], [0, 1, 1]]), torch.tensor([0, 1, 1])
    )
    one = pair_totals(
        (torch.tensor(8.0), torch.tensor(0.0)), torch.tensor([[0], [1]]), torch.tensor([1])
    )
    with pytest.raises(RuntimeError, match="stop training"):
        with open_writer(tmp_path, "member_0") as writer:
            log_pair(writer, "train/batch", many + one, 4, 2)
            raise RuntimeError("stop training")
    events = EventAccumulator(str(tmp_path / "member_0")).Reload()
    assert events.Scalars("train/batch/prefix/nll")[0].value == 3.5
    assert events.Scalars("train/batch/full/nll")[0].value == 3.0
    assert events.Scalars("train/batch/prefix/accuracy")[0].value == 0.5
    assert events.Scalars("train/batch/full/accuracy")[0].value == 1.0
    assert events.Scalars("train/batch/combined/accuracy")[0].value == 0.75
