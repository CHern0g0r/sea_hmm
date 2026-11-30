from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import one_hot


def confusion_matrix(targets: Tensor, predictions: Tensor, num_classes: int) -> Tensor:
    """Count examples with true classes in rows and predicted classes in columns."""
    indices = targets * num_classes + predictions
    return torch.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)


@dataclass(frozen=True)
class ClassMetrics:
    support: Tensor
    precision: Tensor
    recall: Tensor
    f1: Tensor

    @property
    def balanced_accuracy(self) -> Tensor:
        return self.recall[self.support > 0].mean()

    @property
    def macro_f1(self) -> Tensor:
        return self.f1[self.support > 0].mean()


def class_metrics(confusion: Tensor) -> ClassMetrics:
    support = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)
    correct = confusion.diagonal().double()
    return ClassMetrics(
        support=support,
        precision=correct / predicted.clamp_min(1),
        recall=correct / support.clamp_min(1),
        f1=2 * correct / (support + predicted).clamp_min(1),
    )


@dataclass(frozen=True)
class Calibration:
    counts: Tensor
    confidence: Tensor
    accuracy: Tensor
    ece: Tensor


def top_label_calibration(probabilities: Tensor, targets: Tensor, num_bins: int = 10) -> Calibration:
    confidence, predicted = probabilities.max(dim=1)
    indices = (confidence * num_bins).long().clamp_max(num_bins - 1)
    counts = torch.bincount(indices, minlength=num_bins)
    confidence_sum = torch.bincount(indices, weights=confidence, minlength=num_bins)
    correct_sum = torch.bincount(indices, weights=(predicted == targets).double(), minlength=num_bins)
    return Calibration(
        counts=counts,
        confidence=confidence_sum / counts.clamp_min(1),
        accuracy=correct_sum / counts.clamp_min(1),
        ece=(confidence_sum - correct_sum).abs().sum() / len(targets),
    )


def multiclass_brier(probabilities: Tensor, targets: Tensor) -> Tensor:
    return (probabilities - one_hot(targets, probabilities.shape[1])).square().sum(dim=1).mean()


def pair_totals(losses: tuple[Tensor, Tensor], predictions: Tensor, targets: Tensor) -> Tensor:
    """Get episode sums for NLL and correct counts in prefix and full view order."""
    nll = torch.stack(losses).detach().double() * len(targets)
    correct = (predictions == targets).sum(dim=1)
    return torch.stack((nll, correct))
