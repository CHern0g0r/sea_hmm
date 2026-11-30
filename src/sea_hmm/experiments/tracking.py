from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import torch
from torch import Tensor

from .classification import class_metrics, confusion_matrix, multiclass_brier, top_label_calibration
from .config import RunConfig

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter


VIEWS = ("prefix", "full")


def new_session(config: RunConfig) -> Path | None:
    if not config.tensorboard.enabled:
        return None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return config.output_dir / "tensorboard" / f"{timestamp}-{uuid4().hex[:8]}"


def open_writer(session: Path | None, name: str):
    if session is None:
        return nullcontext()
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir=str(session / name))


def log_pair(
    writer: "SummaryWriter", tag: str, totals: Tensor, episodes: int, step: int, *, gains: bool = False
) -> None:
    nll, accuracy = (totals / episodes).tolist()
    for view, loss, acc in zip(VIEWS, nll, accuracy):
        writer.add_scalar(f"{tag}/{view}/nll", loss, step)
        writer.add_scalar(f"{tag}/{view}/accuracy", acc, step)
    writer.add_scalar(f"{tag}/combined/nll", sum(nll) / 2, step)
    writer.add_scalar(f"{tag}/combined/accuracy", sum(accuracy) / 2, step)
    if gains:
        writer.add_scalar(f"{tag}/clarification/accuracy_gain", accuracy[1] - accuracy[0], step)
        writer.add_scalar(f"{tag}/clarification/nll_gain", nll[0] - nll[1], step)


def log_validation_classes(writer: "SummaryWriter", confusions: Tensor, epoch: int) -> None:
    for view, confusion in zip(VIEWS, confusions.cpu()):
        scores = class_metrics(confusion)
        writer.add_scalar(f"validation/epoch/{view}/balanced_accuracy", scores.balanced_accuracy, epoch)
        writer.add_scalar(f"validation/epoch/{view}/macro_f1", scores.macro_f1, epoch)


def _table(header: list[str], rows) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def _log_test_view(writer: "SummaryWriter", view: str, log_probs: Tensor, targets: Tensor) -> None:
    tag = f"test/{view}"
    probabilities = log_probs.exp()
    num_classes = probabilities.shape[1]
    confusion = confusion_matrix(targets, probabilities.argmax(dim=1), num_classes)
    scores = class_metrics(confusion)
    calibration = top_label_calibration(probabilities, targets)
    writer.add_scalar(f"{tag}/balanced_accuracy", scores.balanced_accuracy, 0)
    writer.add_scalar(f"{tag}/macro_f1", scores.macro_f1, 0)
    writer.add_scalar(f"{tag}/brier", multiclass_brier(probabilities, targets), 0)
    writer.add_scalar(f"{tag}/ece", calibration.ece, 0)
    writer.add_text(f"{tag}/confusion_matrix", _table(
        ["True / predicted", *map(str, range(num_classes))],
        [[label, *row] for label, row in enumerate(confusion.tolist())],
    ), 0)
    calibration_rows = []
    last_bin = len(calibration.counts) - 1
    for index, (count, conf, acc) in enumerate(zip(
        calibration.counts.tolist(), calibration.confidence.tolist(), calibration.accuracy.tolist()
    )):
        right = "]" if index == last_bin else ")"
        interval = f"[{index / (last_bin + 1):.1f}, {(index + 1) / (last_bin + 1):.1f}{right}"
        calibration_rows.append([interval, count, f"{conf:.3f}" if count else "—", f"{acc:.3f}" if count else "—"])
    writer.add_text(f"{tag}/calibration", _table(
        ["Confidence bin", "Support", "Mean confidence", "Accuracy"], calibration_rows
    ), 0)

    for label, support in enumerate(scores.support.tolist()):
        class_tag = f"{tag}/class_{label}"
        writer.add_scalar(f"{class_tag}/support", support, 0)
        writer.add_scalar(f"{class_tag}/precision", scores.precision[label], 0)
        writer.add_scalar(f"{class_tag}/recall", scores.recall[label], 0)
        writer.add_scalar(f"{class_tag}/f1", scores.f1[label], 0)
        if 0 < support < len(targets):
            writer.add_pr_curve(f"{class_tag}/precision_recall", targets == label, probabilities[:, label], 0)


def log_summary(
    writer: "SummaryWriter",
    config: RunConfig,
    metrics: dict,
    prediction_batches: list[tuple[Tensor, Tensor, Tensor]],
) -> None:
    prefix, full, targets = (torch.cat(batch) for batch in zip(*prediction_batches))
    classifier = metrics["classifier"]
    for view, log_probs in zip(VIEWS, (prefix, full)):
        for measure in ("nll", "accuracy"):
            writer.add_scalar(f"test/{view}/{measure}", classifier[f"{view}_{measure}"], 0)
        _log_test_view(writer, view, log_probs, targets)
    writer.add_scalar("test/clarification/nll_gain", classifier["prefix_nll"] - classifier["full_nll"], 0)
    writer.add_scalar(
        "test/clarification/accuracy_gain", classifier["full_accuracy"] - classifier["prefix_accuracy"], 0
    )
    for mode in config.evaluation.modes:
        for term, value in metrics[mode].items():
            writer.add_scalar(f"sea/{mode}/{term}", value, 0)
    writer.add_scalar("run/lookahead", config.data.lookahead, 0)
    writer.add_scalar("run/continuation_count", metrics["continuations"]["count"], 0)
    writer.add_text("run/continuation_method", metrics["continuations"]["method"], 0)
    writer.add_text("run/settings", _table(["Setting", "Value"], [
        ["Model", f"{config.model.type}, {config.model.layers} layers, width {config.model.width}"],
        ["Intent", config.intent["type"]],
        ["Data mode", config.data.mode],
        ["Prefix lengths", ", ".join(map(str, config.data.prefix_lengths))],
        ["Lookahead", config.data.lookahead],
        ["Seed", config.seed],
        ["Ensemble size", config.training.ensemble_size],
        ["Held-out episodes", metrics["episodes"]],
    ]), 0)
