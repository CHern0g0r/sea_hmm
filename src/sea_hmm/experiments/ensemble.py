"""Shared member artifacts and prefix scoring for Experiments 5 and 6."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import torch

from ..selection.oracle import kl
from ..selection.storage import lock, save_tensor
from .config import RunConfig
from .data import Episodes, Intent, episode_batches
from .models import SequenceClassifier
from .sea import _log_mean, _log_predictions, entropy
from .training import model_arguments, train_members


def load_artifact(path: Path, identity: str) -> dict:
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("identity") != identity:
        raise ValueError(f"incompatible artifact {path}")
    return artifact


def publish_artifact(path: Path, identity: str, build: Callable[[], dict], *, wait=False) -> bool:
    """Publish one complete result, or leave a busy task for the current owner."""
    if path.is_file():
        return False
    with lock(path.with_suffix(".lock"), wait=wait) as acquired:
        if not acquired or path.is_file():
            return False
        save_tensor(path, {"identity": identity, **build()})
        return True


@torch.inference_mode()
def prefix_predictions(model, episodes: Episodes, config: RunConfig) -> torch.Tensor:
    return torch.cat([
        _log_predictions([model], batch.observations, batch.prefix_lengths, batch.anchors, config)[:, 0].cpu()
        for batch in episode_batches(episodes, config.evaluation.batch_size)
    ])


def train_member(intent: Intent, config: RunConfig, training: Episodes, validation: Episodes,
                 member: int, stream: str, *, prediction_splits: dict[str, Episodes] | None = None,
                 snapshot_epochs: tuple[int, ...] = ()) -> dict:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".member-{member}-", dir=config.output_dir) as directory:
        temporary_config = replace(config, output_dir=Path(directory))
        (model,), history = train_members(
            intent, temporary_config, training, validation, variable_lookahead=True,
            member_ids=(member,), member_stream=stream, snapshot_epochs=snapshot_epochs,
        )
        checkpoint = torch.load(
            Path(directory) / "checkpoints" / f"member_{member}.pt",
            map_location="cpu", weights_only=True,
        )
        predictions = {
            name: prefix_predictions(model, episodes, config)
            for name, episodes in (prediction_splits or {}).items()
        }
        snapshots = {
            epoch: torch.load(
                Path(directory) / "checkpoints" / f"member_{member}-epoch_{epoch}.pt",
                map_location="cpu", weights_only=True,
            )
            for epoch in snapshot_epochs
        }
    artifact = {"member": member, "checkpoint": checkpoint, "history": history, "predictions": predictions}
    if snapshots:
        artifact["snapshots"] = snapshots
    return artifact


def restore_member(intent: Intent, config: RunConfig, artifact: dict) -> SequenceClassifier:
    model = SequenceClassifier(config.model, **model_arguments(intent, config))
    model.load_state_dict(artifact["checkpoint"]["model"])
    return model.to(config.device).eval()


def prefix_scores(log_predictions: torch.Tensor, truth: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Score normalized log probabilities shaped [prefix, member, target]."""
    log_mean = _log_mean(log_predictions, dim=1)
    expected_entropy = entropy(log_predictions.exp()).mean(dim=1)
    total_entropy = entropy(log_mean.exp())
    scores = {
        "bald": (total_entropy - expected_entropy).clamp_min(0),
        "total_entropy": total_entropy,
        "member_entropy": expected_entropy,
    }
    if truth is not None:
        scores["ensemble_kl"] = kl(truth, log_mean)
        scores["member_kl"] = kl(truth[:, None, :], log_predictions).mean(dim=1)
    return scores
