from dataclasses import replace
from math import ceil
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from .classification import confusion_matrix, pair_totals
from .config import RunConfig
from .data import (
    Episodes,
    Intent,
    episode_batches,
    generate_batches,
    observation_model,
    random_stream,
    stream_seed,
)
from .models import SequenceClassifier
from .optimization import build_optimizer
from .tracking import log_pair, log_validation_classes, open_writer


def classifier_observations(observations: Tensor, lengths: Tensor, device: torch.device) -> Tensor:
    width = int(lengths.max())
    return observations[:, :width].to(device)


def classifier_logits(
    model: SequenceClassifier, observations: Tensor, lengths: Tensor, anchors: Tensor | None, device: torch.device
) -> Tensor:
    return model(classifier_observations(observations, lengths, device), lengths, anchors)


def _pair_forward(model: SequenceClassifier, batch: Episodes, device: torch.device):
    short = classifier_logits(model, batch.observations, batch.prefix_lengths, batch.anchors, device)
    long = classifier_logits(model, batch.observations, batch.lengths, batch.anchors, device)
    targets = batch.targets.to(device)
    losses = (cross_entropy(short, targets), cross_entropy(long, targets))
    return losses, (short, long), targets


def _predicted_classes(logits: tuple[Tensor, Tensor]) -> Tensor:
    return torch.stack([view.detach().argmax(dim=1) for view in logits])


def _training_batches(intent: Intent, config: RunConfig, episodes: Episodes | None, epoch: int,
                      member_stream: str | None = None):
    batch_size = config.training.batch_size
    stream = f"training-epoch:{epoch}"
    if member_stream is not None:
        stream = f"{stream}:{member_stream}"
    if episodes is None:
        yield from generate_batches(intent, config, config.data.train_size, batch_size, stream)
    else:
        order = torch.randperm(len(episodes), generator=random_stream(config.seed, stream))
        yield from episode_batches(episodes, batch_size, order)


def _train_epoch(model, optimizer, batch_schedule, batches, config: RunConfig, epoch: int, writer) -> float:
    model.train()
    train_loss = torch.zeros((), device=config.device)
    steps = ceil(config.data.train_size / config.training.batch_size)
    if writer is not None:
        totals = torch.zeros((2, 2), device=config.device, dtype=torch.float64)
        window = torch.zeros_like(totals)
        window_count = 0

    for step, batch in enumerate(batches, start=1):
        optimizer.zero_grad(set_to_none=True)
        losses, logits, targets = _pair_forward(model, batch, config.device)
        loss = (losses[0] + losses[1]) / 2
        loss.backward()
        optimizer.step()
        if batch_schedule is not None:
            batch_schedule.step()
        train_loss += loss.detach() * len(batch)
        if writer is not None:
            values = pair_totals(losses, _predicted_classes(logits), targets)
            totals += values
            window += values
            window_count += len(batch)
            if step % config.tensorboard.log_every_n_steps == 0 or step == steps:
                log_pair(writer, "train/batch", window, window_count, (epoch - 1) * steps + step)
                window.zero_()
                window_count = 0

    if writer is not None:
        log_pair(writer, "train/epoch", totals, config.data.train_size, epoch)
    return float(train_loss / config.data.train_size)


@torch.no_grad()
def _validate_epoch(model, validation: Episodes, config: RunConfig, num_classes: int, epoch: int, writer) -> float:
    model.eval()
    validation_loss = torch.zeros((), device=config.device)
    if writer is not None:
        totals = torch.zeros((2, 2), device=config.device, dtype=torch.float64)
        confusions = torch.zeros((2, num_classes, num_classes), device=config.device, dtype=torch.long)

    for batch in episode_batches(validation, config.training.batch_size):
        losses, logits, targets = _pair_forward(model, batch, config.device)
        validation_loss += ((losses[0] + losses[1]) / 2) * len(batch)
        if writer is not None:
            predictions = _predicted_classes(logits)
            totals += pair_totals(losses, predictions, targets)
            for index, view in enumerate(predictions):
                confusions[index] += confusion_matrix(targets, view, num_classes)

    if writer is not None:
        log_pair(writer, "validation/epoch", totals, len(validation), epoch, gains=True)
        log_validation_classes(writer, confusions, epoch)
    return float(validation_loss / len(validation))


def sampled_lookaheads(config: RunConfig, size: int, stream: str) -> Tensor:
    """Draw cutoffs in cohort order, before any epoch-specific shuffle."""
    rng = random_stream(config.seed, f"variable-lookahead:{stream}")
    return torch.randint(config.data.lookahead + 1, (size,), generator=rng)


def _single_view_epoch(model, batches, device, *, optimizer=None, batch_schedule=None) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for batch in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = classifier_logits(model, batch.observations, batch.lengths, batch.anchors, device)
            loss = cross_entropy(logits, batch.targets.to(device))
            if training:
                loss.backward()
                optimizer.step()
                if batch_schedule is not None:
                    batch_schedule.step()
            total_loss += loss.detach() * len(batch)
            count += len(batch)
    return float(total_loss / count)


def model_arguments(intent: Intent, config: RunConfig) -> dict:
    source_model = observation_model(intent)
    return {
        "num_symbols": source_model.num_symbols,
        "feature_shape": source_model.feature_shape,
        "num_targets": intent.target_probs.shape[1],
        "max_length": max(config.data.prefix_lengths) + config.data.lookahead,
        "anchored": config.intent["type"] == "anchored",
    }


def train_members(
    intent: Intent, config: RunConfig, training: Episodes | None, validation: Episodes, *,
    tracking_session: Path | None = None, variable_lookahead: bool = False,
    member_ids: tuple[int, ...] | None = None, member_stream: str | None = None,
    snapshot_epochs: tuple[int, ...] = (),
) -> tuple[list[SequenceClassifier], list[dict]]:
    if variable_lookahead:
        if training is None:
            raise ValueError("variable lookahead requires a fixed training cohort")
        cutoffs = sampled_lookaheads(config, len(validation), "validation")
        validation = replace(validation, lengths=validation.prefix_lengths + cutoffs)
    model_args = model_arguments(intent, config)
    checkpoint_dir = config.output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    members, history = [], []
    settings = config.training
    steps = ceil(config.data.train_size / settings.batch_size)
    for member_id in range(settings.ensemble_size) if member_ids is None else member_ids:
        stream = f"member:{member_id}" if member_stream is None else f"{member_stream}:member:{member_id}"
        shuffle_stream = None if member_stream is None else stream
        seed = stream_seed(config.seed, stream)
        torch.manual_seed(seed)
        model = SequenceClassifier(config.model, **model_args).to(config.device)
        optimizer, schedule = build_optimizer(
            model, optimizer=settings.optimizer, learning_rate=settings.learning_rate,
            weight_decay=settings.weight_decay, scheduler=settings.scheduler, epochs=settings.epochs, steps=steps,
        )
        batch_schedule = schedule if settings.scheduler == "cosine_warmup" else None
        checkpoint = checkpoint_dir / f"member_{member_id}.pt"
        best_loss = float("inf")
        best_epoch = 0
        with open_writer(tracking_session, f"member_{member_id}") as writer:
            if writer is not None:
                writer.add_text("run/member_seed", str(seed), 0)
            for epoch in range(1, settings.epochs + 1):
                started = perf_counter()
                track_cuda = writer is not None and config.device.type == "cuda"
                if track_cuda:
                    torch.cuda.reset_peak_memory_stats(config.device)
                if variable_lookahead:
                    cutoffs = sampled_lookaheads(config, len(training), f"train:{epoch}")
                    views = replace(training, lengths=training.prefix_lengths + cutoffs)
                    batches = _training_batches(intent, config, views, epoch, shuffle_stream)
                    train_nll = _single_view_epoch(model, batches, config.device, optimizer=optimizer,
                                                   batch_schedule=batch_schedule)
                    train_seconds = perf_counter() - started
                    validation_nll = _single_view_epoch(
                        model, episode_batches(validation, settings.batch_size), config.device
                    )
                else:
                    batches = _training_batches(intent, config, training, epoch, shuffle_stream)
                    train_nll = _train_epoch(model, optimizer, batch_schedule, batches, config, epoch, writer)
                    train_seconds = perf_counter() - started
                    validation_nll = _validate_epoch(
                        model, validation, config, model_args["num_targets"], epoch, writer
                    )
                if not torch.isfinite(torch.tensor([train_nll, validation_nll])).all():
                    raise ValueError(f"classifier member {member_id} has non-finite loss at epoch {epoch}")
                if settings.scheduler == "plateau":
                    schedule.step(validation_nll)
                elif settings.scheduler == "cosine":
                    schedule.step()
                history.append({
                    "member": member_id, "seed": seed, "epoch": epoch,
                    "train_nll": train_nll, "validation_nll": validation_nll,
                    "optimizer_steps": epoch * steps, "learning_rate": optimizer.param_groups[0]["lr"],
                })
                if variable_lookahead:
                    history[-1]["train_lookahead_counts"] = torch.bincount(
                        cutoffs, minlength=config.data.lookahead + 1
                    ).tolist()
                improved = validation_nll < best_loss
                if improved or epoch in snapshot_epochs:
                    weights = {name: value.detach().cpu() for name, value in model.state_dict().items()}
                    state = {"model": weights, "epoch": epoch, "validation_nll": validation_nll, "seed": seed}
                if improved:
                    best_loss = validation_nll
                    best_epoch = epoch
                    torch.save(state, checkpoint)
                if epoch in snapshot_epochs:
                    torch.save(state, checkpoint_dir / f"member_{member_id}-epoch_{epoch}.pt")
                if writer is not None:
                    if variable_lookahead:
                        writer.add_scalar("loss/train_nll", train_nll, epoch)
                        writer.add_scalar("loss/validation_nll", validation_nll, epoch)
                    writer.add_scalar("optimizer/learning_rate", optimizer.param_groups[0]["lr"], epoch)
                    writer.add_scalar("performance/epoch_seconds", perf_counter() - started, epoch)
                    episodes_per_second = config.data.train_size / train_seconds
                    writer.add_scalar("performance/train_episodes_per_second", episodes_per_second, epoch)
                    if track_cuda:
                        peak_mib = torch.cuda.max_memory_allocated(config.device) / (1024**2)
                        writer.add_scalar("performance/peak_cuda_memory_mib", peak_mib, epoch)
                        if variable_lookahead:
                            history[-1]["peak_cuda_mib"] = peak_mib
                    writer.flush()
                print(
                    f"Member {member_id} epoch {epoch} train NLL {train_nll:.4f} val NLL {validation_nll:.4f}",
                    flush=True,
                )
                if settings.patience is not None and epoch - best_epoch >= settings.patience:
                    break
            best = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if writer is not None:
                writer.add_scalar("run/best_epoch", best["epoch"], best["epoch"])
        model.load_state_dict(best["model"])
        members.append(model.eval())
    return members, history
