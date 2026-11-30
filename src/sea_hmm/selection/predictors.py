from dataclasses import asdict, replace
from itertools import product
from math import ceil, isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy

from ..config import _build_experiment
from ..experiments.config import ModelConfig
from ..experiments.data import Episodes, episode_batches, observation_model, random_stream, stream_seed
from ..experiments.models import SequenceClassifier
from ..experiments.sea import entropy
from .oracle import combined, continuation_oracle, kl, posterior, predict
from .storage import digest, lock, save_tensor


ARCHITECTURES = ("transformer", "lstm")


class TrialDiverged(ValueError):
    pass


def search_configs(architecture, anchored, profile, dataset):
    common = product([32, 64, 128, 256], [0.0, 0.1], [0.0, 0.0001, 0.01])
    options = []
    for width, dropout, weight_decay in common:
        if architecture == "transformer":
            variants = product([2, 4, 6], ["learned", "sinusoidal", "rope"], [False, True],
                               ["adamw", "adam"], [0.0001, 0.0003, 0.001, 0.003], ["cosine_warmup", "constant"])
        else:
            variants = product([1, 2, 4], ["learned"], [False, True] if anchored else [False],
                               ["adamw", "adam", "rmsprop"], [0.0003, 0.001, 0.003], ["plateau", "cosine"])
        for layers, position, variant, optimizer, rate, scheduler in variants:
            model = ModelConfig(
                architecture, width, layers, dropout, heads=min(8, width // 16), feedforward=4 * width,
                position=position, causal=variant if architecture == "transformer" else False,
                bidirectional=variant if architecture == "lstm" else False, normalize_continuous=True,
            )
            options.append({"model": asdict(model), "optimizer": optimizer, "learning_rate": rate,
                            "weight_decay": weight_decay, "scheduler": scheduler})
    order = torch.randperm(len(options), generator=random_stream(profile["seed"], f"{dataset}:{architecture}"))
    if profile["trials"] == 1:
        chosen = options[int(order[0])].copy()
        chosen["model"] = {**chosen["model"], "width": 32, "layers": 1, "heads": 2, "feedforward": 64}
        return [chosen]
    return [options[i] for i in order[:profile["trials"]].tolist()]


def build_model(intent, spec, dataset, device):
    source = observation_model(intent)
    return SequenceClassifier(
        ModelConfig(**spec["model"]), num_symbols=source.num_symbols, feature_shape=source.feature_shape,
        num_targets=intent.target_probs.shape[1], max_length=dataset["t"] + dataset["k"],
        anchored=dataset["group"].startswith("anchored"),
    ).to(device)


def _cohort_path(root, dataset, profile, stream):
    return root / "cohorts" / f"{digest([dataset, profile['seed'], stream])}.pt"


def get_cohort(root, dataset, profile, stream, size):
    """Generate each dataset stream on CPU once and mmap it across workers."""
    if "cohort_horizon" in dataset:
        base = {key: dataset[key] for key in ("candidate", "group", "t", "displacement", "intent")}
        base.update(k=dataset["cohort_horizon"], dataset_id=dataset["candidate"])
        cohort = get_cohort(root, base, profile, stream, size)
        width = dataset["t"] + dataset["k"]
        return replace(cohort, observations=cohort.observations[:, :width],
                       hidden_states=cohort.hidden_states[:, :width], lengths=cohort.prefix_lengths + dataset["k"])
    path = _cohort_path(root, dataset, profile, stream)
    if not path.exists():
        with lock(path.with_suffix(".lock")):
            if not path.exists():
                intent = _build_experiment(dataset["intent"], device="cpu", dtype=torch.float64)
                identity = dataset.get("dataset_id", dataset["group"])
                rng = random_stream(profile["seed"], f"{identity}:data:{stream}")
                t, k = dataset["t"], dataset["k"]
                batches = []
                for start in range(0, size, 256):
                    sample = intent.sample([t] * min(256, size - start), k, generator=rng)
                    batches.append(Episodes.from_sample(sample, t + k).tensors())
                data = {key: None if values is None else torch.cat([batch[key] for batch in batches])
                        for key, values in batches[0].items()}
                save_tensor(path, data)
    cohort = Episodes(**torch.load(path, weights_only=True, mmap=True))
    if len(cohort) != size:
        raise ValueError(f"unexpected cohort size at {path}")
    return cohort


@torch.inference_mode()
def get_reference(root, dataset, profile, stream, cohort, intent, device, *, gains):
    path = _cohort_path(root, dataset, profile, stream + (":gains" if gains else ":posterior"))
    if not path.exists():
        with lock(path.with_suffix(".lock")):
            if not path.exists():
                t, k = dataset["t"], dataset["k"]
                symbols = observation_model(intent).num_symbols
                enumeration = None
                if gains and symbols is not None and symbols ** k <= 256:
                    enumeration = torch.tensor(list(product(range(symbols), repeat=k)), device=device)
                identity = dataset.get("cell_id", dataset["group"])
                rng = random_stream(profile["seed"], f"{identity}:{stream}:oracle-rollouts", device)
                values = {key: [] for key in ("short", "full", "specification", "gain")}
                for batch in episode_batches(cohort, 16 if gains else 256):
                    full = batch.observations.to(device)
                    short = full[:, :t]
                    anchors = None if batch.anchors is None else batch.anchors.to(device)
                    z = posterior(intent, short, anchors)
                    short_probs = z @ intent.target_probs
                    short_entropy = entropy(short_probs)
                    values["short"].append(short_probs.cpu())
                    values["full"].append(predict(intent, full, anchors).cpu())
                    values["specification"].append((short_entropy - z @ entropy(intent.target_probs)).cpu())
                    if gains:
                        suffix = (enumeration.expand(len(batch), -1, -1) if enumeration is not None else
                                  intent.sample_continuations(short, k, num_samples=profile["draws"], generator=rng))
                        gain, = continuation_oracle(intent, short, suffix, anchors, short_probs,
                                                    exact=enumeration is not None)
                        values["gain"].append(gain.cpu())
                save_tensor(path, {key: torch.cat(series) for key, series in values.items() if series})
    return torch.load(path, weights_only=True, mmap=True)


def _logits(model, observations, anchors, lengths=None):
    if lengths is None:
        lengths = torch.full((len(observations),), observations.shape[1], dtype=torch.long)
    return model(observations, lengths, anchors)


def _ranks(values):
    _, inverse, counts = values.unique(sorted=True, return_inverse=True, return_counts=True)
    return (counts.cumsum(0) - (counts - 1) / 2)[inverse].double()


def spearman(x, y):
    a, b = _ranks(x), _ranks(y)
    a, b = a - a.mean(), b - b.mean()
    denominator = a.norm() * b.norm()
    return None if denominator == 0 else float((a @ b) / denominator)


@torch.inference_mode()
def evaluate(model, intent, cohort, reference, dataset, profile, stream, device, *, rollouts):
    model.eval()
    t, k = dataset["t"], dataset["k"]
    identity = dataset.get("cell_id", dataset["group"])
    rng = random_stream(profile["seed"], f"{identity}:{stream}:learned-rollouts", device)
    values = {"prefix_kl": [], "clarified_kl": [], "learned_gain": []}
    start = 0
    for batch in episode_batches(cohort, 16 if rollouts else profile["batch_size"]):
        end = start + len(batch)
        observations = batch.observations.to(device)
        anchors = None if batch.anchors is None else batch.anchors.to(device)
        prefix = observations[:, :t].contiguous()
        for key, logit, truth in (
            ("prefix_kl", _logits(model, prefix, anchors), reference["short"][start:end]),
            ("clarified_kl", _logits(model, observations, anchors), reference["full"][start:end]),
        ):
            values[key].append(kl(truth.to(device), logit.double().log_softmax(-1)).cpu())
        if rollouts:
            suffix = intent.sample_continuations(prefix, k, num_samples=profile["rollout_draws"], generator=rng)
            if not model.transformer and not model.anchored:
                logits = model.cached_rollouts(prefix, suffix)
            else:
                flat = combined(prefix, suffix).flatten(0, 1)
                markers = None if anchors is None else anchors.repeat_interleave(suffix.shape[1])
                logits = torch.cat([_logits(model, chunk, None if markers is None else markers[idx:idx + len(chunk)])
                                    for idx, chunk in _chunks(flat, profile["batch_size"])])
                logits = logits.reshape(len(batch), suffix.shape[1], -1)
            probs = logits.double().softmax(-1)
            values["learned_gain"].append((entropy(probs.mean(1)) - entropy(probs).mean(1)).clamp_min(0).cpu())
        start = end
    episodes = {key: torch.cat(value) for key, value in values.items() if value}
    episodes["kl"] = (episodes["prefix_kl"] + episodes["clarified_kl"]) / 2
    metrics = {key: float(episodes[key].mean()) for key in ("prefix_kl", "clarified_kl", "kl")}
    if rollouts:
        episodes["specification"] = reference["specification"]
        episodes["oracle_gain"] = reference["gain"]
        episodes["violation"] = (episodes["learned_gain"] > episodes["specification"] + 0.01).double()
        metrics.update(
            mae=float((episodes["learned_gain"] - episodes["oracle_gain"]).abs().mean()),
            violation=float(episodes["violation"].mean()),
            spearman=spearman(episodes["learned_gain"], episodes["specification"]),
        )
        if "cell_id" in dataset:
            metrics["mean_specification"] = float(episodes["specification"].mean())
    return metrics, episodes


def _chunks(tensor, size):
    for start in range(0, len(tensor), size):
        yield start, tensor[start:start + size]


def _optimizer(model, spec, epochs, steps):
    classes = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop}
    optimizer = classes[spec["optimizer"]](model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    mode = spec["scheduler"]
    if mode == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
    elif mode == "cosine_warmup":
        total = epochs * steps
        warmup = max(1, ceil(0.05 * total))
        warming = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / warmup, total_iters=warmup)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total - warmup))
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warming, decay], milestones=[warmup])
    elif mode == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = None
    return optimizer, scheduler


def train_trial(path, task, profile, device, training, validation, reference, intent, should_stop):
    dataset = task["dataset"]
    spec, seed = task["config"], task["seed"]
    size, batch_size = task["train_size"], profile["batch_size"]
    training = training.select(slice(0, size))
    torch.manual_seed(seed)
    model = build_model(intent, spec, dataset, device)
    optimizer, scheduler = _optimizer(model, spec, profile["epochs"], ceil(size / batch_size))
    checkpoint = path / "resume.pt"
    best_path = path / "best.pt"
    best, best_epoch, history, first_epoch = float("inf"), 0, [], 1
    task_hash = digest(task)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["task_hash"] != task_hash:
            raise ValueError(f"incompatible checkpoint at {checkpoint}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        best, best_epoch, history = saved["best"], saved["best_epoch"], saved["history"]
        first_epoch = saved["epoch"] + 1
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t, k = dataset["t"], dataset["k"]
    for epoch in range(first_epoch, profile["epochs"] + 1):
        if epoch > best_epoch + profile["patience"]:
            break
        if should_stop():
            return None
        started = perf_counter()
        model.train()
        rng = random_stream(seed, f"train:{epoch}")
        order = torch.randperm(size, generator=rng)
        for batch in episode_batches(training, batch_size, order):
            cutoffs = torch.randint(min(8, t), t + k + 1, (len(batch),), generator=rng)
            x = batch.observations[:, :int(cutoffs.max())].to(device)
            logits = _logits(model, x, batch.anchors, cutoffs)
            loss = cross_entropy(logits, batch.targets.to(device))
            if not torch.isfinite(loss):
                raise TrialDiverged(f"non-finite training loss in {task['id']} at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if spec["scheduler"] == "cosine_warmup":
                scheduler.step()
        val, _ = evaluate(model, intent, validation, reference, dataset, profile, task["validation_stream"],
                          device, rollouts=False)
        if not isfinite(val["kl"]):
            raise TrialDiverged(f"non-finite validation KL in {task['id']} at epoch {epoch}")
        if spec["scheduler"] == "plateau":
            scheduler.step(val["kl"])
        elif spec["scheduler"] == "cosine":
            scheduler.step()
        history.append({"epoch": epoch, **val, "seconds": perf_counter() - started})
        previous_best = best_epoch
        if val["kl"] < best:
            best, best_epoch = val["kl"], epoch
            save_tensor(path / f"best-{epoch}.pt",
                        {"model": model.state_dict(), "epoch": epoch, "task_hash": task_hash})
        save_tensor(checkpoint, {
            "task_hash": task_hash, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(), "epoch": epoch, "history": history,
            "best": best, "best_epoch": best_epoch, "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })
        if previous_best and previous_best != best_epoch:
            (path / f"best-{previous_best}.pt").unlink(missing_ok=True)
    if should_stop():
        return None
    best_state = torch.load(path / f"best-{best_epoch}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best_state["model"])
    save_tensor(best_path, best_state)
    metrics, episodes = evaluate(model, intent, validation, reference, dataset, profile, task["validation_stream"],
                                 device, rollouts=True)
    metrics.update(parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), best_epoch=best_epoch)
    metrics["peak_cuda_mib"] = (torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None)
    save_tensor(path / "episodes.pt", episodes)
    return {"metrics": metrics, "history": history, "checkpoint": str(best_path.relative_to(path.parent.parent))}


def load_model(root, task, profile, device):
    dataset = task["dataset"]
    intent = _build_experiment(dataset["intent"], device=device, dtype=torch.float64)
    model = build_model(intent, task["config"], dataset, device)
    state = torch.load(Path(root) / "tasks" / task["id"] / "best.pt", map_location="cpu", weights_only=True)
    if state["task_hash"] != digest(task):
        raise ValueError(f"checkpoint does not match {task['id']}")
    model.load_state_dict(state["model"])
    return model.eval(), intent


@torch.inference_mode()
def benchmark(root, tasks, profiles, device):
    ds = tasks[0]["dataset"]
    count, draws = profiles["rollout_prefixes"], profiles["rollout_draws"]
    cohort = get_cohort(root, ds, profiles, "benchmark", count)
    prefix = cohort.observations[:, :ds["t"]].to(device).contiguous()
    anchors = None if cohort.anchors is None else cohort.anchors.to(device)
    model, intent = load_model(root, tasks[0], profiles, device)
    rng = random_stream(profiles["seed"], f"{ds.get('cell_id', ds['group'])}:latency", device)
    suffix = intent.sample_continuations(prefix, ds["k"], num_samples=draws, generator=rng)
    flat = combined(prefix, suffix).flatten(0, 1)
    markers = None if anchors is None else anchors.repeat_interleave(draws)
    latency = {}
    for task in tasks:
        model, _ = load_model(root, task, profiles, device)
        elapsed = []
        for repeat in range(profiles["benchmark_warmup"] + profiles["benchmark_repeats"]):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
            if not model.transformer and not model.anchored:
                model.cached_rollouts(prefix, suffix)
            else:
                for idx, chunk in _chunks(flat, profiles["batch_size"]):
                    _logits(model, chunk, None if markers is None else markers[idx:idx + len(chunk)])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if repeat >= profiles["benchmark_warmup"]:
                elapsed.append(1000 * (perf_counter() - started))
        latency[task["architecture"]] = float(torch.tensor(elapsed, dtype=torch.float64).quantile(0.5))
    return {"latency_ms": latency, "prefixes": count, "rollouts": draws,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
