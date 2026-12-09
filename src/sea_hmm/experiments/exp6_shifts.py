"""Process shifts and independent prefix-likelihood calibration for Experiment 6."""

from math import sqrt

import torch

from ..config import _build_experiment
from .data import random_stream

SHIFT_TYPES = ("dynamics", "emissions")
SEVERITIES = ("near", "far", "calibrated")
SHIFTS = tuple(f"{kind}-{severity}" for kind in SHIFT_TYPES for severity in SEVERITIES)
TARGET = .05
TOLERANCE = .005
PILOT_BATCH = 2048


def _transition(component, severity, weight):
    original = torch.tensor(component["transition_probs"], dtype=torch.float64)
    n = len(original)
    eye = torch.eye(n, dtype=original.dtype)
    if severity == "near":
        shifted = original - .05 * eye + (.05 / (n - 1)) * (1 - eye)
    elif n == 3:
        shifted = .05 * original + .95 * eye.roll(1, dims=1)
    else:
        stay = .05 + .15 * original.diag()
        shifted = torch.diag(stay) + (1 - stay[:, None]) * (1 - eye)
    return original.lerp(shifted, weight).tolist()


def _emissions(component, severity, weight):
    emissions = component["emissions"]
    if component["type"] == "continuous":
        offset = weight * (.20 if severity == "near" else 3.)
        if isinstance(emissions, dict):
            return {**emissions, "means": [[row[0] + offset, *row[1:]] for row in emissions["means"]]}
        return [[mean + offset, std] for mean, std in emissions]
    original = torch.tensor(emissions, dtype=torch.float64)
    if severity == "near":
        eye = torch.eye(len(original), dtype=original.dtype)
        shifted = original - .05 * eye + .025 * (1 - eye)
    else:
        shifted = .20 * original + .80 * original.new_tensor([.90, .05, .05])
    return original.lerp(shifted, weight).tolist()


def shifted_config(config, kind, severity, weight=1.):
    if kind not in SHIFT_TYPES or severity not in ("near", "far") or not 0 <= weight <= 1:
        raise ValueError("invalid process shift")

    def component_shift(component):
        if kind == "dynamics":
            return {**component, "transition_probs": _transition(component, severity, weight)}
        return {**component, "emissions": _emissions(component, severity, weight)}

    if config["type"] == "anchored":
        return {**config, "hmm": component_shift(config["hmm"])}
    return {**config, "components": [component_shift(component) for component in config["components"]]}


def residual_config(config):
    head = config["target_probs"]
    other = .40 / (len(head[0]) - 1)
    return {**config, "target_probs": [[.60, *([other] * (len(head[0]) - 1))], *head[1:]]}


@torch.inference_mode()
def prefix_divergence(id_intent, shifted, t, count, seed, stream):
    rng = random_stream(seed, stream)
    blocks = []
    for start in range(0, count, PILOT_BATCH):
        n = min(PILOT_BATCH, count - start)
        generated = shifted.sample([t] * n, 1, generator=rng)
        prefix = generated.trajectory.observations[:, :t].contiguous()
        blocks.append((shifted.log_likelihood(prefix) - id_intent.log_likelihood(prefix)) / t)
    values = torch.cat(blocks)
    mean = float(values.mean())
    half = 1.96 * float(values.std(unbiased=True)) / sqrt(count)
    return {"mean": mean, "lower": mean - half, "upper": mean + half, "prefixes": count}


def calibrate(case, kind, seed, search_count, audit_count, iterations):
    """Tune on a common-random-number pilot and audit with independent streams."""
    id_intent = case.build()
    t = case.prefix_length
    stream = f"exp6:{case.name}:t{t}:{kind}"

    def build(config):
        return _build_experiment(config, device="cpu", dtype=torch.float64)

    far = shifted_config(case.config, kind, "far")
    estimate = prefix_divergence(id_intent, build(far), t, search_count, seed, f"{stream}:search")["mean"]
    best = min((abs(estimate - TARGET), 1.), (TARGET, 0.))
    low, high = 0., 1.
    for _ in range(iterations):
        weight = (low + high) / 2
        candidate = shifted_config(case.config, kind, "far", weight)
        estimate = prefix_divergence(id_intent, build(candidate), t, search_count, seed, f"{stream}:search")["mean"]
        best = min(best, (abs(estimate - TARGET), weight))
        if estimate < TARGET:
            low = weight
        else:
            high = weight

    calibrated = shifted_config(case.config, kind, "far", best[1])
    candidates = {"near": shifted_config(case.config, kind, "near"), "far": far, "calibrated": calibrated}
    variants = {}
    for severity, config in candidates.items():
        audit = prefix_divergence(id_intent, build(config), t, audit_count, seed, f"{stream}:audit:{severity}")
        variants[f"{kind}-{severity}"] = {"config": config, "distance": audit}
    near_audit = variants[f"{kind}-near"]["distance"]
    far_audit = variants[f"{kind}-far"]["distance"]
    separated = near_audit["upper"] < far_audit["lower"]
    for severity in ("near", "far"):
        variants[f"{kind}-{severity}"]["near_far_separated"] = separated
    variants[f"{kind}-calibrated"].update(
        weight=best[1], target_met=abs(variants[f"{kind}-calibrated"]["distance"]["mean"] - TARGET) <= TOLERANCE,
    )
    return variants
