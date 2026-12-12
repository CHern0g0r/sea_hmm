"""Exact controls and paired continuation scores for Experiment 7."""

from dataclasses import replace
from hashlib import sha256
from math import sqrt
from time import perf_counter

import torch

from ..data import AnchoredIntent
from ..selection.convergence import anchor_ahead, checkpoint_posteriors, prefix_belief
from ..selection.oracle import kl
from .data import episode_batches, random_stream
from .ensemble import prefix_scores
from .exp2 import EVALUATION_PREFIX_BATCH, extension_log_predictions
from .sea import _cross_entropy, _extensions, _log_predictions, continuation_terms, entropy

TOLERANCE = 1e-10


def check_close(name, actual, expected):
    error = float((actual - expected).abs().amax())
    if not error <= TOLERANCE:
        raise ValueError(f"{name}: maximum error {error:.4g} exceeds {TOLERANCE:g} nats")
    return error


def split_probabilities(probabilities, fractions):
    fractions = probabilities.new_tensor(fractions)
    return (probabilities.unsqueeze(-1) * fractions).flatten(-2)


def posterior_for(intent, episodes):
    anchors = {} if episodes.anchors is None else {"anchors": episodes.anchors}
    return intent.intent_posterior(episodes.observations, lengths=episodes.prefix_lengths, **anchors)


def oracle_risks(posterior, head):
    predictive = posterior @ head
    residual = posterior @ entropy(head)
    per_intent = kl(head, predictive[:, None].log())
    specification = (posterior * per_intent).sum(dim=-1)
    return predictive, residual, specification


def residual_check(posterior, head, fractions, log_predictions):
    split_head = split_probabilities(head, fractions)
    truth, residual, spec = oracle_risks(posterior, head)
    split_truth, split_residual, split_spec = oracle_risks(posterior, split_head)
    split_logs = (log_predictions.unsqueeze(-1) + head.new_tensor(fractions).log()).flatten(-2)
    ref = prefix_scores(log_predictions, truth)
    split = prefix_scores(split_logs, split_truth)
    return {
        "residual_shift_error": check_close(
            "class-split residual shift", split_residual - residual, entropy(head.new_tensor(fractions))
        ),
        "specification_invariance_error": check_close("class-split specification", split_spec, spec),
        "member_kl_invariance_error": check_close("factorized member KL", split["member_kl"], ref["member_kl"]),
        "ensemble_kl_invariance_error": check_close(
            "factorized ensemble KL", split["ensemble_kl"], ref["ensemble_kl"]
        ),
    }


def channel_check(intent, episodes, *, overlap, informative):
    posterior = posterior_for(intent, episodes)
    head = intent.target_probs
    _, residual, specification = oracle_risks(posterior, head)
    errors = {
        "row_entropy_error": check_close("equal target-row entropy", entropy(head), entropy(head[0])),
        "residual_invariance_error": check_close("channel residual entropy", residual, entropy(head[0])),
    }
    if overlap:
        if isinstance(intent, AnchoredIntent):
            transition = torch.linalg.matrix_power(intent.hmm._transition, anchor_ahead(intent))
            prior = intent.hmm._initial @ transition
        else:
            prior = intent._prior
        errors["overlap_posterior_error"] = check_close("complete-overlap posterior", posterior, prior)
        errors["overlap_specification_error"] = check_close(
            "complete-overlap specification", specification, entropy(prior @ head) - entropy(head[0])
        )
    if informative and isinstance(intent, AnchoredIntent):
        distance = anchor_ahead(intent)
        if distance != 2 or (episodes.anchors - episodes.prefix_lengths + 1 != distance).any():
            raise ValueError("Anchored Mess3 must retain the two-step future anchor")
        transition = torch.linalg.matrix_power(intent.hmm._transition, distance)
        prefix = episodes.observations[:, :int(episodes.prefix_lengths[0])]
        expected = intent.hmm.filter(prefix)[:, -1] @ transition
        errors["future_anchor_posterior_error"] = check_close("future-anchor posterior", posterior, expected)
        _, _, perfect_prefix_specification = oracle_risks(transition, head)
        floor = float(perfect_prefix_specification.min())
        if floor <= TOLERANCE or float(specification.min()) < floor - TOLERANCE:
            raise ValueError("informative endpoint violated the future-anchor specification floor")
        errors["future_anchor_specification_floor"] = floor
    return {"residual": float(residual.mean()), "specification": float(specification.mean()), **errors}


def _update_hash(fingerprint, tensor):
    tensor = tensor.contiguous()
    fingerprint.update(str((tensor.shape, tensor.dtype)).encode())
    fingerprint.update(tensor.numpy().tobytes())


@torch.inference_mode()
def evaluate(intent, members, episodes, config, pool, horizons, split, factorized_fractions):
    """Score identical CPU-sampled suffixes across members, checkpoints, and data budgets."""
    t, = config.data.prefix_lengths
    maximum = horizons[-1]
    pool = replace(pool, data=replace(pool.data, lookahead=maximum))
    rng = random_stream(config.seed, f"exp7:continuations:{split}")
    head = intent.target_probs
    results = {horizon: {} for horizon in horizons}
    elapsed = dict.fromkeys(horizons, 0.0)
    prefixes = sha256()
    draws = sha256()
    factorized = {rho: {} for rho in factorized_fractions}
    prefix_seconds = 0.0
    for batch in episode_batches(episodes, EVALUATION_PREFIX_BATCH):
        flat, lengths, anchors, weights = _extensions(intent, batch, pool, rng, None)
        observations = batch.observations[:, :t].contiguous()
        suffixes = flat.unflatten(0, weights.shape)[:, :, t:t + maximum]
        _update_hash(prefixes, observations)
        _update_hash(draws, suffixes)
        posterior = posterior_for(intent, batch)
        truth, residual, specification = oracle_risks(posterior, head)

        started = perf_counter()
        prefix = _log_predictions(members, observations, batch.prefix_lengths, batch.anchors, config).cpu()
        prefix_seconds += perf_counter() - started
        risk = prefix_scores(prefix, truth)
        total = _cross_entropy(truth[:, None], prefix).mean(dim=1)
        identity_error = total - residual - specification - risk["member_kl"]
        check_close("mean member cross-entropy decomposition", identity_error, 0.0)

        for rho, errors in factorized.items():
            measured = residual_check(posterior, head, (1 - rho, rho), prefix)
            for key, value in measured.items():
                errors[key] = max(errors.get(key, 0.0), value)

        states = checkpoint_posteriors(intent, prefix_belief(intent, observations), suffixes, horizons)
        for horizon, future in zip(horizons, states, strict=True):
            future_truth = future.intent @ head
            gains = kl(future_truth, truth[:, None].log())
            future_entropy = entropy(future_truth)
            started = perf_counter()
            predictions = extension_log_predictions(members, flat, lengths - (maximum - horizon),
                                                    anchors, weights.shape, config)
            elapsed[horizon] += perf_counter() - started
            rollout = continuation_terms(predictions, weights)
            scores = {
                **risk,
                "residual": residual, "specification": specification, "member_cross_entropy": total,
                "risk_identity_error": identity_error.abs(),
                "specification_estimate": rollout["specification_lower_bound"],
                "residual_estimate": rollout["effective_residual"],
                "rollout_bald": rollout["epistemic_disagreement"],
                "oracle_gain": gains.mean(dim=1),
                "oracle_gain_mc_se": gains.std(dim=1, unbiased=True) / sqrt(weights.shape[1]),
                "oracle_gain_matched": entropy(future_truth.mean(dim=1)) - future_entropy.mean(dim=1),
                "oracle_effective_residual": future_entropy.mean(dim=1),
                "oracle_effective_residual_mc_se": future_entropy.std(dim=1, unbiased=True) / sqrt(weights.shape[1]),
            }
            for name, values in scores.items():
                if not torch.isfinite(values).all():
                    raise ValueError(f"nonfinite Experiment 7 score at k={horizon}: {name}")
                results[horizon].setdefault(name, []).append(values)
    return {
        "prefix_digest": prefixes.hexdigest(),
        "suffix_digest": draws.hexdigest(),
        "factorized": factorized,
        "scores": {k: {name: torch.cat(values) for name, values in columns.items()} for k, columns in results.items()},
        "inference_seconds": {k: seconds + prefix_seconds for k, seconds in elapsed.items()},
    }
