"""Shared HMM continuation draws and self-consistent Experiment 8 estimators."""

from hashlib import sha256
from math import sqrt

import torch

from ..selection.convergence import checkpoint_posteriors, prefix_belief
from ..selection.oracle import kl
from . import exp2
from .data import episode_batches, random_stream
from .ensemble import prefix_scores
from .exp7_scores import oracle_risks, posterior_for
from .sea import _log_predictions, entropy


def fingerprint(*tensors):
    result = sha256()
    for tensor in tensors:
        if tensor is not None:
            result.update(str((tensor.shape, tensor.dtype)).encode())
            result.update(tensor.contiguous().numpy().tobytes())
    return result.hexdigest()


@torch.inference_mode()
def make_cache(intent, episodes, seed, split, draws, horizons):
    t = int(episodes.prefix_lengths[0])
    prefix = episodes.observations[:, :t].contiguous()
    rng = random_stream(seed, f"exp8:continuations:{split}")
    suffixes = []
    truth, _, specification = oracle_risks(posterior_for(intent, episodes), intent.target_probs)
    oracle = {k: [] for k in horizons}
    start = 0
    for batch in episode_batches(episodes, exp2.EVALUATION_PREFIX_BATCH):
        x = prefix[start:start + len(batch)]
        suffix = intent.sample_continuations(x, max(horizons), num_samples=draws, generator=rng)
        suffixes.append(suffix)
        states = checkpoint_posteriors(intent, prefix_belief(intent, x), suffix, horizons)
        for k, state in zip(horizons, states, strict=True):
            future = state.intent @ intent.target_probs
            gains = kl(future, truth[start:start + len(batch), None].log())
            matched = entropy(future.mean(1)) - entropy(future).mean(1)
            oracle[k].append(torch.stack((gains.mean(1), gains.std(1) / sqrt(draws), matched), dim=1))
        start += len(batch)
    suffix = torch.cat(suffixes)
    return dict(prefix=prefix, anchors=episodes.anchors, suffix=suffix, prefix_id=torch.arange(len(prefix)),
                prefix_digest=fingerprint(prefix, episodes.anchors), draw_digest=fingerprint(suffix),
                truth=truth, specification=specification, oracle={k: torch.cat(v) for k, v in oracle.items()})


@torch.inference_mode()
def evaluate(members, config, cache, horizons):
    results = {k: [] for k in horizons}
    prefix, suffix = cache["prefix"], cache["suffix"]
    t = prefix.shape[1]
    for start in range(0, len(prefix), exp2.EVALUATION_PREFIX_BATCH):
        batch = slice(start, start + exp2.EVALUATION_PREFIX_BATCH)
        x, future = prefix[batch], suffix[batch]
        anchors = None if cache["anchors"] is None else cache["anchors"][batch]
        lengths = torch.full((len(x),), t)
        direct = _log_predictions(members, x, lengths, anchors, config).cpu()
        truth, spec = cache["truth"][batch], cache["specification"][batch]
        risks = prefix_scores(direct, truth)
        b, draws = future.shape[:2]
        flat = torch.cat((x[:, None].expand(-1, draws, -1), future), dim=2).flatten(0, 1)
        markers = None if anchors is None else anchors.repeat_interleave(draws)
        for k in horizons:
            extended = exp2.extension_log_predictions(members, flat, torch.full((b * draws,), t + k),
                                                       markers, (b, draws), config)
            gains = exp2.estimate(direct, extended, truth, spec)
            if (gains["ensemble_gap"] < -exp2.TOLERANCE).any():
                raise ValueError(f"within-member gain below marginal gain at k={k}")
            gain, se, matched = cache["oracle"][k][batch].unbind(1)
            row = dict(prefix_id=cache["prefix_id"][batch], bald=risks["bald"], member_kl=risks["member_kl"],
                       ensemble_kl=risks["ensemble_kl"], specification=spec, oracle_gain=gain,
                       oracle_mc_se=se, oracle_matched=matched, single=gains["self_consistent_gain"],
                       l1=gains["ensemble_l1"], l2=gains["ensemble_l2"], gap=gains["ensemble_gap"])
            if any(not v.isfinite().all() for v in row.values()):
                raise ValueError(f"nonfinite Experiment 8 scores at k={k}")
            results[k].append(row)
    return {k: {name: torch.cat([batch[name] for batch in batches]) for name in batches[0]}
            for k, batches in results.items()}
