from itertools import product

import torch

from ..config import _build_experiment
from ..experiments.data import observation_model, random_stream
from ..experiments.sea import entropy


def combined(prefixes, suffixes):
    return torch.cat((prefixes[:, None].expand(-1, suffixes.shape[1], *prefixes.shape[1:]), suffixes), dim=2)


def predict(intent, observations, anchors):
    return intent.predict_target(observations, **({} if anchors is None else {"anchors": anchors}))


def posterior(intent, observations, anchors):
    return intent.intent_posterior(observations, **({} if anchors is None else {"anchors": anchors}))


def kl(truth, log_prediction):
    return (-torch.where(truth > 0, truth * log_prediction, 0).sum(dim=-1) - entropy(truth)).clamp_min(0)


def continuation_oracle(intent, prefix, suffix, anchors, short_probs, *, exact=False, state_entropy=False):
    """Conditional expected target KL and, optionally, anchor-state entropy."""
    flat = combined(prefix, suffix).flatten(0, 1)
    weights = intent.log_likelihood(flat).reshape(suffix.shape[:2]).softmax(dim=1) if exact else None
    extended_anchors = None if anchors is None else anchors.repeat_interleave(suffix.shape[1])
    if exact:
        # Some enumerated suffixes are impossible under all mixture components.
        valid = weights.flatten() > 0
    else:
        valid = torch.ones(len(flat), dtype=torch.bool, device=flat.device)
    extended = posterior(intent, flat[valid], None if anchors is None else extended_anchors[valid])
    extended_targets = extended @ intent.target_probs
    prefix_targets = short_probs.repeat_interleave(suffix.shape[1], dim=0)[valid]
    terms = [kl(extended_targets, prefix_targets.log())]
    if state_entropy:
        terms.append(entropy(extended))
    means = []
    for term in terms:
        if weights is None:
            means.append(term.reshape(suffix.shape[:2]).mean(dim=1))
        else:
            scores = weights.new_zeros(weights.numel())
            scores[valid] = term
            means.append((scores.reshape_as(weights) * weights).sum(dim=1))
    return means


@torch.inference_mode()
def oracle_sweep(spec, task, profile, device):
    intent = _build_experiment(spec, device=device, dtype=torch.float64)
    alphabet = observation_model(intent).num_symbols
    horizons = task["horizons"]
    t = task["t"]
    enumerate_at = {k: torch.tensor(list(product(range(alphabet), repeat=k)), device=device)
                    for k in horizons if alphabet is not None and alphabet ** k <= 256}
    sampled = [k for k in horizons if k not in enumerate_at]
    rng = random_stream(profile["seed"], task["id"] + ":prefix", device)
    rolls = random_stream(profile["seed"], task["id"] + ":suffix", device)
    specifications, residuals = [], []
    gains = {k: [] for k in horizons}
    state_entropies = []
    # Bound the size of the flattened rollout batches at long horizons.
    for start in range(0, profile["prefixes"], 16):
        batch = intent.sample([t] * min(16, profile["prefixes"] - start), 1, generator=rng)
        prefix, anchors = batch.trajectory.observations[:, :t], batch.anchors
        z = posterior(intent, prefix, anchors)
        residual = z @ entropy(intent.target_probs)
        short_probs = z @ intent.target_probs
        target_entropy = entropy(short_probs)
        specifications.append((target_entropy - residual).cpu())
        residuals.append(residual.cpu())
        suffixes = (intent.sample_continuations(prefix, max(sampled), num_samples=profile["draws"], generator=rolls)
                    if sampled else None)
        for k in horizons:
            exact = k in enumerate_at
            suffix = enumerate_at[k].expand(len(prefix), -1, -1) if exact else suffixes[:, :, :k]
            expected = continuation_oracle(intent, prefix, suffix, anchors, short_probs, exact=exact,
                                           state_entropy=k == 64 and anchors is not None)
            gains[k].append(expected[0].cpu())
            if len(expected) == 2:
                state_entropies.append(expected[1].cpu())
    specification = torch.cat(specifications)
    spec_mean = float(specification.mean())
    res_mean = float(torch.cat(residuals).mean())
    iqr = torch.quantile(specification, specification.new_tensor([0.25, 0.75])).diff().item()
    rows = []
    for k, values in gains.items():
        gain = torch.cat(values).mean().item()
        rows.append({
            "candidate": task["candidate"], "group": task["group"], "t": t, "k": k,
            "displacement": task["displacement"], "prefixes": profile["prefixes"],
            "specification": spec_mean, "iqr": iqr, "residual": res_mean, "lower_bound": gain,
            "residual_ratio": res_mean / (res_mean + spec_mean) if res_mean + spec_mean > 0 else None,
            "efficiency": gain / spec_mean if spec_mean > 1e-12 else None,
            "target_gap": spec_mean - gain,
            "anchor_entropy": float(torch.cat(state_entropies).mean()) if k == 64 and state_entropies else None,
            "method": "enumerated" if k in enumerate_at else "sampled",
            "continuations": len(enumerate_at[k]) if k in enumerate_at else profile["draws"],
        })
    return {"rows": rows}


def select_datasets(rows, groups, production_horizons, smoke=False):
    prefixes = {(r["candidate"], r["t"], r["displacement"]): r for r in rows if r["k"] == 1}
    for row in rows:
        candidate, t, delta, k = (row[key] for key in ("candidate", "t", "displacement", "k"))
        one = prefixes[candidate, t, delta]
        zero = prefixes.get((candidate, t, 0))
        threshold = 0.50 if row["group"].startswith("anchored") else 0.80
        row["failures"] = [
            gate for gate, passed in {
                "selection_horizon": k in production_horizons,
                "mean_specification": row["specification"] >= 0.15,
                "specification_iqr": row["iqr"] >= 0.10,
                "residual_ratio": row["residual_ratio"] is not None and 0.20 <= row["residual_ratio"] <= 0.80,
                "max_lookahead_gain": row["efficiency"] is not None and row["efficiency"] >= threshold,
                "one_step_gain": one["efficiency"] is not None and one["efficiency"] <= 0.70,
                "future_anchor_rule": delta is None or delta >= 0 or (zero is not None and zero["specification"] < 0.15),
            }.items() if not passed
        ]
    selected = []
    for group in groups:
        choices = [r for r in rows if r["group"] == group and not r["failures"]]
        if not choices and smoke:
            choices = [r for r in rows if r["group"] == group and r["k"] == max(production_horizons)]
        preferred = {r["candidate"] for r in choices if r["displacement"] == 0}
        choices = [r for r in choices if r["candidate"] not in preferred or r["displacement"] == 0]
        if choices:
            selected.append(min(choices, key=lambda r: (r["t"] + r["k"], r["t"], r["candidate"],
                                                        abs(r["displacement"] or 0), r["displacement"] or 0)))
    return selected
