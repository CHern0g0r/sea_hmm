"""Sweep target-head temperature at each base process's configured lookahead."""

from __future__ import annotations

import argparse
import json
from itertools import product
from math import inf, isnan, sqrt
from pathlib import Path
from statistics import fmean, stdev

import torch
from torch import Tensor

from ..experiments.data import observation_model, random_stream
from . import reporting
from .convergence import (
    BATCH1_BASE_PROCESSES,
    BATCH_SIZE,
    DRAWS,
    EXACT_LIMIT,
    NORMAL_95,
    PREFIXES,
    SEED,
    TOLERANCE,
    BaseCase,
    ConditionalPosterior,
    checkpoint_posteriors,
    load_base_cases,
    prefix_belief,
    prefix_intent_posterior,
    sample_prefixes,
    summarize_metric,
    target_information,
)

TEMPERATURES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, inf)
METRICS = ("gain", "gain_kl", "gap", "residual_change", "gain_identity_error", "upper_excess")


def temperature_head(head: Tensor, tau: float) -> Tensor:
    """Apply temperature to log probabilities, preserving each row's support at positive tau."""
    if tau < 0 or isnan(tau):
        raise ValueError("temperature must be nonnegative")
    if tau == 1:
        return head
    if tau == 0:
        mask = head == head.amax(dim=-1, keepdim=True)
        return mask.to(head.dtype) / mask.sum(dim=-1, keepdim=True)
    if tau == inf:
        support = head > 0
        return support.to(head.dtype) / support.sum(dim=-1, keepdim=True)
    logits = head.log()
    centered = logits - logits.amax(dim=-1, keepdim=True)
    return (centered / tau).softmax(dim=-1)


def score_head(posterior: ConditionalPosterior, head: Tensor, prefix_probs: Tensor) -> dict[str, Tensor]:
    terms = target_information(posterior.intent, head, prefix_probs)
    scores = {"specification": terms.specification, "residual": terms.residual}
    gain = terms.gain
    for key, values in (
        ("gain", gain),
        ("gain_kl", terms.gain_kl),
        ("gap", terms.gap),
        ("residual_change", terms.future_residual - terms.residual[:, None]),
        ("gain_identity_error", terms.gain_kl - gain),
        ("upper_excess", terms.gain_kl - terms.specification[:, None]),
    ):
        scores[key], scores[f"{key}_mc_se"] = posterior.estimate(values)

    if not all(torch.isfinite(values).all() for values in scores.values()):
        raise ValueError("nonfinite target score")

    spec = scores["specification"]
    deficit = scores["gain"] < -TOLERANCE
    excess = scores["upper_excess"] > TOLERANCE
    if posterior.weights is not None:
        decomposition_error = scores["gain_identity_error"].abs() > TOLERANCE
        residual_error = scores["residual_change"].abs() > TOLERANCE
        if (deficit | excess | decomposition_error | residual_error).any():
            raise ValueError("exact continuation expectation failed the information identities")
    else:
        deficit = scores["gain"] + NORMAL_95 * scores["gain_mc_se"] < -TOLERANCE
        excess = scores["upper_excess"] - NORMAL_95 * scores["upper_excess_mc_se"] > TOLERANCE
    scores["bound_flag"] = deficit | excess

    if torch.equal(head, head[:1].expand_as(head)):
        if (spec.abs() > TOLERANCE).any() or (scores["gain_kl"].abs() > TOLERANCE).any():
            raise ValueError("an intent-independent head produced nonzero specification or gain")
    return scores


def evaluate_case(case: BaseCase, temperatures: tuple[float, ...], prefixes: int, draws: int) -> list[dict]:
    intent = case.build()
    heads = {tau: temperature_head(intent.target_probs, tau) for tau in temperatures}
    k = case.lookahead
    if type(k) is not int or k < 1:
        raise ValueError(f"{case.name} requires a positive integer data.lookahead")
    observations = sample_prefixes(case, intent, prefixes)
    symbols = observation_model(intent).num_symbols
    enumeration = None
    if symbols is not None and symbols**k <= EXACT_LIMIT:
        enumeration = torch.tensor(list(product(range(symbols), repeat=k)))
    exact = enumeration is not None
    rng = random_stream(SEED, case.name + ":temperature:suffix")

    rows = []
    for start in range(0, len(observations), BATCH_SIZE):
        batch = observations[start:start + BATCH_SIZE]
        belief = prefix_belief(intent, batch)
        prefix_probs = prefix_intent_posterior(intent, batch, belief)
        if exact:
            suffixes = enumeration.expand(len(batch), -1, -1)
        else:
            suffixes = intent.sample_continuations(batch, k, num_samples=draws, generator=rng)
        posterior = next(checkpoint_posteriors(intent, belief, suffixes, {k}, exact=exact))
        for tau, head in heads.items():
            try:
                scores = score_head(posterior, head, prefix_probs)
            except ValueError as error:
                raise ValueError(f"{case.name}, tau={tau}, k={k}, prefix batch {start}: {error}") from error
            columns = [values.tolist() for values in scores.values()]
            for index, values in enumerate(zip(*columns), start):
                rows.append({
                    "case": case.name, "source": case.name, "prefix_id": index,
                    "t": case.prefix_length, "k": k, "temperature": tau,
                    "method": "enumerated" if exact else "sampled", "continuations": suffixes.shape[1],
                    **dict(zip(scores, values)),
                })
    return rows


def summarize(temperature_rows: list[dict]) -> dict:
    first = temperature_rows[0]
    count = len(temperature_rows)
    metrics = {}
    for key in METRICS:
        metrics.update(summarize_metric(temperature_rows, key))
    spec = fmean(row["specification"] for row in temperature_rows)

    fraction = low = high = None
    if spec > TOLERANCE:
        fraction = metrics["gain"] / spec
        centered = [row["gain"] - fraction * row["specification"] for row in temperature_rows]
        se = max(stdev(centered) / sqrt(count), metrics["gain_mc_se"]) / spec
        low, high = fraction - NORMAL_95 * se, fraction + NORMAL_95 * se
    return {
        **{key: first[key] for key in ("case", "t", "k", "temperature", "method", "continuations")},
        "prefixes": count,
        "residual": fmean(row["residual"] for row in temperature_rows),
        "specification": spec,
        "fraction_recovered": fraction,
        "fraction_recovered_ci95_low": low,
        "fraction_recovered_ci95_high": high,
        "prefix_bound_flags": sum(row["bound_flag"] for row in temperature_rows),
        **metrics,
    }


@torch.inference_mode()
def run(config_root: Path, output: Path, *, temperatures=TEMPERATURES, prefixes=PREFIXES, draws=DRAWS) -> None:
    temperatures = tuple(sorted(temperatures))
    if not temperatures or len(set(temperatures)) != len(temperatures) or not all(t >= 0 for t in temperatures):
        raise ValueError("temperatures must be distinct, nonnegative numbers")
    if prefixes < 2 or draws < 2:
        raise ValueError("at least two prefixes and two conditional draws are required")

    cases = load_base_cases(config_root, names=BATCH1_BASE_PROCESSES)
    output.mkdir(parents=True)
    per_prefix = output / "per_prefix"
    per_prefix.mkdir()
    manifest = {
        "seed": SEED, "prefixes_per_case": prefixes, "rollouts": draws, "dtype": "float64",
        "device": "cpu", "torch": str(torch.__version__), "threads": torch.get_num_threads(),
        "temperatures": [tau if tau != inf else "inf" for tau in temperatures],
        "temperature_rule": "row-wise softmax(log(p) / tau); tau=0 selects row maxima and tau=inf is uniform on support",
        "shared_samples": "Each case shares the same prefixes and conditional suffixes across temperatures.",
        "units": "nats",
        "gain": "prefix specification minus expected specification after the continuation",
        "gain_identity_error": "direct expected target KL minus the gap-based gain",
        "residual_change": "expected post-continuation residual minus prefix residual",
        "fraction_recovered": "mean gain divided by mean specification; blank when mean specification is <= 1e-9",
        "intervals": "Nominal 95% normal intervals; sampled prefix flags are pointwise diagnostics.",
        "cases": {case.name: {"prefix_length": case.prefix_length, "lookahead": case.lookahead, "intent": case.config}
                  for case in cases},
    }
    (output / "config.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = []
    curves = {}
    for case in cases:
        scores = evaluate_case(case, temperatures, prefixes, draws)
        reporting.write_table(per_prefix / f"{case.name}.csv", scores)
        by_temperature = {tau: [] for tau in temperatures}
        for row in scores:
            by_temperature[row["temperature"]].append(row)
        case_summary = [summarize(rows) for rows in by_temperature.values()]
        summary.extend(case_summary)
        curves[f"{case.name.replace('_', ' ')} (k={case.lookahead})"] = [
            (row["residual"], row["fraction_recovered"]) for row in case_summary
        ]
        print(f"Finished {case.name} (k={case.lookahead})", flush=True)
    reporting.write_table(output / "summary.csv", summary)
    reporting.line_plot(output / "recovery-vs-residual.svg", "Target-head temperature sweep",
                        "Mean residual uncertainty (nats)", "Fraction of specification recovered",
                        curves, continuous_x=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=Path("cfg"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for sweep artifacts")
    parser.add_argument("--prefixes", type=int, default=PREFIXES, help=f"Prefixes per case (default {PREFIXES})")
    parser.add_argument("--draws", type=int, default=DRAWS, help=f"Conditional rollouts per prefix (default {DRAWS})")
    parser.add_argument("--temperatures", type=float, nargs="+", default=TEMPERATURES,
                        help="Nonnegative temperatures; use 0 for the cold limit and inf for the uniform limit")
    args = parser.parse_args()
    run(args.config_root, args.output, temperatures=args.temperatures, prefixes=args.prefixes, draws=args.draws)


if __name__ == "__main__":
    main()
