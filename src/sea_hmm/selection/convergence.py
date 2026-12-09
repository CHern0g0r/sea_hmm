"""Experiment 1: exact-oracle lookahead convergence on the five base processes and Mess3."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import fmean, variance

import torch
from torch import Tensor

from ..config import _build_experiment, _read_yaml, _resolve_experiment
from ..data import AnchoredIntent
from ..experiments.data import Intent, observation_model, random_stream
from ..experiments.sea import entropy
from .catalog import load_catalog, noisy_head
from .oracle import kl

HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128)
SEED = 42
PREFIXES = 5_000
DRAWS = 256
BATCH_SIZE = 32
EXACT_LIMIT = 256
TOLERANCE = 1e-9
BATCH1_BASE_PROCESSES = (
    "anchored_cpg",
    "anchored_gaussian",
    "anchored_mess3",
    "static_gaussian_dynamics_only",
    "static_gaussian_mean_separated",
)
NORMAL_95 = 1.96


@dataclass(frozen=True)
class Case:
    name: str
    config: dict
    prefix_length: int

    def build(self) -> Intent:
        return _build_experiment(self.config, device="cpu", dtype=torch.float64)


@dataclass(frozen=True)
class BaseCase(Case):
    lookahead: int


@dataclass(frozen=True)
class ConditionalPosterior:
    intent: Tensor
    endpoint_joint: Tensor | None
    weights: Tensor | None

    def estimate(self, values: Tensor) -> tuple[Tensor, Tensor]:
        if self.weights is not None:
            return (values * self.weights).sum(dim=1), torch.zeros_like(values[:, 0])
        return values.mean(dim=1), values.std(dim=1, unbiased=True) / sqrt(values.shape[1])


def load_base_cases(config_root: Path, *, names: tuple[str, ...] | None = None) -> list[BaseCase]:
    base_dir = config_root / "process" / "base"
    paths = sorted(base_dir.glob("*.yaml")) if names is None else [base_dir / f"{name}.yaml" for name in names]
    base_cases = []
    for path in paths:
        raw = _read_yaml(path)
        data = raw["data"]
        prefix_length, = data["prefix_lengths"]
        resolved = _resolve_experiment(raw["intent"], path.parent)
        base_cases.append(BaseCase(path.stem, resolved, prefix_length, data["lookahead"]))
    if not base_cases:
        raise ValueError(f"No base processes found under {base_dir}")
    return base_cases


def load_cases(config_root: Path) -> tuple[list[BaseCase], tuple[Case, Case]]:
    base_cases = load_base_cases(config_root, names=BATCH1_BASE_PROCESSES)

    _, catalog = load_catalog(config_root / "selection.yaml", "production")
    head = noisy_head(3)
    pair = (
        Case("mess3_pair_anchored", {**catalog["a-mess3"], "displacement": 0, "target_probs": head}, 32),
        Case("mess3_pair_static", {**catalog["b1-mess3"], "target_probs": head}, 32),
    )
    return base_cases, pair


def prefix_belief(intent: Intent, prefixes: Tensor) -> Tensor:
    if isinstance(intent, AnchoredIntent):
        return intent.hmm.filter(prefixes)[:, -1]

    log_joint = []
    lengths = (prefixes.shape[1],) * len(prefixes)
    for component, log_prior in zip(intent.components, intent._log_prior):
        _, _, forward, evidence = next(component._forward_groups(prefixes, lengths))
        log_joint.append((forward[:, -1] + log_prior).masked_fill(evidence[:, None].isneginf(), -torch.inf))
    return torch.cat(log_joint, dim=-1).softmax(dim=-1)


def anchor_ahead(intent: AnchoredIntent) -> int:
    if intent.anchor != "prefix_end" or (intent.displacement or 0) > 0:
        raise ValueError("Experiment 1 requires anchors at or after the prefix end")
    return -(intent.displacement or 0)


def prefix_intent_posterior(intent: Intent, prefixes: Tensor, belief: Tensor) -> Tensor:
    if isinstance(intent, AnchoredIntent):
        transition = torch.linalg.matrix_power(intent.hmm._transition, anchor_ahead(intent))
        return belief @ transition
    return intent.intent_posterior(prefixes)


def checkpoint_posteriors(
    intent: Intent, belief: Tensor, suffixes: Tensor, horizons: set[int] | tuple[int, ...], *, exact: bool = False
) -> Iterator[ConditionalPosterior]:
    """Filter each conditional suffix once, retaining the anchor/current-state joint after the anchor."""
    batch, draws = suffixes.shape[:2]
    flat = suffixes.flatten(0, 1)
    if isinstance(intent, AnchoredIntent):
        anchor = anchor_ahead(intent)
        transition = intent.hmm._transition
        log_emissions = intent.hmm._log_emissions(flat)
        membership = None
    else:
        anchor = None
        transition = torch.block_diag(*(model._transition for model in intent.components))
        states = torch.tensor([model.num_states for model in intent.components])
        membership = torch.eye(len(states), dtype=belief.dtype).repeat_interleave(states, dim=0)
        log_emissions = torch.cat([model._log_emissions(flat) for model in intent.components], dim=-1)

    # Emission scaling keeps normalized updates stable, including Gaussian tails.
    scales = log_emissions.amax(dim=-1).masked_fill(log_emissions.isneginf().all(dim=-1), 0)
    emissions = (log_emissions - scales[..., None]).exp().transpose(0, 1).contiguous()
    current = belief.repeat_interleave(draws, dim=0)
    current = torch.diag_embed(current) if anchor == 0 else current.unsqueeze(1)
    log_evidence = current.new_zeros(batch * draws)
    tiny = torch.finfo(current.dtype).tiny

    for k, emission in enumerate(emissions, 1):
        updated = (current @ transition) * emission.unsqueeze(1)
        mass = updated.sum(dim=(-1, -2))
        current = updated / mass.clamp_min(tiny)[:, None, None]
        if exact:
            log_evidence += mass.log() + scales[:, k - 1]
        if k == anchor:
            current = torch.diag_embed(current.squeeze(1))
        if k not in horizons:
            continue

        joint = None
        if membership is not None:
            posterior = current.squeeze(1) @ membership
        elif k < anchor:
            posterior = current.squeeze(1) @ torch.linalg.matrix_power(transition, anchor - k)
        else:
            joint = current.unflatten(0, (batch, draws))
            posterior = current.sum(dim=-1)
        weights = log_evidence.reshape(batch, draws).softmax(dim=1) if exact else None
        yield ConditionalPosterior(posterior.unflatten(0, (batch, draws)), joint, weights)


@dataclass(frozen=True)
class TargetInformation:
    specification: Tensor
    residual: Tensor
    future_residual: Tensor
    gap: Tensor
    gain_kl: Tensor

    @property
    def gain(self) -> Tensor:
        return self.specification[:, None] - self.gap


def target_information(posterior: Tensor, head: Tensor, prefix_posterior: Tensor) -> TargetInformation:
    """Compute prefix information and one set of target terms per continuation."""
    head_entropy = entropy(head)
    short_probs = prefix_posterior @ head
    residual = prefix_posterior @ head_entropy
    spec = (entropy(short_probs) - residual).clamp_min(0)

    long_probs = posterior @ head
    long_residual = posterior @ head_entropy
    gap = (entropy(long_probs) - long_residual).clamp_min(0)
    return TargetInformation(spec, residual, long_residual, gap, kl(long_probs, short_probs[:, None].log()))


def head_scores(posterior: ConditionalPosterior, head: Tensor, prefix_posterior: Tensor, previous: Tensor):
    terms = target_information(posterior.intent, head, prefix_posterior)
    gain = terms.gain
    gain_mean, gain_se = posterior.estimate(gain)
    direct_gain, direct_se = posterior.estimate(terms.gain_kl)
    change, change_se = posterior.estimate(gain - previous)
    gap_mean, gap_se = posterior.estimate(terms.gap)

    endpoint = posterior.endpoint_joint
    if endpoint is not None:
        # Knowing the endpoint state screens off future observations after the anchor.
        current_probs = endpoint.sum(dim=-2)
        safe_probs = current_probs.clamp_min(torch.finfo(endpoint.dtype).tiny)
        conditional = endpoint.transpose(-1, -2) / safe_probs[..., None]
        revealed_entropy = (current_probs * entropy(conditional @ head)).sum(dim=-1)
        floor, floor_se = posterior.estimate((revealed_entropy - terms.future_residual).clamp_min(0))
    else:
        floor = floor_se = None

    return {
        "specification": terms.specification,
        "residual": terms.residual,
        "gap": gap_mean, "gap_mc_se": gap_se,
        "gain": gain_mean, "gain_mc_se": gain_se,
        "gain_kl": direct_gain, "gain_kl_mc_se": direct_se,
        "upper_excess": direct_gain - terms.specification, "upper_excess_mc_se": direct_se,
        "gain_change": change, "gain_change_mc_se": change_se,
        "endpoint_floor": floor, "endpoint_floor_mc_se": floor_se,
    }, gain if posterior.weights is None else gain_mean[:, None]


def check_scores(scores, *, exact: bool):
    gain = scores["gain"]
    spec = scores["specification"]
    change = scores["gain_change"]
    if exact:
        bound_flag = (gain < -TOLERANCE) | (gain > spec + TOLERANCE)
        decrease_flag = change < -TOLERANCE
        if (bound_flag | decrease_flag | ((scores["gain_kl"] - gain).abs() > TOLERANCE)).any():
            raise ValueError("Exact suffix enumeration failed the bound, monotonicity or KL identity")
    else:
        # These are pointwise diagnostics; many prefixes are checked at once.
        bound_flag = (
            (gain + NORMAL_95 * scores["gain_mc_se"] < -TOLERANCE)
            | (scores["upper_excess"] - NORMAL_95 * scores["upper_excess_mc_se"] > TOLERANCE)
        )
        decrease_flag = change + NORMAL_95 * scores["gain_change_mc_se"] < -TOLERANCE

    for key, values in scores.items():
        if values is not None and not torch.isfinite(values).all():
            raise ValueError(f"Non-finite estimate for {key}")
    return {"bound_flag": bound_flag, "decrease_flag": decrease_flag}


def sample_prefixes(case: Case, intent: Intent, count: int) -> Tensor:
    batch = intent.sample([case.prefix_length] * count, 1, generator=random_stream(SEED, case.name + ":prefix"))
    return batch.trajectory.observations[:, :case.prefix_length].contiguous()


def evaluate_case(case: Case, intent: Intent, prefixes: Tensor, sources: list[str], *, draws: int = DRAWS) -> list[dict]:
    symbols = observation_model(intent).num_symbols
    enumerations = {
        k: torch.tensor(list(product(range(symbols), repeat=k)))
        for k in HORIZONS if symbols is not None and symbols**k <= EXACT_LIMIT
    }
    sampled_horizons = set(HORIZONS) - enumerations.keys()
    rng = random_stream(SEED, case.name + ":suffix")
    native_head = intent.target_probs
    heads = {"noisy": native_head, "identity": torch.eye(len(native_head), dtype=native_head.dtype)}
    rows = []
    for start in range(0, len(prefixes), BATCH_SIZE):
        batch = prefixes[start:start + BATCH_SIZE]
        belief = prefix_belief(intent, batch)
        prefix_posterior = prefix_intent_posterior(intent, batch, belief)
        previous = {name: batch.new_zeros((len(batch), 1), dtype=belief.dtype) for name in heads}
        suffixes = intent.sample_continuations(batch, max(sampled_horizons), num_samples=draws, generator=rng)
        sampled = checkpoint_posteriors(intent, belief, suffixes, sampled_horizons)
        for k in HORIZONS:
            exact = k in enumerations
            if exact:
                endings = enumerations[k].expand(len(batch), -1, -1)
                posterior = next(checkpoint_posteriors(intent, belief, endings, {k}, exact=True))
            else:
                posterior = next(sampled)
            for name, head in heads.items():
                try:
                    scores, previous[name] = head_scores(posterior, head, prefix_posterior, previous[name])
                    scores.update(check_scores(scores, exact=exact))
                except ValueError as error:
                    raise ValueError(f"{case.name}, {name}, k={k}, prefix batch {start}: {error}") from error
                columns = {
                    key: values.tolist() if values is not None else [None] * len(batch)
                    for key, values in scores.items()
                }
                for index, values in enumerate(zip(*columns.values()), start):
                    rows.append({
                        "case": case.name, "source": sources[index], "prefix_id": index, "head": name, "k": k,
                        "method": "enumerated" if exact else "sampled",
                        "continuations": posterior.intent.shape[1],
                        **dict(zip(columns, values)),
                    })
    return rows


def summarize_metric(rows: list[dict], key: str) -> dict:
    if rows[0][key] is None:
        return {key: None, f"{key}_ci95_low": None, f"{key}_ci95_high": None, f"{key}_mc_se": None}
    strata = defaultdict(list)
    for row in rows:
        strata[row["source"]].append(row[key])
    count = len(rows)
    mean = fmean(row[key] for row in rows)
    # Each source has a fixed allocation. Prefix variation includes inner Monte Carlo noise.
    prefix_se = sqrt(sum(len(values) * variance(values) for values in strata.values() if len(values) > 1)) / count
    mc_se = sqrt(sum(row[f"{key}_mc_se"] ** 2 for row in rows)) / count
    halfwidth = NORMAL_95 * max(prefix_se, mc_se)
    return {key: mean, f"{key}_ci95_low": mean - halfwidth, f"{key}_ci95_high": mean + halfwidth,
            f"{key}_mc_se": mc_se}


def group_scores(rows: list[dict]) -> dict[tuple[str, int], list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["head"], row["k"]].append(row)
    return groups


def summarize(groups: dict[tuple[str, int], list[dict]]) -> list[dict]:
    summary = []
    for (head, k), rows in groups.items():
        spec = fmean(row["specification"] for row in rows)
        metrics = {}
        for key in ("gap", "gain", "gain_kl", "upper_excess", "gain_change", "endpoint_floor"):
            metrics.update(summarize_metric(rows, key))
        summary.append({
            "case": rows[0]["case"], "head": head, "k": k, "method": rows[0]["method"],
            "prefixes": len(rows), "continuations": rows[0]["continuations"],
            "specification": spec, "residual": fmean(row["residual"] for row in rows),
            "fraction_recovered": metrics["gain"] / spec if spec > TOLERANCE else None,
            "prefix_bound_flags": sum(row["bound_flag"] for row in rows),
            "prefix_decrease_flags": sum(row["decrease_flag"] for row in rows),
            **metrics,
        })
    return summary


def compare_mess3(anchored, static) -> list[dict]:
    comparison = []
    for (head, k), first in anchored.items():
        second = static[head, k]
        paired = []
        for left, right in zip(first, second, strict=True):
            if (left["source"], left["prefix_id"]) != (right["source"], right["prefix_id"]):
                raise ValueError("Mess3 comparison prefixes are not aligned")
            row = {"source": left["source"]}
            for key in ("gain", "gap"):
                row[key] = left[key] - right[key]
                # Prefixes are paired. Conditional draws use independent streams on each side.
                row[f"{key}_mc_se"] = sqrt(left[f"{key}_mc_se"] ** 2 + right[f"{key}_mc_se"] ** 2)
            paired.append(row)
        result = {"head": head, "k": k, "prefixes": len(paired), "contrast": "anchored_minus_static"}
        for key in ("gain", "gap"):
            result.update(summarize_metric(paired, key))
        comparison.append(result)
    return comparison


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(config_root: Path, output: Path) -> None:
    base_cases, pair = load_cases(config_root)
    output.mkdir(parents=True)
    per_prefix = output / "per_prefix"
    per_prefix.mkdir()
    manifest = {
        "horizons": HORIZONS, "seed": SEED, "prefixes_per_case": PREFIXES, "rollouts": DRAWS,
        "batch_size": BATCH_SIZE, "dtype": "float64", "device": "cpu", "torch": str(torch.__version__),
        "threads": torch.get_num_threads(), "exact_enumeration_limit": EXACT_LIMIT,
        "cases": {case.name: {"prefix_length": case.prefix_length, "intent": case.config}
                  for case in [*base_cases, *pair]},
        "mess3_prefixes": {case.name: PREFIXES // 2 for case in pair},
        "prefix_flags": "Exact checks fail on a violation; sampled flags are nominal 95% pointwise diagnostics.",
        "confidence_intervals": "Nominal 95% normal intervals, stratified by prefix source.",
        "endpoint_floor": "For anchors reached by k, this and the finite gap bracket the asymptotic gap.",
    }
    (output / "config.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = []
    for case in base_cases:
        intent = case.build()
        prefixes = sample_prefixes(case, intent, PREFIXES)
        rows = evaluate_case(case, intent, prefixes, [case.name] * len(prefixes))
        write_csv(per_prefix / f"{case.name}.csv", rows)
        summary.extend(summarize(group_scores(rows)))
        print(f"Finished {case.name}", flush=True)

    intents = [case.build() for case in pair]
    shared = torch.cat([sample_prefixes(case, intent, PREFIXES // 2) for case, intent in zip(pair, intents)])
    sources = [case.name for case in pair for _ in range(PREFIXES // 2)]
    groups = []
    for case, intent in zip(pair, intents):
        rows = evaluate_case(case, intent, shared, sources)
        write_csv(per_prefix / f"{case.name}.csv", rows)
        groups.append(group_scores(rows))
        summary.extend(summarize(groups[-1]))
        print(f"Finished {case.name}", flush=True)
    write_csv(output / "mess3_comparison.csv", compare_mess3(*groups))
    write_csv(output / "summary.csv", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=Path("cfg"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for convergence artifacts")
    args = parser.parse_args()
    run(args.config_root, args.output)


if __name__ == "__main__":
    main()
