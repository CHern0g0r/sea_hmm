"""Experiment 3: exact counterexamples to the clarification bound's assumptions."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import torch
from torch import Tensor

from ..config import _build_experiment, _read_yaml, _resolve_experiment
from ..data import AnchoredIntent
from ..experiments.data import Intent, observation_model
from ..experiments.sea import entropy
from . import reporting
from .convergence import TOLERANCE, checkpoint_posteriors, prefix_belief
from .oracle import combined, kl, posterior

LAMBDAS = tuple(step / 100 for step in range(101))
HORIZONS = (0, 1, 2, 4)
CROSSING_WIDTH = 1e-8
ROUNDOFF = 1e-14


def normalize(mass: Tensor) -> Tensor:
    total = mass.sum(dim=-1, keepdim=True)
    return mass / torch.where(total > 0, total, 1)


@dataclass(frozen=True)
class ExactJoint:
    prefixes: Tensor
    suffixes: Tensor
    mass: Tensor  # p(x, f, z), with suffixes in lexicographic order

    @property
    def prefix_mass(self) -> Tensor:
        return self.mass.sum(dim=(1, 2))

    def at_horizon(self, k: int) -> ExactJoint:
        horizon = self.suffixes.shape[1]
        if k == horizon:
            return self
        alphabet = int(self.suffixes.max()) + 1
        tails = alphabet ** (horizon - k)
        mass = self.mass.unflatten(1, (-1, tails)).sum(dim=2)
        return ExactJoint(self.prefixes, self.suffixes[::tails, :k], mass)


def enumerate_joint(intent: Intent, t: int, k: int, anchor: int | None = None) -> ExactJoint:
    """Retain absolute sequence masses for the window marginal and drop impossible prefixes."""
    alphabet = observation_model(intent).num_symbols
    if alphabet is None:
        raise ValueError("Experiment 3 requires discrete observations")
    prefixes = torch.tensor(list(product(range(alphabet), repeat=t)))
    suffixes = torch.tensor(list(product(range(alphabet), repeat=k)), dtype=torch.long)
    prefix_mass = intent.log_likelihood(prefixes).exp()
    prefixes = prefixes[prefix_mass > 0]
    prefix_mass = prefix_mass[prefix_mass > 0]
    extensions = suffixes.expand(len(prefixes), -1, -1)
    full = combined(prefixes, extensions).flatten(0, 1)
    full_mass = intent.log_likelihood(full).exp().reshape(extensions.shape[:2])
    torch.testing.assert_close(full_mass.sum(dim=1), prefix_mass, atol=TOLERANCE, rtol=0)
    torch.testing.assert_close(full_mass.sum(), full_mass.new_tensor(1), atol=TOLERANCE, rtol=0)

    if (isinstance(intent, AnchoredIntent) and intent.anchor == "prefix_end"
            and anchor == t - 1 - (intent.displacement or 0) and anchor >= t - 1):
        continuation = next(checkpoint_posteriors(intent, prefix_belief(intent, prefixes), extensions, {k}, exact=True))
        full_weights = continuation.weights * prefix_mass[:, None]
        torch.testing.assert_close(full_weights, full_mass, atol=TOLERANCE, rtol=0)
        mass = full_weights[..., None] * continuation.intent
    else:
        valid = full_mass.flatten() > 0
        anchors = None if anchor is None else torch.full((int(valid.sum()),), anchor)
        intent_probs = posterior(intent, full[valid], anchors)
        mass = full_mass.new_zeros((full_mass.numel(), intent_probs.shape[-1]))
        mass[valid] = full_mass.flatten()[valid, None] * intent_probs
        mass = mass.reshape(*full_mass.shape, -1)

    torch.testing.assert_close(mass.sum(dim=-1), full_mass, atol=TOLERANCE, rtol=0)
    return ExactJoint(prefixes, suffixes, mass)


def leakage_scores(conditional_joint: Tensor, head: Tensor, token_head: Tensor, mixing: float) -> dict[str, Tensor]:
    """Evaluate an exact label law on p(f,z | x), with g broadcast over x or f."""
    label_probs = (1 - mixing) * head + mixing * token_head.unsqueeze(-2)
    joint = conditional_joint.unsqueeze(-1) * label_probs
    p_z = conditional_joint.sum(dim=1)
    p_f = conditional_joint.sum(dim=-1)
    p_y_given_z = normalize(joint.sum(dim=1))
    p_y_given_f = normalize(joint.sum(dim=-2))
    p_y = joint.sum(dim=(1, 2))

    residual = (p_z * entropy(p_y_given_z)).sum(dim=-1)
    refined_residual = (conditional_joint * entropy(label_probs)).sum(dim=(1, 2))
    refined_entropy = (p_f * entropy(p_y_given_f)).sum(dim=-1)
    specification = entropy(p_y) - residual
    gain = (p_f * kl(p_y_given_f, p_y[:, None].log())).sum(dim=-1)
    return {
        "target_probs": p_y,
        "specification": specification,
        "gain": gain,
        "residual_information": residual - refined_residual,
        "remaining_specification": refined_entropy - refined_residual,
        "excess": gain - specification,
    }


def window_scores(joint: ExactJoint, head: Tensor) -> dict[str, Tensor]:
    """Group joint target mass by the retained window at its original time offset."""
    k = joint.suffixes.shape[1]
    windows = combined(joint.prefixes, joint.suffixes.expand(len(joint.prefixes), -1, -1))[..., k:]
    unique, window_ids = windows.flatten(0, 1).unique(dim=0, return_inverse=True)
    target_mass = joint.mass @ head
    window_mass = target_mass.new_zeros((len(unique), head.shape[1]))
    window_mass.index_add_(0, window_ids, target_mass.flatten(0, 1))

    p_y = normalize(target_mass.sum(dim=1))
    p_y_refined = normalize(target_mass)
    p_y_window = normalize(window_mass)[window_ids].reshape_as(target_mass)
    p_z = normalize(joint.mass.sum(dim=1))
    p_f = normalize(joint.mass.sum(dim=-1))
    specification = entropy(p_y) - p_z @ entropy(head)
    # Mask zero-mass paths before multiplying, including any undefined KL off support.
    valid = p_f > 0
    weights = p_f[valid]
    prefix_ids = valid.nonzero(as_tuple=True)[0]
    base_log = p_y.log()[prefix_ids]
    window_log = p_y_window[valid].log()

    def average(values: Tensor) -> Tensor:
        return weights.new_zeros(len(p_y)).index_add_(0, prefix_ids, weights * values)

    divergence = average(kl(p_y_window[valid], base_log))
    gain = average(kl(p_y_refined[valid], base_log))
    return {
        "specification": specification,
        "window_divergence": divergence,
        "prefix_aware_gain": gain,
        "forgetting_cost": average(kl(p_y_refined[valid], window_log)),
        "excess": divergence - specification,
        "prefix_aware_excess": gain - specification,
    }


def crossings(values: Sequence[float], evaluate: Callable[[float], float]) -> list[dict]:
    """Refine observed sign changes, including a crossing that lands on a grid point."""
    nonzero = [(mixing, value) for mixing, value in zip(LAMBDAS, values) if abs(value) > ROUNDOFF]
    results = []
    for (low, left), (high, right) in zip(nonzero, nonzero[1:]):
        if (left > 0) == (right > 0):
            continue
        direction = "upward" if right > 0 else "downward"
        while high - low > CROSSING_WIDTH:
            middle = (low + high) / 2
            value = evaluate(middle)
            if value == 0:
                low = high = middle
            elif (value > 0) == (left > 0):
                low = middle
            else:
                high = middle
        results.append({"status": "crossing", "direction": direction,
                        "lambda_low": low, "lambda_high": high, "lambda": (low + high) / 2})
    return results or [{"status": "no_crossing"}]


def _record(metadata: dict, joint: ExactJoint, scores: dict[str, Tensor], rows: list, summary: list) -> None:
    count = len(joint.prefixes)
    mass = joint.prefix_mass
    columns = {key: values.tolist() for key, values in scores.items()}
    for index, prefix in enumerate(joint.prefixes.tolist()):
        rows.append({**metadata, "prefix_id": index, "prefix": " ".join(map(str, prefix)),
                     "prefix_mass": float(mass[index]), **{key: values[index] for key, values in columns.items()}})
    excess = scores["excess"]
    violations = excess > TOLERANCE
    total = float(mass.sum())
    violating_mass = float(mass[violations].sum())
    severity = float(mass[violations] @ excess[violations]) / violating_mass if violating_mass else None
    summary.append({**metadata, "prefixes": count, "violation_rate": violating_mass / total,
                    "mean_violating_excess": severity,
                    **{key: float(mass @ values) / total for key, values in scores.items()}})


def _leakage_sweep(case: str, joint: ExactJoint, head: Tensor, rows: list, summary: list, roots: list) -> None:
    mass = joint.prefix_mass
    conditional = joint.mass / mass[:, None, None]
    copy = torch.eye(head.shape[1], dtype=head.dtype)[joint.suffixes[:, -1]][None]
    matched = conditional.sum(dim=-1) @ copy.squeeze(0)
    matched = matched[:, None]
    clean = leakage_scores(conditional, head, copy, 0)["specification"]
    metadata = {"case": case, "t": joint.prefixes.shape[1], "k": joint.suffixes.shape[1]}
    for law, future_head in (("future_copy", copy), ("matched_control", matched)):
        excess_grid = []
        for mixing in LAMBDAS:
            scores = leakage_scores(conditional, head, future_head, mixing)
            target_probs = scores.pop("target_probs")
            expected = (1 - mixing) * (conditional.sum(dim=1) @ head) + mixing * matched.squeeze(1)
            torch.testing.assert_close(target_probs, expected, atol=TOLERANCE, rtol=0)
            torch.testing.assert_close(scores["excess"], scores["residual_information"] - scores["remaining_specification"],
                                       atol=TOLERANCE, rtol=0)
            if law == "matched_control" or mixing == 0:
                torch.testing.assert_close(scores["residual_information"], torch.zeros_like(clean), atol=TOLERANCE, rtol=0)
                if (scores["excess"] > TOLERANCE).any():
                    raise ValueError(f"{case}: {law} violates the bound at lambda={mixing}")
            excess_grid.append(scores["excess"])
            _record({**metadata, "law": law, "lambda": mixing}, joint,
                    {**scores, "clean_specification": clean, "excess_vs_clean": scores["gain"] - clean}, rows, summary)

        grid = torch.stack(excess_grid)
        prefix_weights = mass / mass.sum()

        def mean_excess(mixing: float) -> float:
            return float(prefix_weights @ leakage_scores(conditional, head, future_head, mixing)["excess"])

        root_meta = {**metadata, "law": law}
        roots.extend({**root_meta, "scope": "weighted_mean", **root}
                     for root in crossings((grid @ prefix_weights).tolist(), mean_excess))
        for index, prefix in enumerate(joint.prefixes.tolist()):
            one = slice(index, index + 1)
            one_head = future_head if law == "future_copy" else future_head[one]

            def prefix_excess(mixing: float) -> float:
                return float(leakage_scores(conditional[one], head, one_head, mixing)["excess"].item())

            roots.extend({**root_meta, "scope": "prefix", "prefix_id": index, "prefix": " ".join(map(str, prefix)),
                          "prefix_mass": float(mass[index]), **root}
                         for root in crossings(grid[:, index].tolist(), prefix_excess))


def _window_sweep(case: str, joint: ExactJoint, head: Tensor, horizons: Sequence[int], anchor: int | None,
                  rows: list, summary: list) -> None:
    for k in horizons:
        view = joint.at_horizon(k)
        scores = window_scores(view, head)
        if (scores["prefix_aware_excess"] > TOLERANCE).any():
            raise ValueError(f"{case}: prefix-aware control violates the bound at k={k}")
        if k == 0:
            for metric in ("window_divergence", "prefix_aware_gain", "forgetting_cost"):
                torch.testing.assert_close(scores[metric], torch.zeros_like(view.prefix_mass), atol=TOLERANCE, rtol=0)
        _record({"case": case, "t": view.prefixes.shape[1], "k": k, "anchor_zero_based": anchor},
                view, scores, rows, summary)


def _binary_config(leaky: bool) -> dict:
    prefix = ([1, 0], [1, 0] if leaky else [0, 1])
    suffix = [0.5, 0.5] if leaky else [1, 0]
    return {
        "type": "static", "prior": [0.5, 0.5], "target_probs": [[0.9, 0.1], [0.1, 0.9]],
        "components": [{"type": "discrete", "num_states": 2, "initial_probs": [1, 0],
                        "transition_probs": [[0, 1], [0, 1]], "emissions": [row, suffix]} for row in prefix],
    }


def _write_figures(output: Path, leakage: list[dict], window: list[dict]) -> None:
    mess3 = {law: [row for row in leakage if row["case"] == "mess3" and row["law"] == law]
             for law in ("future_copy", "matched_control")}
    copied, control = mess3.values()
    toy = [row for row in leakage if row["case"] == "binary" and row["law"] == "future_copy"]
    reporting.line_plot(output / "leakage-excess.svg", "Intent sufficiency", "Mixing weight λ", "Mean excess (nats)", {
        "Binary counterexample": [(row["lambda"], row["excess"]) for row in toy],
        "Mess3 future copy": [(row["lambda"], row["excess"]) for row in copied],
        "Mess3 copy vs. clean specification": [(row["lambda"], row["excess_vs_clean"]) for row in copied],
        "Mess3 matched control": [(row["lambda"], row["excess"]) for row in control],
        "Zero excess": [(0, 0), (1, 0)],
    }, continuous_x=True)
    reporting.line_plot(output / "leakage-mechanism.svg", "What the future reveals in Mess3", "Mixing weight λ", "Mean information (nats)", {
        "Residual information revealed": [(row["lambda"], row["residual_information"]) for row in copied],
        "Specification still unresolved": [(row["lambda"], row["remaining_specification"]) for row in copied],
    }, continuous_x=True)
    reporting.line_plot(output / "leakage-violation-rate.svg", "Mess3 prefixes above the bound", "Mixing weight λ", "Prefix probability", {
        "Future copy": [(row["lambda"], row["violation_rate"]) for row in copied],
        "Matched control": [(row["lambda"], row["violation_rate"]) for row in control],
    }, continuous_x=True)
    series = {"Zero excess": [(0, 0), (4, 0)]}
    for case, name in (("mess3_first_anchor", "First anchor"), ("mess3_future_anchor", "Future anchor")):
        selected = [row for row in window if row["case"] == case]
        series[f"{name}, window only"] = [(row["k"], row["excess"]) for row in selected]
        series[f"{name}, prefix-aware"] = [(row["k"], row["prefix_aware_excess"]) for row in selected]
    reporting.line_plot(output / "window-excess.svg", "Dropping prefix evidence in Mess3", "Tokens shifted (k)",
                        "Mean excess (nats)", series)


@torch.inference_mode()
def run(config_root: Path, output: Path) -> None:
    config_path = config_root / "process" / "base" / "anchored_mess3.yaml"
    config = _resolve_experiment(_read_yaml(config_path)["intent"], config_path.parent)
    leakage_fixture, window_fixture = _binary_config(True), _binary_config(False)
    kwargs = {"device": "cpu", "dtype": torch.float64}
    mess3 = _build_experiment(config, **kwargs)
    binary_leakage = _build_experiment(leakage_fixture, **kwargs)
    binary_window = _build_experiment(window_fixture, **kwargs)
    t, k = 4, 4
    future_anchor = t + 1
    future_joint = enumerate_joint(mess3, t, k, future_anchor)
    first_joint = enumerate_joint(mess3, t, k, 0)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "method": "full enumeration", "units": "nats", "device": "cpu", "dtype": "float64",
        "torch": str(torch.__version__), "threads": torch.get_num_threads(),
        "mess3_config": config, "mess3_t": t, "mess3_leakage_k": k, "window_horizons": HORIZONS,
        "mess3_anchors_zero_based": [0, future_anchor],
        "binary_leakage_config": leakage_fixture, "binary_window_config": window_fixture,
        "lambdas": LAMBDAS, "crossing_bracket_width": CROSSING_WIDTH,
        "crossing_grid_zero_tolerance": ROUNDOFF, "violation_tolerance_nats": TOLERANCE,
        "future_copy": "copy the last token of the future block into the label",
        "matched_control": "draw from that token's prefix-conditional marginal independently of z and the future block",
        "window": "retain the last t tokens of the t+k sequence and keep the original label anchor",
    }
    (output / "config.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    leakage_rows, leakage_summary, roots = [], [], []
    _leakage_sweep("binary", enumerate_joint(binary_leakage, 1, 1), binary_leakage.target_probs,
                   leakage_rows, leakage_summary, roots)
    _leakage_sweep("mess3", future_joint, mess3.target_probs, leakage_rows, leakage_summary, roots)

    window_rows, window_summary = [], []
    _window_sweep("binary", enumerate_joint(binary_window, 1, 1), binary_window.target_probs, (0, 1), None,
                  window_rows, window_summary)
    _window_sweep("mess3_first_anchor", first_joint, mess3.target_probs, HORIZONS, 0, window_rows, window_summary)
    _window_sweep("mess3_future_anchor", future_joint, mess3.target_probs, HORIZONS, future_anchor,
                  window_rows, window_summary)

    for path, rows in (("per_prefix/leakage.csv", leakage_rows), ("leakage-summary.csv", leakage_summary),
                       ("leakage-crossings.csv", roots), ("per_prefix/window.csv", window_rows),
                       ("window-summary.csv", window_summary)):
        reporting.write_table(output / path, rows)
    _write_figures(output, leakage_summary, window_summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=Path("cfg"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for experiment artifacts")
    args = parser.parse_args()
    torch.set_num_threads(1)  # Small enumerated tensors fit on one CPU thread.
    run(args.config_root, args.output)


if __name__ == "__main__":
    main()
