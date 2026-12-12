"""Reports for the exact invariances, learned controls, and paired first moves."""

import csv
from dataclasses import asdict
from html import escape
from io import TextIOWrapper
from math import sqrt

import torch

from ..selection.decisions import bootstrap_interval
from ..selection.storage import atomic, save_json
from .data import random_stream
from .exp7_scores import TOLERANCE, check_close
from .sea import entropy

RISKS = ("residual", "specification", "member_kl")
ERROR_TERMS = (
    ("residual", "residual_estimate", "residual"),
    ("specification", "specification_estimate", "specification"),
    ("epistemic", "bald", "member_kl"),
    ("residual_vs_finite", "residual_estimate", "oracle_effective_residual"),
    ("specification_vs_finite", "specification_estimate", "oracle_gain"),
    ("specification_vs_matched", "specification_estimate", "oracle_gain_matched"),
    ("residual_horizon_gap", "oracle_effective_residual", "residual"),
    ("specification_horizon_gap", "oracle_gain", "specification"),
    ("rollout_epistemic", "rollout_bald", "member_kl"),
    ("epistemic_vs_ensemble", "bald", "ensemble_kl"),
)


def write_csv(path, rows, *, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))

    def write(binary):
        stream = TextIOWrapper(binary, encoding="utf-8", newline="", write_through=True)
        try:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
        finally:
            stream.detach()

    atomic(path, write)


def summarize_scores(scores):
    means = {key: float(values.mean()) for key, values in scores.items() if not key.endswith("_mc_se")}
    means["risk_identity_max_error"] = float(scores["risk_identity_error"].max())
    for name in ("oracle_gain", "oracle_effective_residual"):
        errors = scores[f"{name}_mc_se"]
        means[f"{name}_mean_mc_se"] = float(errors.square().sum().sqrt()) / len(errors)
        means[f"{name}_rms_prefix_mc_se"] = float(errors.square().mean().sqrt())
        means[f"{name}_prefix_se"] = float(scores[name].std(unbiased=True)) / sqrt(len(errors))
    absolute_errors = {}
    for name, estimator, truth in ERROR_TERMS:
        error = scores[estimator] - scores[truth]
        means[f"{name}_bias"] = float(error.mean())
        means[f"{name}_mae"] = float(error.abs().mean())
        absolute_errors[name] = error.abs()
    return means, torch.stack([absolute_errors[name] for name in ("residual", "specification", "epistemic")], dim=1)


def sensitivity(rows):
    groups = sorted({(row["process"], row["model"], row["split"]) for row in rows})
    result = []
    for process, model, split in groups:
        selected = [row for row in rows if (row["process"], row["model"], row["split"]) == (process, model, split)]
        base = [row for row in selected if row["control"] == "base"]
        baseline = max(base, key=lambda row: row["size"])
        sweeps = (
            ("residual", [row for row in selected if row["control"] == "residual"]),
            ("specification", [baseline, *(row for row in selected if row["control"] == "specification")]),
            ("member_kl", base),
        )
        for target, sweep in sweeps:
            spans = {component: max(row[component] for row in sweep) - min(row[component] for row in sweep)
                     for component in RISKS}
            intended = spans[target]
            for component, span in spans.items():
                ratio = span / intended if intended > TOLERANCE else None
                result.append({
                    "process": process, "model": model, "split": split, "sweep": target,
                    "measured_component": component, "span_nats": span, "intended_span_nats": intended,
                    "ratio": ratio,
                    "isolated": ratio < 0.05 if ratio is not None and target != component else None,
                })

    return result


def isolation_svg(path, rows, profile):
    labels = {"residual": "Residual", "specification": "Specification", "member_kl": "Member excess"}
    groups = sorted({(row["process"], row["model"]) for row in rows if row["split"] == "test"})
    width, panel_height = 590, 211
    height = 75 + panel_height * len(groups)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="system-ui, sans-serif" font-size="14" fill="#182539">',
        f'<text x="20" y="26" font-size="20" font-weight="bold">Learned control sensitivity · {profile}</text>',
        '<text x="20" y="49">Rows measure risk spans. Columns show the intervention.</text>',
    ]
    for index, (process, model) in enumerate(groups):
        top = 78 + index * panel_height
        title = f"{process.replace('_', ' ').capitalize()} · {model.upper()}"
        lines.append(f'<text x="20" y="{top}" font-weight="bold">{escape(title)}</text>')
        lookup = {(row["measured_component"], row["sweep"]): row for row in rows
                  if (row["process"], row["model"], row["split"]) == (process, model, "test")}
        for column, control in enumerate(RISKS):
            left = 162 + 134 * column
            lines.append(f'<text x="{left + 63}" y="{top + 30}" text-anchor="middle">{labels[control]}</text>')
        for index_row, component in enumerate(RISKS):
            y = top + 40 + index_row * 34
            lines.append(f'<text x="20" y="{y + 20}">{labels[component]}</text>')
            for column, control in enumerate(RISKS):
                row = lookup[component, control]
                left = 162 + 134 * column
                ratio = row["ratio"]
                if ratio is None:
                    color, value = "#e9edf2", f'{row["span_nats"]:.2g} nats'
                elif component == control:
                    color, value = "#d6e4f5", f"{ratio:.3f}"
                else:
                    color = "#c9eade" if row["isolated"] else "#fadbc2"
                    value = f"{ratio:.3g}"
                lines.extend([
                    f'<rect x="{left}" y="{y}" width="126" height="29" rx="3" fill="{color}"/>',
                    f'<text x="{left + 63}" y="{y + 20}" text-anchor="middle">{value}</text>',
                ])
    lines.append(f'<text x="20" y="{height - 15}">Green ratios are below 0.05. A zero intended span shows raw nats.</text>')
    lines.append("</g></svg>")
    atomic(path, lambda stream: stream.write(("\n".join(lines) + "\n").encode()))


def comparison(suite, runs):
    low, high = suite.settings.training.sizes[0], suite.high
    short, long = suite.settings.horizons[0], suite.settings.horizons[-1]
    comparison_rows, paths, grid = [], [], []
    for (process, model), conditions in sorted(runs.items()):
        baseline, _ = conditions[low, short]
        data_first, _ = conditions[high, short]
        suffix_first, _ = conditions[low, long]
        difference = (suffix_first - data_first).mean(dim=1)
        lo, hi = bootstrap_interval(difference, len(difference), suite.settings.bootstraps,
                                    random_stream(suite.seed, f"exp7:priority:{process}:{model}"))
        winner = ("increase_training_data" if lo > 0 else
                  "increase_suffix_length" if hi < 0 else "no_clear_winner")
        if winner != "no_clear_winner" and max(float((baseline - data_first).mean()),
                                               float((baseline - suffix_first).mean())) <= 0:
            winner = "neither_move_reduced_mean_mae"
        group = {"process": process, "model": model, "profile": suite.profile}
        for move, endpoint in (("increase_training_data", (high, short)), ("increase_suffix_length", (low, long))):
            errors, row = conditions[endpoint]
            gains = (baseline - errors).mean(dim=0).tolist()
            comparison_rows.append({
                **group, "move": move, "baseline_n": low, "baseline_k": short, "n": endpoint[0], "k": endpoint[1],
                **dict(zip(("residual_mae_reduction", "specification_mae_reduction", "epistemic_mae_reduction"), gains)),
                "mean_mae_reduction": sum(gains) / 3, "data_minus_suffix_reduction": float(difference.mean()),
                "ci95_low": lo, "ci95_high": hi, "priority": winner,
                "training_seconds": row["training_run_seconds"], "optimizer_steps": row["training_run_optimizer_steps"],
                "test_inference_seconds": row["inference_seconds"], "predictor_token_positions": row["predictor_token_positions"],
            })

        for (n, k), (errors, row) in sorted(conditions.items()):
            grid.append({
                **group, "n": n, "k": k, "residual_mae": row["residual_mae"],
                "specification_mae": row["specification_mae"], "epistemic_mae": row["epistemic_mae"],
                "mean_mae": float(errors.mean()), "mean_mae_reduction_from_baseline": float((baseline - errors).mean()),
                "training_seconds": row["training_run_seconds"], "optimizer_steps": row["training_run_optimizer_steps"],
                "test_inference_seconds": row["inference_seconds"], "predictor_token_positions": row["predictor_token_positions"],
            })

        for order, first in (("training_then_suffix", (high, short)), ("suffix_then_training", (low, long))):
            previous = baseline
            for stage, endpoint in enumerate(((low, short), first, (high, long))):
                errors, row = conditions[endpoint]
                paths.append({
                    **group, "order": order, "stage": stage, "n": endpoint[0], "k": endpoint[1],
                    "mean_mae": float(errors.mean()), "stage_mean_mae_reduction": float((previous - errors).mean()),
                    "training_seconds": row["training_run_seconds"], "optimizer_steps": row["training_run_optimizer_steps"],
                    "test_inference_seconds": row["inference_seconds"],
                })
                previous = errors
    return comparison_rows, grid, paths


def summarize(suite, load, channels):
    summaries, factorized, pairing = [], [], []
    runs, references = {}, {}
    identifiers = ("process", "model", "size", "control", "value", "checkpoint", "split", "k")
    score_fields = (
        "bald", "total_entropy", "member_entropy", "ensemble_kl", "member_kl", "residual", "specification",
        "member_cross_entropy", "risk_identity_error", "specification_estimate", "residual_estimate",
        "rollout_bald", "oracle_gain", "oracle_gain_mc_se", "oracle_gain_matched", "oracle_effective_residual",
        "oracle_effective_residual_mc_se",
    )

    def prefix_rows():
        for cell in suite.cells():
            case = suite.cases[cell.process]
            for checkpoint, evaluation in load(cell)["evaluations"].items():
                training = evaluation["training"]
                for split in ("validation", "test"):
                    report = evaluation[split]
                    digests = (report["prefix_digest"], report["suffix_digest"])
                    for rho, errors in report["factorized"].items():
                        factorized.append({"process": cell.process, "model": cell.model, "split": split,
                                           "rho": rho, **errors})
                    for k, scores in report["scores"].items():
                        key = (cell.process, split)
                        if cell.control == "base" and key not in references:
                            references[key] = digests, scores["residual"], scores["specification"]
                        if cell.control in ("base", "residual"):
                            expected, residual, specification = references[key]
                            if digests != expected:
                                raise ValueError(f"mismatched evaluation prefixes or suffixes for {cell}, {split}")
                            expected_shift = 0.0
                            if cell.control == "residual":
                                expected_shift = entropy(residual.new_tensor((1 - cell.value, cell.value)))
                            pairing.append({
                                **asdict(cell), "checkpoint": checkpoint, "split": split, "k": k,
                                "prefix_digest": digests[0], "suffix_digest": digests[1],
                                "residual_shift_error": check_close(
                                    "paired residual control", scores["residual"] - residual, expected_shift
                                ),
                                "specification_invariance_error": check_close(
                                    "paired specification truth", scores["specification"], specification
                                ),
                            })
                        measured, errors = summarize_scores(scores)
                        point = {**asdict(cell), "checkpoint": checkpoint, "split": split, "k": k}
                        row = {
                            **point, **measured, "profile": suite.profile, "members": suite.settings.members,
                            "draws": suite.settings.training.draws, "prefixes": len(errors),
                            "channel_value": cell.value if cell.control == "specification" else channels[cell.process],
                            **training, "inference_seconds": report["inference_seconds"][k],
                            "predictor_token_positions": len(errors) * suite.settings.members
                            * (case.prefix_length + suite.settings.training.draws * (case.prefix_length + k)),
                        }
                        summaries.append(row)
                        if cell.control == "base" and checkpoint == "best" and split == "test":
                            runs.setdefault((cell.process, cell.model), {})[cell.size, k] = errors, row

                        columns = [scores[name].tolist() for name in score_fields]
                        for prefix_id, values in enumerate(zip(*columns, strict=True)):
                            yield {**point, "prefix_id": prefix_id, **dict(zip(score_fields, values, strict=True))}

    write_csv(suite.root / "per_prefix.csv", prefix_rows(), fields=(*identifiers, "prefix_id", *score_fields))
    main = [row for row in summaries if row["checkpoint"] == "best" and row["k"] == suite.settings.horizons[-1]]
    matrix = sensitivity(main)
    priority, grid, paths = comparison(suite, runs)
    for name, rows in (
        ("metrics", summaries), ("pairing_checks", pairing), ("factorized_checks", factorized), ("sensitivity", matrix),
        ("priority", priority), ("priority_grid", grid), ("priority_paths", paths),
    ):
        write_csv(suite.root / f"{name}.csv", rows)
    isolation_svg(suite.root / "sensitivity.svg", matrix, suite.profile)
    save_json(suite.root / "report.json", {
        "identity": suite.identity, "profile": suite.profile, "pipeline_check_only": suite.profile == "smoke",
        "points": len(summaries), "priority": priority,
        "priority_scope": "paired intervals over prefixes within each fitted benchmark-architecture cell",
    })
