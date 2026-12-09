"""Aggregate the per-prefix artifacts from Experiment 6."""

from collections import defaultdict

import torch

from ..selection import reporting
from ..selection.predictors import spearman
from ..selection.storage import save_json
from .data import random_stream
from .ensemble import load_artifact
from .ood_metrics import OOD_PREVALENCE, binary_metrics, hard_indices, paired_intervals

FULL = "full"
HARD_SPEC = "hard_specification"
HARD_RESIDUAL = "hard_residual"


def _analyze(suite, condition, model, size, artifacts, shifts, detectors):
    case = condition.case
    control = condition.control
    variants = suite.frozen["variants"][condition.shift_key]
    sizes = suite.member_sizes(case.name, model, size)
    base = artifacts["id"]
    risk = "residual" if control == "residual" else "specification"
    cohort = HARD_RESIDUAL if control == "residual" else HARD_SPEC
    hard = hard_indices(base[risk])
    results, contrasts = [], []
    for shift in shifts:
        shifted = artifacts[shift]
        variant = variants[shift]
        for comparison, members in sizes.items():
            ids = {**base["scores"][members], "oracle_llr": base["llr"][shift]}
            oods = {**shifted["scores"][members], "oracle_llr": shifted["llr"][shift]}
            keys = {
                "process": case.name, "track": case.config["type"],
                "family": "mess3" if "mess3" in case.name else "gaussian",
                "prefix_length": case.prefix_length, "lookahead": case.lookahead, "control": control,
                "architecture": model, "train_size": size, "comparison": comparison, "members": members,
                "shift": shift, "distance": variant["distance"]["mean"],
                "calibration_target_met": variant.get("target_met"), "ood_prevalence": OOD_PREVALENCE,
            }
            full_metrics, hard_metrics = {}, {}
            for detector in detectors:
                id_scores, ood_scores = ids[detector], oods[detector]
                full_metrics[detector] = binary_metrics(id_scores, ood_scores)
                hard_metrics[detector] = binary_metrics(id_scores[hard], ood_scores)
                drop = full_metrics[detector]["auroc"] - hard_metrics[detector]["auroc"]
                for label, stats, selected in (
                    (FULL, full_metrics, id_scores), (cohort, hard_metrics, id_scores[hard]),
                ):
                    results.append({
                        **keys, "cohort": label, "detector": detector, "mean_id_score": float(selected.mean()),
                        "mean_ood_score": float(ood_scores.mean()), "id_prefixes": len(selected),
                        "ood_prefixes": len(ood_scores), **stats[detector],
                        "auroc_degradation": drop if label != FULL else None,
                    })

            rng = random_stream(suite.source.seed,
                                f"exp6:bootstrap:{condition.key}:{model}:{size}:{shift}")
            intervals = paired_intervals(
                ids["bald"], ids["total_entropy"], oods["bald"], oods["total_entropy"],
                hard, rng, suite.bootstraps,
            )
            contrasts.append({
                **keys, "cohort": cohort,
                "degradation_bald_minus_entropy":
                    (full_metrics["bald"]["auroc"] - hard_metrics["bald"]["auroc"])
                    - (full_metrics["total_entropy"]["auroc"] - hard_metrics["total_entropy"]["auroc"]),
                "fpr95_bald_minus_entropy": hard_metrics["bald"]["fpr95"] - hard_metrics["total_entropy"]["fpr95"],
                **intervals,
            })
    return results, contrasts


def _group(rows, keys, index):
    groups = defaultdict(dict)
    for row in rows:
        groups[tuple(row[key] for key in keys)][row[index]] = row
    return groups


def _severity_reports(root, rows):
    keys = ("process", "control", "prefix_length", "architecture", "train_size", "comparison", "cohort")
    groups = _group([row for row in rows if row["detector"] == "bald"], keys, "shift")
    distance, severity = [], []
    plots = defaultdict(dict)
    for identity, group in groups.items():
        constants = dict(zip(keys, identity))
        ordered = sorted(group.values(), key=lambda row: row["distance"])
        x = torch.tensor([row["distance"] for row in ordered], dtype=torch.float64)
        y = torch.tensor([row["mean_ood_score"] for row in ordered], dtype=torch.float64)
        distance.append({**constants, "spearman_bald_distance": spearman(x, y), "shifts": len(ordered)})
        for kind in ("dynamics", "emissions"):
            near, far = group[f"{kind}-near"], group[f"{kind}-far"]
            severity.append({**constants, "shift_type": kind,
                             "far_minus_near_auroc": far["auroc"] - near["auroc"],
                             "far_minus_near_bald": far["mean_ood_score"] - near["mean_ood_score"]})
        if constants["cohort"] == FULL:
            process, control, t, model, size, comparison, _ = identity
            label = f"{model}, N={size}, {comparison}"
            plots[process, control, t][label] = list(zip(x.tolist(), y.tolist()))
    reporting.write_table(root / "distance_correlations.csv", distance)
    reporting.write_table(root / "severity.csv", severity)
    for (process, control, t), series in plots.items():
        reporting.line_plot(root / "figures" / f"bald-distance-{process}-{control}-t{t}.svg",
                            f"Disagreement and divergence for {process}, {control}, t={t}",
                            "Prefix divergence (nats per observation)", "Mean OOD BALD (nats)", series,
                            continuous_x=True)


def _architecture_reports(root, rows):
    keys = ("process", "track", "family", "control", "prefix_length", "train_size", "comparison",
            "cohort", "detector", "shift")
    calibrated = [row for row in rows if row["shift"].endswith("-calibrated")]
    groups = _group(calibrated, keys, "architecture")
    gaps = []
    for identity, pair in groups.items():
        transformer, lstm = pair["transformer"], pair["lstm"]
        gaps.append({**dict(zip(keys, identity)), "distance": transformer["distance"],
                     "target_met": transformer["calibration_target_met"],
                     "transformer_members": transformer["members"], "lstm_members": lstm["members"],
                     "transformer_auroc": transformer["auroc"], "lstm_auroc": lstm["auroc"],
                     "transformer_minus_lstm_auroc": transformer["auroc"] - lstm["auroc"]})
    interactions = []
    for identity, pair in _group(gaps, keys[:-1], "shift").items():
        dynamics, emissions = pair["dynamics-calibrated"], pair["emissions-calibrated"]
        target_met = dynamics["target_met"] and emissions["target_met"]
        dynamics_gap, emissions_gap = (row["transformer_minus_lstm_auroc"] for row in (dynamics, emissions))
        interactions.append({
            **dict(zip(keys[:-1], identity)), "dynamics_distance": dynamics["distance"],
            "emissions_distance": emissions["distance"], "dynamics_gap": dynamics_gap,
            "emissions_gap": emissions_gap, "calibration_target_met": target_met,
            "interaction": dynamics_gap - emissions_gap if target_met else None,
        })
    reporting.write_table(root / "architecture_gaps.csv", gaps)
    reporting.write_table(root / "architecture_interactions.csv", interactions)
    track_interactions = []
    track_keys = keys[1:-1]
    for identity, group in _group(interactions, track_keys, "process").items():
        eligible = [row["interaction"] for row in group.values() if row["calibration_target_met"]]
        track_interactions.append({
            **dict(zip(track_keys, identity)), "calibrated_cases": len(eligible), "cases": len(group),
            "mean_interaction": sum(eligible) / len(eligible) if eligible else None,
        })
    reporting.write_table(root / "architecture_interactions_by_track.csv", track_interactions)

    # Combine already-matched Mess3 main runs and the t=32 Gaussian runs for the within-family comparison.
    track_keys = ("family", "train_size", "architecture", "comparison", "cohort", "detector", "shift")
    track_rows = defaultdict(list)
    for row in rows:
        if row["prefix_length"] == 32 and row["control"] != "residual":
            track_rows[tuple(row[key] for key in track_keys)].append(row)
    matched = []
    for identity, group in track_rows.items():
        anchored = [row["auroc"] for row in group if row["track"] == "anchored"]
        static = [row["auroc"] for row in group if row["track"] == "static"]
        if anchored and static:
            anchored_mean, static_mean = sum(anchored) / len(anchored), sum(static) / len(static)
            matched.append({**dict(zip(track_keys, identity)), "anchored_auroc": anchored_mean,
                            "static_auroc": static_mean, "anchored_minus_static_auroc": anchored_mean - static_mean,
                            "anchored_cases": len(anchored), "static_cases": len(static)})
    reporting.write_table(root / "matched_tracks.csv", matched)


def summarize(suite, cells, shifts, detectors):
    cells = list(cells)
    missing = [
        suite.score_path(condition, model, n, shift)
        for condition, model, n in cells for shift in ("id", *shifts)
        if not suite.score_path(condition, model, n, shift).is_file()
    ]
    if missing:
        raise ValueError(f"Experiment 6 still needs {len(missing)} score artifacts, including {missing[0]}")
    variants = suite.frozen["variants"]
    distances = [
        {"scenario": scenario, "shift": shift, **record["distance"], "weight": record.get("weight"),
         "target_met": record.get("target_met"), "near_far_separated": record.get("near_far_separated")}
        for scenario, group in variants.items() for shift, record in group.items()
    ]
    results, contrasts = [], []
    for condition, model, n in cells:
        artifacts = {
            shift: load_artifact(suite.score_path(condition, model, n, shift),
                                 suite.score_identity(condition, model, n, shift))
            for shift in ("id", *shifts)
        }
        rows, comparisons = _analyze(suite, condition, model, n, artifacts, shifts, detectors)
        results.extend(rows)
        contrasts.extend(comparisons)
    reporting.write_table(suite.root / "calibration.csv", distances)
    reporting.write_table(suite.root / "metrics.csv", results)
    reporting.write_table(suite.root / "hard_id_contrasts.csv", contrasts)
    _severity_reports(suite.root, results)
    _architecture_reports(suite.root, results)
    save_json(suite.root / "summary.json", {
        "identity": suite.identity, "variant_identity": suite.frozen["variant_identity"],
        "experiment5_identity": suite.source.identity(), "detector_rows": len(results),
        "hard_id_contrasts": len(contrasts), "ood_prevalence": OOD_PREVALENCE,
        "calibrations_outside_tolerance": sum(row["target_met"] is False for row in distances),
        "near_far_interval_overlaps": sum(row["shift"].endswith("-near") and row["near_far_separated"] is False
                                         for row in distances),
    })
