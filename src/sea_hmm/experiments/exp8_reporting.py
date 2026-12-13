"""Validation-calibrated phase diagrams and checkpoint comparisons."""

import csv
import io
from collections import defaultdict

import torch

from ..selection.predictors import spearman
from ..selection.reporting import line_plot, write_table
from ..selection.storage import atomic, save_json
from .ensemble import load_artifact
from .exp8 import HORIZONS, SPLITS

ESTIMATORS = ("single", "l1", "l2")


def threshold(bald, violations):
    """Largest observed cutoff with <=5% violations, including the entire final tie."""
    values, order = bald.sort()
    ends = torch.cat((values[:-1] != values[1:], values.new_ones(1, dtype=torch.bool)))
    valid = ends & (20 * violations[order].long().cumsum(0) <= torch.arange(1, len(values) + 1))
    return float(values[valid][-1]) if valid.any() else None


def statistics(row, estimator, mask):
    err = (row[estimator] - row["oracle_gain"])[mask]
    matched = (row[estimator] - row["oracle_matched"])[mask]
    violations = (row[estimator] > row["specification"] + 0.001)[mask]

    def mean(tensor):
        return float(tensor.double().mean()) if len(tensor) else None

    return dict(count=len(err), coverage=len(err) / len(mask), violation_rate=mean(violations),
                mean_estimate=mean(row[estimator][mask]), mean_oracle_gain=mean(row["oracle_gain"][mask]),
                mae=mean(err.abs()), bias=mean(err), matched_mae=mean(matched.abs()), matched_bias=mean(matched),
                specification_mae=mean((row[estimator] - row["specification"])[mask].abs()),
                mean_bald=mean(row["bald"][mask]), member_kl=mean(row["member_kl"][mask]),
                ensemble_kl=mean(row["ensemble_kl"][mask]))


def correlations(x, y):
    if x.min() == x.max() or y.min() == y.max():
        return dict(pearson=None, spearman=None, undefined=True)
    a, b = x - x.mean(), y - y.mean()
    denominator = a.norm() * b.norm()
    return dict(pearson=float(a @ b / denominator) if denominator else None,
                spearman=spearman(x, y), undefined=not bool(denominator))


def order_comparisons(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["variant"] != "best":
            key = (r["process"], r["model"], r["k"], r["estimator"])
            groups[key].setdefault(r["variant"], {})[r["split"]] = r
    result = []
    for (process, model, k, estimator), epochs in groups.items():
        selected = next((e for e in sorted(epochs) if epochs[e]["validation"]["violation_rate"] <= .05), None)
        base = dict(process=process, model=model, k=k, estimator=estimator, selected_epoch=selected)
        if selected is None:
            result.append(dict(base, status="no_qualifying_epoch"))
            continue
        current = epochs[selected]["test"]
        base.update(optimizer_steps=current["steps"], test_mae=current["mae"],
                    test_violation_rate=current["violation_rate"])
        if selected == min(epochs):
            result.append(dict(base, status="first_epoch_qualifies"))
        for e in sorted(epoch for epoch in epochs if epoch < selected):
            earlier = epochs[e]["test"]
            result.append(dict(base, status="later_epoch_qualifies", earlier_epoch=e,
                               additional_steps=current["steps"] - earlier["steps"],
                               test_mae_change=current["mae"] - earlier["mae"],
                               test_violation_change=current["violation_rate"] - earlier["violation_rate"]))
    return result


def scored_rows(suite, settings, fingerprints):
    for cell, variant in settings:
        artifact = load_artifact(*suite.artifact(cell, f"scores-{variant}"))
        group = dict(process=cell.process, model=cell.model, size=cell.size, variant=variant)
        steps = sum(m["optimizer_steps"] for m in artifact["provenance"])
        for split in SPLITS:
            if artifact["fingerprints"][split] != fingerprints[cell.process, split]:
                raise ValueError(f"score fingerprint mismatch for {group} {split}")
            for k in HORIZONS:
                row = artifact["splits"][split][k]
                expected = getattr(suite.training, f"{split}_size")
                if not torch.equal(row["prefix_id"], torch.arange(expected)):
                    raise ValueError(f"incomplete or misordered score for {group} {split} {k}")
                yield dict(group, split=split, k=k, steps=steps), row, artifact["splits"]["validation"][k]


def write_prefixes(binary, rows):
    # Stream the production table so memory stays bounded by one score artifact.
    stream = io.TextIOWrapper(binary, encoding="utf-8", newline="", write_through=True)
    writer = csv.writer(stream)
    try:
        for i, (key, row, _) in enumerate(rows):
            if i == 0:
                writer.writerow([*key, *row])
            values = zip(*(t.tolist() for t in row.values()), strict=True)
            writer.writerows((*key.values(), *scores) for scores in values)
    finally:
        stream.detach()


def estimator_rows(key, row, validation):
    bald = row["bald"]
    cuts = torch.quantile(validation["bald"], bald.new_tensor([1/3, 2/3]))
    bins = torch.bucketize(bald, cuts)
    all_rows = torch.ones_like(bald, dtype=torch.bool)
    for estimator in ESTIMATORS:
        label = dict(key, estimator=estimator)
        violations = validation[estimator] > validation["specification"] + .001
        cutoff = threshold(validation["bald"], violations)
        mask = bald <= cutoff if cutoff is not None else ~all_rows
        full = dict(label, **statistics(row, estimator, all_rows))
        accepted = dict(label, threshold=cutoff, **statistics(row, estimator, mask))
        phases = [dict(label, regime=regime, lower_tercile=float(cuts[0]), upper_tercile=float(cuts[1]),
                       **statistics(row, estimator, bins == i))
                  for i, regime in enumerate(("low", "intermediate", "high"))]
        yield full, accepted, phases


def plot_phases(root, phases):
    figures = defaultdict(lambda: defaultdict(list))
    for row in phases:
        if row["split"] == "test" and row["count"]:
            for metric in ("violation_rate", "mae"):
                group = tuple(row[key] for key in ("process", "model", "size", "variant", "k"))
                figures[(*group, metric)][row["estimator"]].append((row["mean_bald"], row[metric]))
    for (p, m, n, v, k, metric), series in figures.items():
        name = f"{p}-{m}-n{n}-{v}-k{k}-{metric}"
        line_plot(root / "figures" / f"{name}.svg", f"{p}, {m}, N={n}, checkpoint {v}, k={k}",
                  "Mean direct-prefix BALD in validation-defined tercile (nats)",
                  "Test gain MAE (nats)" if metric == "mae" else "Test bound-violation rate", series, continuous_x=True)
    return len(figures)


def summarize(suite):
    suite.verify_ready()
    settings = [(cell, variant) for cell in suite.cells() for variant in suite.variants(cell)]
    provenance = []
    for cell, variant in settings:
        path, identity = suite.artifact(cell, f"scores-{variant}")
        if not path.is_file():
            raise ValueError(f"missing Experiment 8 score {path}")
        members = load_artifact(path, identity)["provenance"]
        provenance.extend(dict(process=cell.process, model=cell.model, size=cell.size, variant=variant, **m)
                          for m in members)
    summaries, calibrated, phases, correlations_table, oracle_rows = [], [], [], [], []
    epoch_means = defaultdict(list)
    fingerprints = {}
    for process in suite.cases:
        for split in SPLITS:
            cache = load_artifact(*suite.cache(process, split))
            fingerprints[process, split] = [cache["prefix_digest"], cache["draw_digest"]]
            for k in HORIZONS:
                gain, se, matched = cache["oracle"][k].unbind(1)
                oracle_rows.append(dict(process=process, split=split, k=k, specification=float(cache["specification"].mean()),
                                        oracle_gain=float(gain.mean()), matched_gain=float(matched.mean()),
                                        mean_gain_mc_se=float(se.norm()) / len(se),
                                        prefix_se=float(gain.std()) / len(se)**.5,
                                        rms_prefix_mc_se=float(se.square().mean().sqrt())))
    atomic(suite.root / "per_prefix.csv", lambda stream: write_prefixes(stream, scored_rows(suite, settings, fingerprints)))
    for key, row, validation in scored_rows(suite, settings, fingerprints):
        bald, gap = row["bald"], row["gap"]
        mean_bald, mean_gap = float(bald.mean()), float(gap.mean())
        correlations_table.append(dict(key, scope="across_prefixes", mean_gap=mean_gap,
                                       mean_bald=mean_bald, **correlations(bald, gap)))
        if key["variant"] != "best":
            epoch_means[key["process"], key["model"], key["split"], key["k"]].append((mean_bald, mean_gap))
        for full, accepted, bins in estimator_rows(key, row, validation):
            summaries.append(full)
            calibrated.append(accepted)
            phases.extend(bins)
    for (process, model, split, k), pairs in epoch_means.items():
        x, y = torch.tensor(pairs, dtype=torch.float64).T
        correlations_table.append(dict(process=process, model=model, size=suite.training.sizes[-1],
                                       split=split, k=k, scope="across_checkpoint_means", **correlations(x, y)))
    comparisons = order_comparisons(summaries)
    for name, rows in (("metrics", summaries), ("thresholds", calibrated), ("phase", phases),
                       ("correlations", correlations_table), ("order", comparisons), ("members", provenance),
                       ("oracle", oracle_rows)):
        write_table(suite.root / f"{name}.csv", rows)
    figure_count = plot_phases(suite.root, phases)
    save_json(suite.root / "report.json", dict(identity=suite.identity, weight_settings=len(settings),
                                               split_horizon_evaluations=len(summaries) // len(ESTIMATORS),
                                               estimator_rows=len(summaries), phase_figures=figure_count))
