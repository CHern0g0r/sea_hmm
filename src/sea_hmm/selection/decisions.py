from math import sqrt
from statistics import mean, stdev

import torch

from ..experiments.data import random_stream


def operating_points(curves, sizes, specification):
    """Each curve maps a training size to mean validation KL across model seeds."""
    for i, (size, upper) in enumerate(zip(sizes, sizes[1:])):
        if all(curve[size] - curve[upper] < 0.10 * curve[size] for curve in curves):
            low = min(sizes[:i], key=lambda n: (abs(mean(c[n] for c in curves) - specification), n), default=None)
            return low, size
    return None, None


def bootstrap_interval(values, size, repeats, rng):
    draws = []
    for start in range(0, repeats, 64):
        sample = torch.randint(len(values), (min(64, repeats - start), size), generator=rng)
        draws.append(values[sample].mean(dim=1))
    return torch.quantile(torch.cat(draws), torch.tensor([0.025, 0.975], dtype=values.dtype)).tolist()


def split_intervals(kl, violation, profile, key):
    records = []
    for size in profile["split_sizes"]:
        record = {"size": size}
        for metric, values in (("kl", kl), ("violation", violation)):
            rng = random_stream(profile["seed"], f"{key}:{size}:bootstrap")
            lower, upper = bootstrap_interval(values.double(), size, profile["bootstraps"], rng)
            value = float(values.mean())
            record[metric] = {"mean": value, "lower": lower, "upper": upper, "half_width": (upper - lower) / 2}
        error = record["kl"]
        record["passes"] = error["half_width"] < 0.05 * error["mean"]
        records.append(record)
    return records


def one_standard_error(candidates):
    """Choose the smallest model in the best mean's one-standard-error interval."""
    lowest = min(candidates, key=lambda item: (mean(item["scores"]), item["id"]))
    scores = lowest["scores"]
    stderr = stdev(scores) / sqrt(len(scores)) if len(scores) > 1 else 0
    threshold = mean(scores) + stderr
    return min(
        (item for item in candidates if mean(item["scores"]) <= threshold),
        key=lambda item: (item["parameters"], item["config"]["model"]["layers"],
                          item["config"]["model"]["width"], mean(item["scores"]), item["id"]),
    )


def architecture_choice(metrics, latency, specification):
    failures = {}
    for arch, scores in metrics.items():
        failures[arch] = [
            key for key, passed in {
                "fidelity": scores["kl"] <= 0.05 * specification,
                "violation": scores["violation"] <= 0.02,
                "rank": scores["spearman"] is not None and scores["spearman"] >= 0.95,
                "length_consistency": abs(scores["prefix_kl"] - scores["clarified_kl"])
                / (scores["prefix_kl"] + 1e-6) <= 0.25,
            }.items() if not passed
        ]
    eligible = [arch for arch in metrics if not failures[arch]]
    if len(eligible) < 2:
        return next(iter(eligible), None), failures
    lstm, transformer = (metrics[arch]["kl"] for arch in ("lstm", "transformer"))
    if lstm <= 1.10 * transformer:
        return "lstm", failures
    if transformer < 0.85 * lstm:
        return "transformer", failures
    return min(eligible, key=lambda arch: (latency[arch], metrics[arch]["kl"], arch)), failures
