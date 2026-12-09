"""Tie-aware detection metrics and paired, stratified Hard-ID intervals."""

from math import ceil

import torch

OOD_PREVALENCE = .50
DETECTION_METRICS = ("auroc", "auprc", "fpr95")


def hard_indices(risk):
    """Return the highest-risk quintile, breaking ties by episode order."""
    order = torch.argsort(risk, descending=True, stable=True)
    return order[:ceil(len(risk) / 5)]


def _curve(id_scores, ood_scores, id_counts, ood_counts):
    all_scores = torch.cat((id_scores, ood_scores))
    if not all_scores.isfinite().all() or not len(id_scores) or not len(ood_scores):
        raise ValueError("detection metrics require finite scores and both cohorts")
    values, ranks = all_scores.unique(sorted=True, return_inverse=True)
    id_ranks, ood_ranks = (len(values) - 1 - ranks).split((len(id_scores), len(ood_scores)))

    def cumulative(counts, ranks):
        grouped = counts.new_zeros((len(counts), len(values)))
        grouped.scatter_add_(1, ranks.expand_as(counts), counts)
        return torch.nn.functional.pad(grouped.cumsum(1) / counts.sum(1, keepdim=True), (1, 0))

    return cumulative(id_counts, id_ranks), cumulative(ood_counts, ood_ranks)


def _metrics(id_scores, ood_scores, id_counts, ood_counts):
    fpr, tpr = _curve(id_scores, ood_scores, id_counts, ood_counts)
    auroc = torch.trapezoid(tpr, fpr, dim=-1)
    tp = OOD_PREVALENCE * tpr[:, 1:]
    fp = (1 - OOD_PREVALENCE) * fpr[:, 1:]
    precision = tp / (tp + fp).clamp_min(torch.finfo(tp.dtype).tiny)
    auprc = (tpr.diff(dim=1) * precision).sum(dim=1)
    threshold = (tpr >= .95).long().argmax(dim=1, keepdim=True)
    return torch.stack((auroc, auprc, fpr.gather(1, threshold)[:, 0]), dim=-1)


def binary_metrics(id_scores, ood_scores):
    id_counts = torch.ones((1, len(id_scores)), dtype=torch.float64)
    ood_counts = torch.ones((1, len(ood_scores)), dtype=torch.float64)
    return dict(zip(DETECTION_METRICS, _metrics(id_scores, ood_scores, id_counts, ood_counts)[0].tolist()))


def _bootstrap_counts(n, replicates, rng):
    draws = torch.randint(n, (replicates, n), generator=rng)
    counts = torch.zeros(draws.shape, dtype=torch.float64)
    return counts.scatter_add_(1, draws, torch.ones_like(counts))


def paired_intervals(id_bald, id_entropy, ood_bald, ood_entropy, hard, rng, replicates):
    """Compute BALD minus predictive entropy with paired draws in each stratum."""
    remaining = torch.ones(len(id_bald), dtype=torch.bool)
    remaining[hard] = False
    other = remaining.nonzero(as_tuple=True)[0]
    id_order = torch.cat((hard, other))
    differences = []
    for start in range(0, replicates, 64):
        count = min(64, replicates - start)
        hard_counts = _bootstrap_counts(len(hard), count, rng)
        other_counts = _bootstrap_counts(len(other), count, rng)
        id_counts = torch.cat((hard_counts, other_counts), dim=1)
        ood_counts = _bootstrap_counts(len(ood_bald), count, rng)
        statistics = []
        for id_scores, ood_scores in ((id_bald, ood_bald), (id_entropy, ood_entropy)):
            full = _metrics(id_scores[id_order], ood_scores, id_counts, ood_counts)
            hard_metrics = _metrics(id_scores[hard], ood_scores, hard_counts, ood_counts)
            statistics.append(torch.stack((full[:, 0] - hard_metrics[:, 0], hard_metrics[:, 2]), dim=-1))
        differences.append(statistics[0] - statistics[1])
    limits = torch.cat(differences).quantile(torch.tensor([.025, .975], dtype=torch.float64), dim=0)
    return {"degradation_lower": float(limits[0, 0]), "degradation_upper": float(limits[1, 0]),
            "fpr95_lower": float(limits[0, 1]), "fpr95_upper": float(limits[1, 1])}
