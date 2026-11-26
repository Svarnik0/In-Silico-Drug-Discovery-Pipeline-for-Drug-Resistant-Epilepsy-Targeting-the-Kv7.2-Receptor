"""Small, dependency-light metrics shared by the baseline and (later) docking evaluations."""
from __future__ import annotations

import numpy as np
from scipy import stats


def roc_auc(y, s):
    """ROC-AUC via ranks (ties get average ranks). y: bool/0-1 labels, s: scores, higher = more active-like."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def enrichment_factor(y, s, fraction=0.01):
    """EF at the given fraction of the ranked list: (hit rate in the top fraction) / (hit rate overall)."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    if y.sum() == 0:
        return float("nan")
    n = len(y)
    k = max(1, int(np.ceil(fraction * n)))
    top = np.argsort(-s, kind="stable")[:k]
    return float((y[top].sum() / k) / (y.sum() / n))


def bootstrap_ci(y, s, metric, n_boot=2000, seed=0, alpha=0.05):
    """Stratified bootstrap CI: actives and inactives are resampled separately."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        values.append(metric(y[idx], s[idx]))
    lo, hi = np.nanpercentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def permutation_p(y, s, metric=roc_auc, n_perm=2000, seed=0):
    """One-sided label-shuffle p-value for metric(y, s) being this high by chance."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=bool)
    observed = metric(y, s)
    null = np.array([metric(rng.permutation(y), s) for _ in range(n_perm)])
    return float((1 + np.sum(null >= observed)) / (n_perm + 1))


def paired_bootstrap_diff(y, s1, s2, metric=roc_auc, n_boot=2000, seed=0, alpha=0.05):
    """Paired, stratified bootstrap of metric(y, s1) - metric(y, s2) on the SAME resampled compounds.
    Returns (observed difference, (lo, hi), fraction of resamples with difference <= 0)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=bool)
    s1, s2 = np.asarray(s1, dtype=float), np.asarray(s2, dtype=float)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs.append(metric(y[idx], s1[idx]) - metric(y[idx], s2[idx]))
    diffs = np.array(diffs)
    lo, hi = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y, s1) - metric(y, s2)), (float(lo), float(hi)), float(np.mean(diffs <= 0))