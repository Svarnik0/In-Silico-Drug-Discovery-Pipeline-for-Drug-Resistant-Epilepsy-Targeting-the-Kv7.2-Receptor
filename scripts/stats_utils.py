"""Statistics helpers shared by the HTS pipeline and the ChEMBL-track scripts.

Moved here verbatim from bias_checks.py (cluster_bootstrap, auc_ci, paired_ci, fold_ranks, make_model) and
evaluate_hts.py (weighted_ef). The old scripts re-import these names, so nothing that imported them breaks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import roc_auc

SEED = 2026


def weighted_ef(y, s, w, fraction):
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(w[order])
    top = order[: int(np.searchsorted(cum, fraction * cum[-1])) + 1]
    return float((w[top] * y[top]).sum() / (w * y).sum() / (w[top].sum() / w.sum()))


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="liblinear", max_iter=5000, random_state=SEED))


def fold_ranks(df, scores, groups, restrict_index=None):
    """Within-fold percentile ranks among compounds of the given groups (for pooling across separately trained models)."""
    sel = df[df.group.isin(groups) & scores.notna()]
    if restrict_index is not None:
        sel = sel.loc[sel.index.intersection(restrict_index)]
    parts = [pd.Series(rankdata(scores.loc[p.index]) / len(p), index=p.index) for _, p in sel.groupby("fold")]
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def cluster_bootstrap(y, clusters, stat_fn, n_boot, rng):
    codes, _ = pd.factorize(clusters)
    rows = [np.where(codes == k)[0] for k in range(codes.max() + 1)]
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        if y[idx].sum() < 2 or (1 - y[idx]).sum() < 2:
            continue
        values.append(stat_fn(idx))
    return np.array(values)


def auc_ci(y, s, clusters, n_boot, rng):
    values = cluster_bootstrap(y, clusters, lambda i: roc_auc(y[i], s[i]), n_boot, rng)
    if len(values) < 50:
        return roc_auc(y, s), (np.nan, np.nan), np.nan
    return roc_auc(y, s), (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))), float(values.std())


def paired_ci(y, s1, s2, clusters, n_boot, rng):
    values = cluster_bootstrap(y, clusters, lambda i: roc_auc(y[i], s1[i]) - roc_auc(y[i], s2[i]), n_boot, rng)
    obs = roc_auc(y, s1) - roc_auc(y, s2)
    if len(values) < 50:
        return obs, (np.nan, np.nan)
    return float(obs), (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
