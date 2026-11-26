"""
Default scoring recipe adopted in E72 (bagging, described as VARIANCE REDUCTION, not as an accuracy gain): the 8-model bootstrap bag of C2.
Each member = the frozen C2 recipe (fit() of transfer_chembl_test, parameters from reports/hts_final_candidate.json) fitted on a stratified bootstrap of the dev HTS set (seed SEED + 700 + i); the bag score = mean raw logit of the members.
Usage:  from bagged_c2 import fit_bag, bag_logit
        models = fit_bag(X, y, par)          # X = C2 feature matrix of the dev set
        s = bag_logit(models, X_new)         # higher = more opener-like
"""
from __future__ import annotations

import numpy as np

from transfer_chembl_test import SEED, fit

N_BAG = 8


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_bag(X, y, par, n=N_BAG):
    models = []
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for i in range(n):
        r = np.random.default_rng(SEED + 700 + i)
        bi = np.r_[r.choice(pos, len(pos)), r.choice(neg, len(neg))]
        models.append(fit(X[bi], y[bi], par))
    return models


def bag_logit(models, X):
    return np.mean([_logit(m.predict_proba(X)[:, 1]) for m in models], axis=0)
