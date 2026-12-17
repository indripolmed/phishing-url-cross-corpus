"""Shared components for the final protocol."""
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterSampler, StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score, recall_score
from lightgbm import LGBMClassifier

K_BUDGET = int(__import__("os").environ.get("K_BUDGET", 8))  # equal inner-search budget for every model
INNER_FOLDS = 3

def views(df):
    return {
        "RAW": [c for c in df.columns if c.startswith("r_") or c.startswith("s_")],
        "NORM": [c for c in df.columns if c.startswith("n_")],
        "HOST": [c for c in df.columns if c.startswith("h_")],
    }

SPACES = {
    "LR": {"C": list(np.logspace(-3, 2, 11)), "class_weight": [None, "balanced"]},
    "RF": {"max_depth": [None, 20, 40], "min_samples_leaf": [1, 2, 5, 10],
           "max_features": ["sqrt", 0.3, 0.5], "class_weight": [None, "balanced_subsample"]},
    "LightGBM": {"n_estimators": [200, 400, 800], "learning_rate": [0.03, 0.05, 0.1],
                 "num_leaves": [15, 31, 63, 127], "min_child_samples": [10, 20, 50],
                 "colsample_bytree": [0.6, 0.8, 1.0], "subsample": [0.7, 0.9, 1.0], "reg_lambda": [0.0, 1.0, 5.0]},
}

def build(name, params, seed):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, random_state=seed, **params))
    if name == "RF":
        return RandomForestClassifier(n_estimators=150, n_jobs=2, random_state=seed, **params)
    return LGBMClassifier(subsample_freq=1, verbose=-1, n_jobs=2, random_state=seed, **params)

def inner_cv(grouped, seed):
    return (StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=seed) if grouped
            else StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed))

def tune(name, X, y, g, grouped, seed):
    """Equal-budget random search; returns best params, best inner score, inner OOF probs of best config."""
    splits = list(inner_cv(grouped, seed).split(X, y, g))
    cands = list(ParameterSampler(SPACES[name], n_iter=K_BUDGET, random_state=seed))
    best, best_s, best_oof = None, -1, None
    for p in cands:
        oof = np.zeros(len(y))
        for tr, te in splits:
            oof[te] = build(name, p, seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        s = f1_score(y, (oof >= 0.5).astype(int), average="macro")
        if s > best_s:
            best, best_s, best_oof = p, s, oof
    return best, best_s, best_oof

def metrics(y, prob, t=0.5):
    p = (prob >= t).astype(int)
    return dict(macro_f1=f1_score(y, p, average="macro"), auc=roc_auc_score(y, prob),
                phish_recall=recall_score(y, p, pos_label=1, zero_division=0),
                legit_fpr=1 - recall_score(y, p, pos_label=0, zero_division=0))

def best_threshold(y, prob):
    """Macro-F1-optimal threshold searched over score quantiles (not a fixed 0.01..0.99 grid),
    so saturated probabilities (e.g. all > 0.99) can still be split. Vectorized via sorted counts."""
    y = np.asarray(y); prob = np.asarray(prob, dtype=float)
    cands = np.unique(np.concatenate([np.quantile(prob, np.linspace(0, 1, 801)), [0.5]]))
    pos = np.sort(prob[y == 1]); neg = np.sort(prob[y == 0])
    P, N = len(pos), len(neg)
    tp = P - np.searchsorted(pos, cands, side="left")   # positives with prob >= t
    fp = N - np.searchsorted(neg, cands, side="left")
    fn = P - tp; tn = N - fp
    f1p = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1n = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    return float(cands[int(np.argmax((f1p + f1n) / 2))])

def cluster_boot_f1(y, prob, groups, n=1000, seed=0, t=0.5):
    """Cluster (registered-domain) bootstrap of macro-F1 using per-cluster confusion counts."""
    p = (prob >= t).astype(int)
    codes, gi = np.unique(groups, return_inverse=True)
    G = len(codes)
    tp = np.bincount(gi, (y == 1) & (p == 1), G); tn = np.bincount(gi, (y == 0) & (p == 0), G)
    fp = np.bincount(gi, (y == 0) & (p == 1), G); fn = np.bincount(gi, (y == 1) & (p == 0), G)
    rng = np.random.default_rng(seed); out = np.empty(n)
    for b in range(n):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        TP, TN, FP, FN = (w * tp).sum(), (w * tn).sum(), (w * fp).sum(), (w * fn).sum()
        f1p = 2 * TP / max(2 * TP + FP + FN, 1); f1n = 2 * TN / max(2 * TN + FN + FP, 1)
        out[b] = (f1p + f1n) / 2
    return out

def stratified_sample(d, n, seed):
    if len(d) <= n:
        return d.copy()
    frac = n / len(d)
    return pd.concat([d[d.y == k].sample(int(round(frac * (d.y == k).sum())), random_state=seed) for k in (0, 1)])
