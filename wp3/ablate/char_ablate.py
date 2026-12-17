
"""Ablasi cue untuk char n-gram LR (R1.5 lanjutan). Varian string: FULL (url penuh), NORM (tanpa skema/www/slash akhir), HOST (hanya host tanpa www), PATHQ (path+query saja)."""
import sys, os, json, time, warnings
sys.path.insert(0, "wp3")
import numpy as np, pandas as pd
from lib_final import best_threshold, stratified_sample
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import HashingVectorizer
warnings.filterwarnings("ignore")
df = pd.read_pickle("work/corpus.pkl")
S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
HV = HashingVectorizer(analyzer="char", ngram_range=(2, 4), n_features=2**18, alternate_sign=False, norm="l2")
nm = df["norm"].astype(str)
TXT = {"FULL": df["url"].astype(str), "NORM": nm,
       "HOST": nm.str.split("/", n=1).str[0],
       "PATHQ": nm.str.split("/", n=1).str[1].fillna("")}
N_T = {"PDD": 8766, "PHI": 30000, "DEP": 30000}
mf1 = lambda y, p, t: f1_score(y, (p >= t).astype(int), average="macro")
rows = []
for T in ["PDD", "PHI", "DEP"]:
    others = [s for s in sorted(df.src.unique()) if s != T]
    for seed in range(5):
        sp = S[(S.target == T) & (S.seed == seed)]
        ev = df.loc[sp[sp.part == "EVAL"].idx.values]; ref = df.loc[sp[sp.part == "REF"].idx.values]
        ts = {a: stratified_sample(df[df.src == a], N_T[T], seed) for a in others}; ts["REF"] = stratified_sample(ref, N_T[T], seed)
        for tn, s in ts.items():
            ys, gs = s.y.values, s.regdom.values
            splits = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(s, ys, gs))
            for vn, txt in TXT.items():
                t0 = time.time()
                Xs = HV.transform(txt.loc[s.index].values); Xe = HV.transform(txt.loc[ev.index].values)
                best = (None, -1, None)
                for C in [0.3, 1, 3, 10]:
                    oof = np.zeros(len(ys))
                    for tr, te in splits:
                        oof[te] = LogisticRegression(solver="liblinear", max_iter=300, C=C).fit(Xs[tr], ys[tr]).predict_proba(Xs[te])[:, 1]
                    sc = f1_score(ys, (oof >= .5).astype(int), average="macro")
                    if sc > best[1]: best = (C, sc, oof)
                C, sc, oof = best
                p = LogisticRegression(solver="liblinear", max_iter=300, C=C).fit(Xs, ys).predict_proba(Xe)[:, 1]
                y = ev.y.values; t_o = best_threshold(y, p); t_s = best_threshold(ys, oof)
                rows.append(dict(target=T, seed=seed, train=tn, variant=vn, inner=sc, F_def=mf1(y, p, .5), F_src=mf1(y, p, t_s), F_orc=mf1(y, p, t_o), auc=roc_auc_score(y, p)))
        print("done", T, seed, flush=True)
        pd.DataFrame(rows).to_csv("wp3/ablate/rows_char_ablate.csv", index=False)
print("DONE", flush=True)
