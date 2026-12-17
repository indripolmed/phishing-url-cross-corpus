
"""WP6/WP7: baseline tambahan (R1.11, R2.2) dan sensitivitas tuning/pengelompokan (R1.12, R1.13). Protokol split sama dengan WP3."""
import sys, os, json, time, warnings
sys.path.insert(0, "wp3")
import numpy as np, pandas as pd
import lib_final
from lib_final import tune, build, best_threshold, stratified_sample
from sklearn.model_selection import StratifiedGroupKFold, ParameterSampler
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import HashingVectorizer
warnings.filterwarnings("ignore")
OUT = "wp3/wp6"; os.makedirs(OUT, exist_ok=True)
HAVE_XGB = True
try:
    from xgboost import XGBClassifier
except Exception:
    HAVE_XGB = False
df = pd.read_pickle("work/corpus.pkl")
S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
RAW = [c for c in df.columns if c.startswith("r_") or c.startswith("s_")]
N_T = {"PDD": 8766, "PHI": 30000, "DEP": 30000}
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
HV = HashingVectorizer(analyzer="char", ngram_range=(2, 4), n_features=2**18, alternate_sign=False, norm="l2")

def gen_tune(make, space, X, y, g, seed, K=8, proba=None):
    """Random search (K configs), CV 3-fold domain-grouped; selection by macro-F1 at 0.5 of OOF probs."""
    splits = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, y, g))
    cands = list(ParameterSampler(space, n_iter=min(K, int(np.prod([len(v) for v in space.values()]))), random_state=seed)) if space else [{}]
    best = (None, -1, None)
    for p in cands:
        oof = np.zeros(len(y))
        for tr, te in splits:
            m = make(p).fit(X[tr], y[tr]); oof[te] = proba(m, X[te])
        sc = f1_score(y, (oof >= .5).astype(int), average="macro")
        if sc > best[1]: best = (p, sc, oof)
    return best

pp = lambda m, X: m.predict_proba(X)[:, 1]
svm_p = lambda m, X: sig(m.decision_function(X))
BASE = {
  "NB":  (lambda p: GaussianNB(), {}, pp),
  "DT":  (lambda p: DecisionTreeClassifier(random_state=0, **p), {"max_depth": [3, 5, 8, 12, 20, None], "min_samples_leaf": [1, 5, 20, 50]}, pp),
  "SVM": (lambda p: make_pipeline(StandardScaler(), LinearSVC(dual=False, max_iter=3000, **p)), {"C": [0.01, 0.1, 1, 10]}, svm_p),
}
if HAVE_XGB:
    BASE["XGB"] = (lambda p: XGBClassifier(n_jobs=2, verbosity=0, random_state=0, tree_method="hist", **p),
                   {"n_estimators": [200, 400], "max_depth": [3, 6, 9], "learning_rate": [0.03, 0.1], "subsample": [0.7, 1.0], "colsample_bytree": [0.6, 1.0]}, pp)

for T in ["PDD", "PHI", "DEP"]:
    others = [s for s in sorted(df.src.unique()) if s != T]
    for seed in range(5):
        fn = f"{OUT}/wp6_{T}_seed{seed}.npz"
        if os.path.exists(fn): continue
        sp = S[(S.target == T) & (S.seed == seed)]
        ev = df.loc[sp[sp.part == "EVAL"].idx.values]; ref = df.loc[sp[sp.part == "REF"].idx.values]
        ts = {a: stratified_sample(df[df.src == a], N_T[T], seed) for a in others}; ts["REF"] = stratified_sample(ref, N_T[T], seed)
        store, meta = {}, []
        Xev_char = None
        for tn, s in ts.items():
            ys, gs = s.y.values, s.regdom.values
            Xs = s[RAW].values.astype(float); Xe = ev[RAW].values.astype(float)
            def rec(view, model, p, sc, oof, pe, t0):
                key = f"{tn}|{view}|{model}"
                store["pe|" + key] = pe.astype(np.float32)
                meta.append(dict(target=T, seed=seed, train=tn, view=view, model=model, inner_macro_f1=float(sc), t_src=float(best_threshold(ys, oof)),
                                 params=json.dumps(p, default=str), n_train=len(s), secs=time.time() - t0))
                print(f"{T} s{seed} {tn:4s} {view:8s} {model:8s} inner={sc:.4f} {time.time()-t0:5.1f}s", flush=True)
            for name, (make, space, proba) in BASE.items():
                t0 = time.time(); p, sc, oof = gen_tune(make, space, Xs, ys, gs, seed, 8, proba)
                m = make(p).fit(Xs, ys); rec("RAW", name, p, sc, oof, proba(m, Xe), t0)
            # char n-gram hashing + LR
            t0 = time.time()
            Xc = HV.transform(s.url.values); Xec = HV.transform(ev.url.values)
            p, sc, oof = gen_tune(lambda q: LogisticRegression(solver="liblinear", max_iter=300, **q), {"C": [0.3, 1, 3, 10]}, Xc, ys, gs, seed, 4, pp)
            m = LogisticRegression(solver="liblinear", max_iter=300, **p).fit(Xc, ys); rec("CHAR", "LR", p, sc, oof, pp(m, Xec), t0)
            # sensitivitas LightGBM RAW: anggaran tuning (K=2, 32; seed 0-2) dan CV tanpa pengelompokan (seed 0-4)
            variants = [("RAW_ungrouped", 8, False)] + ([("RAW_K2", 2, True), ("RAW_K32", 32, True)] if seed < 3 else [])
            for vn, K, grp in variants:
                t0 = time.time(); lib_final.K_BUDGET = K
                p, sc, oof = tune("LightGBM", Xs, ys, gs, grouped=grp, seed=seed); lib_final.K_BUDGET = 8
                m = build("LightGBM", p, seed).fit(Xs, ys); rec(vn, "LightGBM", p, sc, oof, pp(m, Xe), t0)
        store["meta"] = np.array(json.dumps(meta)); np.savez_compressed(fn, **store); print("SAVED", fn, flush=True)
print("DONE", flush=True)
