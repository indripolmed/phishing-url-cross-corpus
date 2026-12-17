
import sys, os, json, glob
sys.path.insert(0, "wp3")
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from lib_final import best_threshold
df = pd.read_pickle("work/corpus.pkl")
S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
def mf1(y, p, t): return f1_score(y, (p >= t).astype(int), average="macro")
rows, prev = [], []
PI = [0.01, 0.05, 0.10, 0.30, 0.50]
def wstats(y, pred, pi):
    P, N = (y == 1).sum(), (y == 0).sum(); w = np.where(y == 1, pi * len(y) / P, (1 - pi) * len(y) / N)
    tp = (w * ((pred == 1) & (y == 1))).sum(); fp = (w * ((pred == 1) & (y == 0))).sum()
    fn = (w * ((pred == 0) & (y == 1))).sum(); tn = (w * ((pred == 0) & (y == 0))).sum()
    pr = tp / max(tp + fp, 1e-12); rc = tp / max(tp + fn, 1e-12); f1p = 2 * pr * rc / max(pr + rc, 1e-12)
    pr0 = tn / max(tn + fn, 1e-12); rc0 = tn / max(tn + fp, 1e-12); f10 = 2 * pr0 * rc0 / max(pr0 + rc0, 1e-12)
    return pr, rc, fp / max(fp + tn, 1e-12), f1p, (f1p + f10) / 2
for T in ["PDD", "PHI", "DEP"]:
    for seed in range(5):
        f6 = f"wp3/wp6/wp6_{T}_seed{seed}.npz"; fw = f"wp3/out/wp3_{T}_seed{seed}.npz"
        if not (os.path.exists(f6) and os.path.exists(fw)): continue
        sp = S[(S.target == T) & (S.seed == seed)]; ev = df.loc[sp[sp.part == "EVAL"].idx.values]; y = ev.y.values
        A = np.load(f6, allow_pickle=True); W = np.load(fw, allow_pickle=True)
        m6 = pd.DataFrame(json.loads(str(A["meta"]))); mw = pd.DataFrame(json.loads(str(W["meta"])))
        items = []
        for _, r in m6.iterrows(): items.append((r["train"], r["view"], r["model"], A[f"pe|{r['train']}|{r['view']}|{r['model']}"], r["t_src"], r["inner_macro_f1"]))
        for _, r in mw[mw["view"] == "RAW"].iterrows(): items.append((r["train"], "RAW", r["model"], W[f"pe|{r['train']}|RAW|{r['model']}"], r["t_src"], r["inner_macro_f1"]))
        for tn, vn, mn, p, ts, inner in items:
            t_o = best_threshold(y, p)
            rows.append(dict(target=T, seed=seed, train=tn, view=vn, model=mn, inner=inner, F_def=mf1(y, p, .5), F_src=mf1(y, p, ts), F_orc=mf1(y, p, t_o), auc=roc_auc_score(y, p)))
            if vn == "RAW" and mn in ("LightGBM",):
                for pi in PI:
                    for tname, t in (("default", .5), ("src", ts), ("orc_native", t_o)):
                        pr, rc, fpr, f1p, mac = wstats(y, (p >= t).astype(int), pi)
                        prev.append(dict(target=T, seed=seed, train=tn, model=mn, pi=pi, thr=tname, precision=pr, recall=rc, legit_fpr=fpr, f1_phish=f1p, macro_f1=mac))
    print("done", T, flush=True)
R = pd.DataFrame(rows); R.to_csv("wp3/wp6/rows_wp6.csv", index=False)
pd.DataFrame(prev).to_csv("wp3/wp6/rows_prevalence.csv", index=False)
print("ANALYSIS_DONE", flush=True)
