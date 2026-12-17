
import sys, os, json, glob
sys.path.insert(0, "wp3")
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from lib_final import best_threshold
df = pd.read_pickle("work/corpus.pkl")
S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
META = ["target","seed","train","view","t_src"]
def mf1(y, p, t): return f1_score(y, (p >= t).astype(int), average="macro")
def orc(y, p):
    t = best_threshold(y, p); return t, mf1(y, p, t)
def strata(ev):
    lb = pd.qcut(ev.r_len.rank(method="first"), 5, labels=False)
    return (ev.s_https.astype(int).astype(str) + "_" + ev.s_has_path.astype(int).astype(str) + "_" + lb.astype(str)).values
rng = np.random.default_rng(0)
def matched_idx(y, st, B=20):
    out = []
    for b in range(B):
        sel = []
        for k in np.unique(st):
            ix = np.where(st == k)[0]; i1 = ix[y[ix] == 1]; i0 = ix[y[ix] == 0]
            n = min(len(i1), len(i0))
            if n >= 5:
                sel += list(rng.choice(i1, n, replace=False)) + list(rng.choice(i0, n, replace=False))
        out.append(np.array(sel))
    return out
rows = []; mrows = []
for T in ["PDD", "PHI", "DEP"]:
    for seed in range(5):
        fa = f"wp3/ablate/ab_{T}_seed{seed}.npz"; fw = f"wp3/out/wp3_{T}_seed{seed}.npz"
        if not (os.path.exists(fa) and os.path.exists(fw)): continue
        sp = S[(S.target == T) & (S.seed == seed)]
        ev = df.loc[sp[sp.part == "EVAL"].idx.values]; y = ev.y.values
        st = strata(ev); mi = matched_idx(y, st)
        A = np.load(fa, allow_pickle=True); W = np.load(fw, allow_pickle=True)
        meta = pd.DataFrame(json.loads(str(A["meta"]))); mw = pd.DataFrame(json.loads(str(W["meta"])))
        probs = {}; tsrc = {}
        for _, r in meta.iterrows():
            k = f"{r['train']}|{r['view']}|LightGBM"; probs[(r["train"], r["view"])] = A["pe|" + k]; tsrc[(r["train"], r["view"])] = r["t_src"]
        for _, r in mw[(mw["model"] == "LightGBM") & (mw["view"] == "RAW")].iterrows():
            k = f"{r['train']}|RAW|LightGBM"; probs[(r["train"], "RAW")] = W["pe|" + k]; tsrc[(r["train"], "RAW")] = r["t_src"]
        for (tn, vn), p in probs.items():
            t_o, f_o = orc(y, p)
            rows.append(dict(target=T, seed=seed, train=tn, view=vn, F_def=mf1(y, p, .5), F_src=mf1(y, p, tsrc[(tn, vn)]), F_orc=f_o, t_orc=t_o))
            fd, fo, fs = [], [], []
            for ix in mi:
                if len(ix) < 50: continue
                yy, pp = y[ix], p[ix]
                fd.append(mf1(yy, pp, .5)); fs.append(mf1(yy, pp, tsrc[(tn, vn)])); fo.append(orc(yy, pp)[1])
            mrows.append(dict(target=T, seed=seed, train=tn, view=vn, n_matched=float(np.mean([len(i) for i in mi])), n_eval=len(y),
                              Fm_def=np.mean(fd) if fd else np.nan, Fm_src=np.mean(fs) if fs else np.nan, Fm_orc=np.mean(fo) if fo else np.nan))
        print("done", T, seed, flush=True)
pd.DataFrame(rows).to_csv("wp3/ablate/rows_ablate.csv", index=False)
pd.DataFrame(mrows).to_csv("wp3/ablate/rows_matched.csv", index=False)
print("ANALYSIS_DONE", flush=True)
