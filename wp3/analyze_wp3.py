
"""Analisis WP2/WP3 dari probabilitas EVAL/CAL tersimpan."""
import sys, os, json, glob, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from lib_final import best_threshold
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
warnings.filterwarnings("ignore")
OUT = sys.argv[1]; REPS = 20
S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
EPS = 1e-6
def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
class Ev:
    def __init__(s, y, p):
        s.y, s.p = y, p; s.pos = np.sort(p[y == 1]); s.neg = np.sort(p[y == 0])
    def counts(s, t):
        tp = len(s.pos) - np.searchsorted(s.pos, t, "left"); fp = len(s.neg) - np.searchsorted(s.neg, t, "left")
        return tp, fp, len(s.pos) - tp, len(s.neg) - fp
    def macro(s, t):
        tp, fp, fn, tn = s.counts(t)
        return (2*tp/max(2*tp+fp+fn, 1) + 2*tn/max(2*tn+fn+fp, 1)) / 2
    def full(s, t):
        tp, fp, fn, tn = s.counts(t)
        d = np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        return dict(macro_f1=s.macro(t), phish_precision=tp/max(tp+fp, 1), phish_recall=tp/max(tp+fn, 1),
                    legit_fpr=fp/max(fp+tn, 1), mcc=(tp*tn-fp*fn)/d if d > 0 else 0.0, accuracy=(tp+tn)/len(s.y))
def sample_cal(ycal, n, rng):
    for _ in range(20):
        idx = rng.choice(len(ycal), size=min(n, len(ycal)), replace=False)
        if ycal[idx].sum() >= 2 and (1 - ycal[idx]).sum() >= 2: return idx
    return idx
def ece(y, p, bins=15):
    b = np.minimum((p * bins).astype(int), bins - 1); n = len(y)
    cnt = np.bincount(b, minlength=bins); sy = np.bincount(b, y, bins); sp = np.bincount(b, p, bins)
    m = cnt > 0; return float(np.sum(np.abs(sy[m] - sp[m])) / n)
def calib_metrics(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    lr = LogisticRegression(C=1e6, max_iter=500).fit(logit(p).reshape(-1, 1), y)
    return dict(brier=float(np.mean((p - y) ** 2)), nll=float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p))),
                ece=ece(y, p), cal_intercept=float(lr.intercept_[0]), cal_slope=float(lr.coef_[0, 0]))
rows_main, rows_curve, rows_cal = [], [], []
for fn in sorted(glob.glob(f"{OUT}/wp3_*_seed*.npz")):
    z = np.load(fn, allow_pickle=False); meta = pd.DataFrame(json.loads(str(z["meta"])))
    T, seed = meta.target.iloc[0], int(meta.seed.iloc[0])
    ye, yc = z["y_eval"].astype(int), z["y_cal"].astype(int)
    pool = len(S[(S.target == T) & (S.seed == seed)])
    keys = [(r.train, r.view, r.model) for r in meta.itertuples()]
    tsrc = {(r.train, r.view, r.model): r.t_src for r in meta.itertuples()}
    for tr, vn in sorted({(a, b) for a, b, _ in keys}):   # tambah ensemble rerata 3 model
        ms = [m for a, b, m in keys if a == tr and b == vn]
        z_pe = np.mean([z[f"pe|{tr}|{vn}|{m}"] for m in ms], 0); z_pc = np.mean([z[f"pc|{tr}|{vn}|{m}"] for m in ms], 0)
        keys.append((tr, vn, "Ens")); tsrc[(tr, vn, "Ens")] = np.nan
        z = dict(z.items()) if not isinstance(z, dict) else z
        z[f"pe|{tr}|{vn}|Ens"], z[f"pc|{tr}|{vn}|Ens"] = z_pe, z_pc
    for (tr, vn, m) in keys:
        pe, pc = z[f"pe|{tr}|{vn}|{m}"].astype(float), z[f"pc|{tr}|{vn}|{m}"].astype(float)
        E = Ev(ye, pe); base = dict(target=T, seed=seed, train=tr, view=vn, model=m)
        fpr, tpr, _ = roc_curve(ye, pe); tpr1 = float(np.interp(0.01, fpr, tpr))
        auc, prauc = roc_auc_score(ye, pe), average_precision_score(ye, pe)
        n1 = max(int(round(0.01 * pool)), 10)
        rng = np.random.default_rng(seed * 7919 + hash((tr, vn, m)) % 10007)
        t_cal1 = np.mean([best_threshold(yc[i], pc[i]) for i in [sample_cal(yc, n1, rng) for _ in range(REPS)]])
        ths = {"t0.5": 0.5, "t_source": tsrc[(tr, vn, m)], "t_cal1pct": t_cal1, "t_oracle": best_threshold(ye, pe)}
        for tn, tv in ths.items():
            if np.isnan(tv): continue
            rows_main.append(dict(**base, threshold=tn, t=tv, auc=auc, pr_auc=prauc, tpr_at_fpr1=tpr1, n_eval=len(ye), **E.full(tv)))
        for kind, sizes in [("abs", [25, 50, 100, 250, 500, 1000]), ("pct", [0.001, 0.005, 0.01, 0.02, 0.05])]:
            for sz in sizes:
                n = sz if kind == "abs" else max(int(round(sz * pool)), 10)
                n = min(n, len(yc))
                fs = []
                for _ in range(REPS):
                    i = sample_cal(yc, n, rng); fs.append(E.macro(best_threshold(yc[i], pc[i])))
                rows_curve.append(dict(**base, kind=kind, size=sz, n_cal=n, f1_mean=np.mean(fs), f1_sd=np.std(fs)))
        if m != "Ens" or True:
            rows_cal.append(dict(**base, method="none", n_cal=0, rep=0, **calib_metrics(ye, pe)))
            for n in [100, 1000, n1]:
                for rep in range(min(REPS, 10)):
                    i = sample_cal(yc, n, rng); xc = logit(pc[i]).reshape(-1, 1)
                    pl = LogisticRegression(C=1e6, max_iter=500).fit(xc, yc[i]).predict_proba(logit(pe).reshape(-1, 1))[:, 1]
                    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pc[i], yc[i]).predict(pe)
                    rows_cal.append(dict(**base, method="platt", n_cal=n, rep=rep, **calib_metrics(ye, pl)))
                    rows_cal.append(dict(**base, method="isotonic", n_cal=n, rep=rep, **calib_metrics(ye, iso)))
    print("analisis", fn, flush=True)
pd.DataFrame(rows_main).to_csv(f"{OUT}/rows_main.csv", index=False)
pd.DataFrame(rows_curve).to_csv(f"{OUT}/rows_curve.csv", index=False)
pd.DataFrame(rows_cal).to_csv(f"{OUT}/rows_calib.csv", index=False)
print("DONE")
