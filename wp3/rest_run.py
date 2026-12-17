
"""Analisis sisa: R2.4 obfuskasi, R1.13 pengelompokan alternatif, R1.16 identifikasi korpus sumber, R1.12 K=64."""
import sys, os, json, time, re, warnings
sys.path.insert(0, "wp3")
import numpy as np, pandas as pd
import lib_final
from lib_final import tune, build, best_threshold, stratified_sample
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from lightgbm import LGBMClassifier
import tldextract
warnings.filterwarnings("ignore")
OUT = "wp3/rest"; os.makedirs(OUT, exist_ok=True)
df = pd.read_pickle("work/corpus.pkl")
S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
mf1 = lambda y, p, t: f1_score(y, (p >= t).astype(int), average="macro")
log = lambda *a: print(*a, flush=True)

# ---------- R2.4 obfuscation ----------
u = df.url.astype(str)
pct = u.str.contains(r"%[0-9A-Fa-f]{2}", regex=True)
b64 = u.str.contains(r"[A-Za-z0-9+/_-]{24,}={0,2}", regex=True) & u.str.contains(r"(?=[A-Za-z0-9+/_-]*[A-Z])(?=[A-Za-z0-9+/_-]*[a-z])(?=[A-Za-z0-9+/_-]*\d)[A-Za-z0-9+/_-]{24,}", regex=True)
hexl = u.str.contains(r"[0-9a-fA-F]{32,}", regex=True)
ipH = df.h_is_ip == 1 if "h_is_ip" in df.columns else pd.Series(False, index=df.index)
df["obf_any"] = (pct | b64 | hexl)
ob = pd.DataFrame({"src": df.src, "y": df.y, "percent": pct, "base64_like": b64, "hex32": hexl, "ip_host": ipH, "any": df.obf_any})
cnt = ob.groupby(["src", "y"])[["percent", "base64_like", "hex32", "ip_host", "any"]].mean().round(4)
cnt["n"] = ob.groupby(["src", "y"]).size()
cnt.to_csv(f"{OUT}/obfuscation_rates.csv"); log(cnt)
rows = []
for T in ["PDD", "PHI", "DEP"]:
    for seed in range(5):
        sp = S[(S.target == T) & (S.seed == seed)]; ev = df.loc[sp[sp.part == "EVAL"].idx.values]; y = ev.y.values; m = ev.obf_any.values
        W = np.load(f"wp3/out/wp3_{T}_seed{seed}.npz", allow_pickle=True)
        for k in [k for k in W.files if k.startswith("pe|") and k.endswith("|RAW|LightGBM")]:
            p = W[k]; tn = k.split("|")[1]
            for sub, msk in (("obfuscated", m), ("plain", ~m)):
                if msk.sum() < 50 or len(np.unique(y[msk])) < 2: continue
                rows.append(dict(target=T, seed=seed, train=tn, subset=sub, n=int(msk.sum()), phish_share=float(y[msk].mean()),
                                 F_def=mf1(y[msk], p[msk], .5), F_orc=mf1(y[msk], p[msk], best_threshold(y[msk], p[msk]))))
pd.DataFrame(rows).to_csv(f"{OUT}/obfuscation_subset_rows.csv", index=False); log("R2.4 done")

# ---------- R1.13 alternative grouping ----------
ext = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)
hosts = df["host"].astype(str).str.replace(r"^www\.", "", regex=True)
uh = pd.Series(hosts.unique())
mp = {h: (getattr(r, "top_domain_under_public_suffix", None) or r.registered_domain or h) for h, r in zip(uh, map(ext, uh))}
df["g_priv"] = hosts.map(mp); df["g_host"] = hosts
rows = []
for T in ["PDD", "PHI", "DEP"]:
    others = [s for s in ["PHI", "DEP", "PDD"] if s != T]
    for g in ["regdom", "g_priv", "g_host"]:
        oth = set(df[df.src.isin(others)][g])
        for seed in range(5):
            sp = S[(S.target == T) & (S.seed == seed)]; ev = df.loc[sp[sp.part == "EVAL"].idx.values]
            ref = df.loc[sp[sp.part == "REF"].idx.values]
            leak_src = float(ev[g].isin(oth).mean()); leak_ref = float(ev[g].isin(set(ref[g])).mean())
            W = np.load(f"wp3/out/wp3_{T}_seed{seed}.npz", allow_pickle=True); y = ev.y.values
            keep = ~(ev[g].isin(oth) | ev[g].isin(set(ref[g]))).values
            for k in [k for k in W.files if k.startswith("pe|") and k.endswith("|RAW|LightGBM")]:
                p = W[k]; tn = k.split("|")[1]
                rows.append(dict(target=T, seed=seed, grouping=g, train=tn, eval_share_shared_with_sources=leak_src, eval_share_shared_with_ref=leak_ref,
                                 n_kept=int(keep.sum()), F_def_all=mf1(y, p, .5), F_def_kept=mf1(y[keep], p[keep], .5),
                                 F_orc_kept=mf1(y[keep], p[keep], best_threshold(y[keep], p[keep]))))
pd.DataFrame(rows).to_csv(f"{OUT}/grouping_alt_rows.csv", index=False); log("R1.13 done")

# ---------- R1.16 source identification ----------
V = {"RAW": [c for c in df.columns if c.startswith("r_") or c.startswith("s_")],
     "NOCUE": [c for c in df.columns if c.startswith("r_")],
     "NORM": [c for c in df.columns if c.startswith("n_")],
     "HOST": [c for c in df.columns if c.startswith("h_")]}
rows, cms = [], {}
for rep in range(3):
    parts = []
    for s in ["PHI", "DEP", "PDD"]:
        for yy in (0, 1):
            d = df[(df.src == s) & (df.y == yy)]
            parts.append(d.sample(5000, random_state=rep))
    ds = pd.concat(parts); lab = ds.src.values
    for scope, msk in (("both", np.ones(len(ds), bool)), ("legit", ds.y.values == 0), ("phish", ds.y.values == 1)):
        dd = ds[msk]; L = lab[msk]
        for vn, cols in V.items():
            X = dd[cols].values.astype(float); pred = np.empty(len(dd), dtype=object)
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, L, dd.regdom.values):
                pred[te] = LGBMClassifier(n_estimators=200, verbose=-1, n_jobs=2, random_state=rep).fit(X[tr], L[tr]).predict(X[te])
            acc = float((pred == L).mean()); bal = float(np.mean([(pred[L == c] == c).mean() for c in ["PHI", "DEP", "PDD"]]))
            # domain-cluster bootstrap CI for balanced accuracy
            g = dd.regdom.values; ug, inv = np.unique(g, return_inverse=True); rng = np.random.default_rng(rep); bs = []
            corr = (pred == L).astype(float)
            for b in range(300):
                w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv]
                bs.append(np.mean([np.sum(w[L == c] * corr[L == c]) / max(np.sum(w[L == c]), 1) for c in ["PHI", "DEP", "PDD"]]))
            rows.append(dict(rep=rep, scope=scope, view=vn, n=len(dd), acc=acc, bal_acc=bal, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))))
            if rep == 0: cms[f"{scope}|{vn}"] = confusion_matrix(L, pred, labels=["PHI", "DEP", "PDD"]).tolist()
            log("srcid", rep, scope, vn, round(bal, 4))
pd.DataFrame(rows).to_csv(f"{OUT}/source_id_rows.csv", index=False)
json.dump(cms, open(f"{OUT}/source_id_confusion_rep0.json", "w")); log("R1.16 done")

# ---------- R1.12 K=64 ----------
RAW = V["RAW"]; N_T = {"PDD": 8766, "PHI": 30000, "DEP": 30000}; rows = []
for T in ["PDD", "PHI", "DEP"]:
    others = [s for s in ["PHI", "DEP", "PDD"] if s != T]
    for seed in range(3):
        sp = S[(S.target == T) & (S.seed == seed)]; ev = df.loc[sp[sp.part == "EVAL"].idx.values]; ref = df.loc[sp[sp.part == "REF"].idx.values]
        ts = {a: stratified_sample(df[df.src == a], N_T[T], seed) for a in others}; ts["REF"] = stratified_sample(ref, N_T[T], seed)
        y = ev.y.values
        for tn, s in ts.items():
            t0 = time.time(); lib_final.K_BUDGET = 64
            p_, sc, oof = tune("LightGBM", s[RAW].values.astype(float), s.y.values, s.regdom.values, grouped=True, seed=seed)
            lib_final.K_BUDGET = 8
            p = build("LightGBM", p_, seed).fit(s[RAW].values.astype(float), s.y.values).predict_proba(ev[RAW].values.astype(float))[:, 1]
            rows.append(dict(target=T, seed=seed, train=tn, K=64, inner=sc, F_def=mf1(y, p, .5), F_orc=mf1(y, p, best_threshold(y, p)), secs=time.time() - t0))
            log("K64", T, seed, tn, round(rows[-1]["F_def"], 4), round(time.time() - t0, 1))
            pd.DataFrame(rows).to_csv(f"{OUT}/k64_rows.csv", index=False)
print("DONE", flush=True)
