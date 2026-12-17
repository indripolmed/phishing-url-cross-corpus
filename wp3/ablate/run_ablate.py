
"""WP4 ablasi artefak: NOCUE (r_* saja) dan CUEONLY (s_* saja); LightGBM; protokol sama dengan WP3."""
import sys, os, json, time, warnings
sys.path.insert(0, "wp3")
import numpy as np, pandas as pd
from lib_final import tune, build, best_threshold, stratified_sample
warnings.filterwarnings("ignore")
OUT = "wp3/ablate"
df = pd.read_pickle("work/corpus.pkl")
S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
V = {"NOCUE": [c for c in df.columns if c.startswith("r_")],
     "CUEONLY": [c for c in df.columns if c.startswith("s_")]}
N_T = {"PDD": 8766, "PHI": 30000, "DEP": 30000}
for T in ["PDD", "PHI", "DEP"]:
    others = [s for s in sorted(df.src.unique()) if s != T]
    for seed in range(5):
        fn = f"{OUT}/ab_{T}_seed{seed}.npz"
        if os.path.exists(fn): continue
        sp = S[(S.target == T) & (S.seed == seed)]
        parts = {k: df.loc[sp[sp.part == k].idx.values] for k in ["EVAL", "CAL", "REF"]}
        ev, cal, ref = parts["EVAL"], parts["CAL"], parts["REF"]
        store = {}; meta = []
        ts = {a: stratified_sample(df[df.src == a], N_T[T], seed) for a in others}
        ts["REF"] = stratified_sample(ref, N_T[T], seed)
        for tn, s in ts.items():
            for vn, cols in V.items():
                Xs, ys, gs = s[cols].values.astype(float), s.y.values, s.regdom.values
                t0 = time.time()
                p, sc, oof = tune("LightGBM", Xs, ys, gs, grouped=True, seed=seed)
                t_src = best_threshold(ys, oof)
                m = build("LightGBM", p, seed).fit(Xs, ys)
                key = f"{tn}|{vn}|LightGBM"
                store[f"pe|{key}"] = m.predict_proba(ev[cols].values.astype(float))[:, 1].astype(np.float32)
                store[f"pc|{key}"] = m.predict_proba(cal[cols].values.astype(float))[:, 1].astype(np.float32)
                meta.append(dict(target=T, seed=seed, train=tn, view=vn, model="LightGBM", n_train=len(s),
                                 inner_macro_f1=sc, t_src=t_src, params=json.dumps(p, default=str), secs=time.time()-t0))
                print(f"{T} seed{seed} {tn:4s} {vn:8s} inner={sc:.4f} t_src={t_src:.2f} {time.time()-t0:6.1f}s", flush=True)
        store["meta"] = np.array(json.dumps(meta))
        np.savez_compressed(fn, **store)
        print("SAVED", fn, flush=True)
print("DONE", flush=True)
