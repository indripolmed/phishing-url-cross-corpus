
"""WP3: model sumber dan referensi in-domain dengan anggaran latih N_T sama; simpan probabilitas EVAL dan CAL."""
import sys, os, json, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from lib_final import views, tune, build, best_threshold, stratified_sample
warnings.filterwarnings("ignore")
T = sys.argv[1]; SEEDS = [int(s) for s in sys.argv[2].split(",")]; OUT = sys.argv[3]
N_T = {"PDD": 8766, "PHI": 30000, "DEP": 30000}[T]
MODELS = ["LR", "RF", "LightGBM"]
df = pd.read_pickle("work/corpus.pkl")
S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
V = views(df); srcs = sorted(df.src.unique()); others = [s for s in srcs if s != T]
for seed in SEEDS:
    fn = f"{OUT}/wp3_{T}_seed{seed}.npz"
    if os.path.exists(fn):
        continue
    sp = S[(S.target == T) & (S.seed == seed)]
    parts = {k: df.loc[sp[sp.part == k].idx.values] for k in ["EVAL", "CAL", "REF"]}
    ev, cal, ref = parts["EVAL"], parts["CAL"], parts["REF"]
    store = {"y_eval": ev.y.values.astype(np.int8), "g_eval": ev.regdom.values.astype(str),
             "y_cal": cal.y.values.astype(np.int8), "g_cal": cal.regdom.values.astype(str)}
    meta = []
    trainsets = {a: stratified_sample(df[df.src == a], N_T, seed) for a in others}
    trainsets["REF"] = stratified_sample(ref, N_T, seed)
    for tn, s in trainsets.items():
        for vn, cols in V.items():
            Xs, ys, gs = s[cols].values.astype(float), s.y.values, s.regdom.values
            for m in MODELS:
                t0 = time.time()
                p, sc, oof = tune(m, Xs, ys, gs, grouped=True, seed=seed)
                t_src = best_threshold(ys, oof)
                model = build(m, p, seed).fit(Xs, ys)
                key = f"{tn}|{vn}|{m}"
                store[f"pe|{key}"] = model.predict_proba(ev[cols].values.astype(float))[:, 1].astype(np.float32)
                store[f"pc|{key}"] = model.predict_proba(cal[cols].values.astype(float))[:, 1].astype(np.float32)
                meta.append(dict(target=T, seed=seed, train=tn, view=vn, model=m, n_train=len(s), n_phish=int(ys.sum()),
                                 inner_macro_f1=sc, t_src=t_src, params=json.dumps(p, default=str), secs=time.time() - t0))
                print(f"{T} seed{seed} {tn:4s} {vn:4s} {m:8s} n={len(s)} inner={sc:.4f} t_src={t_src:.2f} {time.time()-t0:6.1f}s", flush=True)
    store["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(fn, **store)
    print("SAVED", fn, flush=True)
print("DONE", flush=True)
