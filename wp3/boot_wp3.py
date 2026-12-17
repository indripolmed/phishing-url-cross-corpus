
"""Bootstrap kluster (registered domain) berpasangan: satu resampling dipakai bersama semua model/threshold dalam satu file."""
import sys, os, glob, json
import numpy as np, pandas as pd
OUT = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
rows = pd.read_csv(f"{OUT}/rows_main.csv")
os.makedirs(f"{OUT}/boot", exist_ok=True)
for fn in sorted(glob.glob(f"{OUT}/wp3_*_seed*.npz")):
    z = np.load(fn, allow_pickle=False); meta = pd.DataFrame(json.loads(str(z["meta"])))
    T, seed = meta.target.iloc[0], int(meta.seed.iloc[0])
    outfn = f"{OUT}/boot/boot_{T}_seed{seed}.npz"
    if os.path.exists(outfn): continue
    y = z["y_eval"].astype(np.int8); g = z["g_eval"]
    _, gi = np.unique(g, return_inverse=True); G = gi.max() + 1
    sub = rows[(rows.target == T) & (rows.seed == seed) & rows.model.isin(["LightGBM", "Ens"])]
    cols, mats = [], []
    for (tr, vn, m), d in sub.groupby(["train", "view", "model"]):
        if m == "Ens": pe = np.mean([z[f"pe|{tr}|{vn}|{k}"] for k in ["LR", "RF", "LightGBM"]], 0)
        else: pe = z[f"pe|{tr}|{vn}|{m}"]
        for r in d.itertuples():
            p = (pe >= r.t).astype(np.int8)
            tp = np.bincount(gi, ((y == 1) & (p == 1)), G); fp = np.bincount(gi, ((y == 0) & (p == 1)), G)
            fn_ = np.bincount(gi, ((y == 1) & (p == 0)), G); tn = np.bincount(gi, ((y == 0) & (p == 0)), G)
            mats.append(np.stack([tp, fp, fn_, tn], 1).astype(np.float32)); cols.append((tr, vn, m, r.threshold))
    C = np.concatenate(mats, 1)            # (G, 4*ncols)
    rng = np.random.default_rng(seed + 17); F = np.empty((B, len(cols)), dtype=np.float32)
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(np.float32)
        tot = (w @ C).reshape(len(cols), 4)
        TP, FP, FN, TN = tot[:, 0], tot[:, 1], tot[:, 2], tot[:, 3]
        F[b] = (2*TP/np.maximum(2*TP+FP+FN, 1) + 2*TN/np.maximum(2*TN+FN+FP, 1)) / 2
    np.savez_compressed(outfn, F=F, cols=np.array(["|".join(c) for c in cols]))
    print("boot", T, seed, G, len(cols), flush=True)
print("DONE", flush=True)
