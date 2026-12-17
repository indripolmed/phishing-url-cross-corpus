"""R1.13 robustness: coarser grouping by domain label (registered domain without its public suffix).

For each target T and seed, EVAL URLs whose label also occurs in either of the two other corpora
(share_src) or in the target's REF part (share_ref) are removed, and macro-F1 of the stored
LightGBM RAW predictions is recomputed on the kept URLs (default threshold 0.5 and oracle threshold).
Needs work/corpus.pkl, wp3/splits_domain_5seed.csv.xz and wp3/out/wp3_<T>_seed<s>.npz.
Run from the repository root:  python wp3/grouping_label.py
"""
import sys, os
sys.path.insert(0, "wp3")
import numpy as np, pandas as pd
from lib_final import best_threshold
from sklearn.metrics import f1_score

OUT = "wp3/rest"; os.makedirs(OUT, exist_ok=True)
df = pd.read_pickle("work/corpus.pkl")
S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
label = df.regdom.str.split(".").str[0]


def mf1(y, p, t):
    return f1_score(y, (p >= t).astype(int), average="macro")


rows = []
for T in ["PDD", "PHI", "DEP"]:
    others = [s for s in ["PHI", "DEP", "PDD"] if s != T]
    other_labels = set(label[df.src.isin(others)])
    for seed in range(5):
        sp = S[(S.target == T) & (S.seed == seed)]
        ev_idx = sp[sp.part == "EVAL"].idx.values
        ref_labels = set(label.loc[sp[sp.part == "REF"].idx.values])
        in_src = label.loc[ev_idx].isin(other_labels).values
        in_ref = label.loc[ev_idx].isin(ref_labels).values
        keep = ~(in_src | in_ref)
        W = np.load(f"wp3/out/wp3_{T}_seed{seed}.npz", allow_pickle=True)
        y = W["y_eval"].astype(int)
        for tr in others + ["REF"]:
            p = W[f"pe|{tr}|RAW|LightGBM"].astype(float)
            rows.append(dict(target=T, seed=seed, train=tr, share_src=in_src.mean(), share_ref=in_ref.mean(),
                             kept=keep.mean(), F_def_all=mf1(y, p, .5), F_def_kept=mf1(y[keep], p[keep], .5),
                             F_orc_all=mf1(y, p, best_threshold(y, p)),
                             F_orc_kept=mf1(y[keep], p[keep], best_threshold(y[keep], p[keep]))))
        print(T, seed, round(keep.mean(), 4), flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/grouping_label_rows.csv", index=False)
