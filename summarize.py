"""Rebuild every summary table of the paper from the per-seed row files.

Run from the repository root after the experiment scripts (see README):
    python summarize.py            # writes summaries next to the row files
    python summarize.py --check    # also compares them with results/ (reference outputs)
"""
import sys, io, glob
import numpy as np, pandas as pd

KEYS = ["target", "train"]
KEYCOLS = {"quantity", "target", "train", "seed", "view", "model", "threshold", "method", "n_cal", "variant", "pi", "thr"}


def agg_macro_f1():
    R = pd.read_csv("wp3/out/rows_main.csv")
    g = R.groupby(["target", "view", "model", "train", "threshold"]).macro_f1
    return g.agg(mean="mean", std="std").reset_index()


def decomposition_per_seed():
    R = pd.read_csv("wp3/out/rows_main.csv")
    P = R.pivot_table(index=["target", "seed", "view", "model", "train"], columns="threshold",
                      values="macro_f1").reset_index()
    P.columns.name = None
    ref = P[P.train == "REF"].drop(columns="train")
    ref = ref.rename(columns={c: "ref_" + c for c in ["t0.5", "t_source", "t_cal1pct", "t_oracle"] if c in ref})
    D = P[P.train != "REF"].merge(ref, on=["target", "seed", "view", "model"])
    D["threshold_recoverable"] = D["t_oracle"] - D["t0.5"]
    D["residual_gap"] = D["ref_t_oracle"] - D["t_oracle"]
    D["total_gap_default"] = D["ref_t0.5"] - D["t0.5"]
    D["cal_recovers_share"] = ((D["t_cal1pct"] - D["t0.5"]) / D["threshold_recoverable"]).replace([np.inf, -np.inf], np.nan)
    return D


def summary_learning_curve():
    C = pd.read_csv("wp3/out/rows_curve.csv")
    C = C[(C.view == "RAW") & (C.model == "LightGBM") & (C.kind == "abs")]
    S = C.groupby(KEYS + ["n_cal"]).f1_mean.mean().round(3).unstack("n_cal").reset_index()
    S.columns = [str(c) for c in S.columns]
    S.columns.name = None
    return S


def summary_calibration():
    C = pd.read_csv("wp3/out/rows_calib.csv")
    C = C[(C.view == "RAW") & (C.model == "LightGBM")]
    cols = ["brier", "nll", "ece", "cal_slope", "cal_intercept"]
    return C.groupby(KEYS + ["method", "n_cal"])[cols].mean().round(3).reset_index()


def summary_ablate():
    A = pd.read_csv("wp3/ablate/rows_ablate.csv")
    M = pd.read_csv("wp3/ablate/rows_matched.csv")
    k = KEYS + ["view"]
    S = A.groupby(k)[["F_def", "F_src", "F_orc"]].mean()
    S["sd_orc"] = A.groupby(k).F_orc.std()
    S = S.join(M.groupby(k)[["Fm_def", "Fm_orc", "n_matched", "n_eval"]].mean())
    S[["F_def", "F_src", "F_orc", "sd_orc", "Fm_def", "Fm_orc"]] = S[["F_def", "F_src", "F_orc", "sd_orc", "Fm_def", "Fm_orc"]].round(3)
    return S.reset_index()


def _cell(S):
    S["cell"] = S.F_def.map("{:.3f}".format) + " / " + S.F_orc.map("{:.3f}".format)
    return S


def summary_char_ablate():
    C = pd.read_csv("wp3/ablate/rows_char_ablate.csv")
    k = KEYS + ["variant"]
    S = C.groupby(k)[["F_def", "F_orc"]].mean()
    S["sd_orc"] = C.groupby(k).F_orc.std()
    return _cell(S.round(3).reset_index())


def summary_baselines():
    W = pd.read_csv("wp3/wp6/rows_wp6.csv")
    W = W[W.view.isin(["RAW", "CHAR"])]
    return _cell(W.groupby(KEYS + ["view", "model"])[["F_def", "F_orc", "auc"]].mean().round(3).reset_index())


def summary_sensitivity():
    W = pd.read_csv("wp3/wp6/rows_wp6.csv")
    W = W[(W.model == "LightGBM") & (W.seed <= 2)]
    return W.groupby(KEYS + ["view"])[["inner", "F_def", "F_orc"]].mean().round(3).reset_index()


def summary_prevalence():
    P = pd.read_csv("wp3/wp6/rows_prevalence.csv")
    cols = ["precision", "recall", "legit_fpr", "macro_f1"]
    return P.groupby(KEYS + ["pi", "thr"])[cols].mean().round(3).reset_index()


def bootstrap_ci_cluster(OUT="wp3/out"):
    """Paired cluster bootstrap over registered domains (draws from wp3/boot_wp3.py).
    Each draw is averaged over the 5 seeds before taking the 2.5/97.5 percentiles."""
    per = {}
    for fn in sorted(glob.glob(f"{OUT}/boot/boot_*_seed*.npz")):
        T = fn.split("boot_")[-1].split("_seed")[0]
        z = np.load(fn)
        per.setdefault(T, []).append(pd.DataFrame(z["F"], columns=z["cols"]))
    rows = []
    for T, L in per.items():
        cols = sorted(set.intersection(*[set(d.columns) for d in L]))
        D = pd.DataFrame(sum(d[cols].values.astype(np.float64) for d in L) / len(L), columns=cols)

        def q(name, v, tr, vn, m):
            rows.append(dict(target=T, train=tr, view=vn, model=m, quantity=name, mean=float(np.mean(v)),
                             lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5))))
        keys = sorted({tuple(c.split("|")[:3]) for c in cols})
        for tr, vn, m in keys:
            for th in ["t0.5", "t_source", "t_cal1pct", "t_oracle"]:
                if f"{tr}|{vn}|{m}|{th}" in D:
                    q("F_" + th, D[f"{tr}|{vn}|{m}|{th}"].values, tr, vn, m)
        for tr, vn, m in keys:
            if tr == "REF":
                continue
            g = lambda th, t=tr: D[f"{t}|{vn}|{m}|{th}"].values
            q("recoverable(F_orc-F_def)", g("t_oracle") - g("t0.5"), tr, vn, m)
            q("residual(F_ref,orc-F_src,orc)", g("t_oracle", "REF") - g("t_oracle"), tr, vn, m)
            q("gap_cal1pct_to_oracle", g("t_oracle") - g("t_cal1pct"), tr, vn, m)
    return pd.DataFrame(rows)


TABLES = {
    "wp3/out/bootstrap_ci_cluster.csv": (bootstrap_ci_cluster, "results/wp3/bootstrap_ci_cluster.csv"),
    "wp3/out/agg_macro_f1.csv": (agg_macro_f1, "results/wp3/agg_macro_f1.csv"),
    "wp3/out/decomposition_per_seed.csv": (decomposition_per_seed, "results/wp3/decomposition_per_seed.csv"),
    "wp3/out/summary_learning_curve_RAW_LightGBM.csv": (summary_learning_curve, "results/wp3/summary_learning_curve_RAW_LightGBM.csv"),
    "wp3/out/summary_calibration_RAW_LightGBM.csv": (summary_calibration, "results/wp3/summary_calibration_RAW_LightGBM.csv"),
    "wp3/ablate/summary_ablate_LightGBM.csv": (summary_ablate, "results/ablate/summary_ablate_LightGBM.csv"),
    "wp3/ablate/summary_char_ablate.csv": (summary_char_ablate, "results/ablate/summary_char_ablate.csv"),
    "wp3/wp6/summary_baselines.csv": (summary_baselines, "results/wp6/summary_baselines.csv"),
    "wp3/wp6/summary_sensitivity.csv": (summary_sensitivity, "results/wp6/summary_sensitivity.csv"),
    "wp3/wp6/summary_prevalence.csv": (summary_prevalence, "results/wp6/summary_prevalence.csv"),
}


def compare(new, ref_path, tol=1e-9):
    ref = pd.read_csv(ref_path)
    new = pd.read_csv(io.StringIO(new.to_csv(index=False)))
    keys = [c for c in ref.columns if c in KEYCOLS]
    m = ref.merge(new, on=keys, how="outer", suffixes=("_ref", "_new"), indicator=True)
    if (m._merge != "both").any() or len(m) != len(ref):
        return f"row mismatch ({(m._merge != 'both').sum()} rows)"
    worst = 0.0
    for c in ref.columns:
        if c in keys:
            continue
        a, b = m[c + "_ref"], m[c + "_new"]
        if a.dtype == object:
            if (a.fillna("") != b.fillna("")).any():
                return f"text differs in {c}"
            continue
        if (a.isna() != b.isna()).any():
            return f"missing-value pattern differs in {c}"
        d = np.nanmax(np.abs(a.values - b.values)) if a.notna().any() else 0.0
        worst = max(worst, d)
    return "OK" if worst <= tol else f"max abs diff {worst:.2e}"


if __name__ == "__main__":
    check = "--check" in sys.argv
    for out, (fn, ref) in TABLES.items():
        T = fn()
        T.to_csv(out, index=False)
        tol = 1e-6 if "bootstrap" in out else 1e-9   # bootstrap draws are stored as float32
        print(f"{out}: {len(T)} rows" + (f"  [{compare(T, ref, tol)}]" if check else ""))
