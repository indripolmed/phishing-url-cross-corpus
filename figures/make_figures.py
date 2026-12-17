"""Draw the four data/design figures of the revised manuscript.

Run from the repository root:  python figures/make_figures.py
Reads results/wp3/bootstrap_ci_cluster.csv, results/wp3/rows_curve.csv and
figures/reliability_bins.csv; writes figures/fig_*.png.
With --bins, first recomputes figures/reliability_bins.csv from
wp3/out/wp3_<T>_seed0.npz (needs the main experiment to have been run).
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
OUT = "figures"
C = {"PHI": "#E69F00", "DEP": "#0072B2", "PDD": "#009E73", "REF": "#333333"}
NAME = {"PHI": "PhiUSIIL", "DEP": "DEPHIDES", "PDD": "PDD", "REF": "In-domain ref."}


def reliability_bins(n_cal=1000, n_bins=15, min_count=30):
    """LightGBM trained on PhiUSIIL (RAW view), split seed 0, scored on each target's EVAL split;
    Platt and isotonic fitted on n_cal stratified URLs from the target CAL split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import train_test_split
    rows = []
    for T in ["DEP", "PDD"]:
        z = np.load(f"wp3/out/wp3_{T}_seed0.npz", allow_pickle=True)
        pe, pc = z["pe|PHI|RAW|LightGBM"].astype(float), z["pc|PHI|RAW|LightGBM"].astype(float)
        ye, yc = z["y_eval"].astype(int), z["y_cal"].astype(int)
        idx, _ = train_test_split(np.arange(len(yc)), train_size=n_cal, stratify=yc, random_state=0)
        lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        platt = LogisticRegression(C=1e6).fit(lo(pc[idx])[:, None], yc[idx])
        iso = IsotonicRegression(out_of_bounds="clip").fit(pc[idx], yc[idx])
        probs = {"none": pe, "platt": platt.predict_proba(lo(pe)[:, None])[:, 1], "iso": iso.predict(pe)}
        for m, p in probs.items():
            b = np.minimum((p * n_bins).astype(int), n_bins - 1)
            for k in range(n_bins):
                s = b == k
                if s.sum() >= min_count:
                    rows.append(dict(target=T, method=m, mean_pred=round(p[s].mean(), 4), obs_share=round(ye[s].mean(), 4)))
    return pd.DataFrame(rows)


def fig_design():
    fig, ax = plt.subplots(figsize=(7.16, 2.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 37); ax.axis("off")

    def box(x, y, w, h, txt, fc="#F2F2F2", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec="#555555", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7,
                fontweight="bold" if bold else "normal", linespacing=1.15)

    def arr(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#555555", shrinkA=0, shrinkB=0))
    box(0.5, 24, 16, 10, "Target corpus T\n(harmonized,\ndeduplicated)")
    box(0.5, 3, 16, 13, "Other two corpora\n(sources A, B)\ntrain source\nmodels, N_T each")
    box(21, 24, 19, 10, "External pool of T:\nregistered domain\nabsent from A and B")
    arr(17, 29, 20.6, 29)
    for y, t in [(27, "EVAL (~40%)"), (16, "CAL (~30%)"), (5, "REF (~30%)")]:
        box(45.5, y, 13, 6.5, t, fc="#FFFFFF", bold=True)
    for yy in (30.2, 19.2, 8.2):
        arr(40.4, 29, 45.1, yy)
    ax.text(43, 35.2, "split by registered domain, 5 seeds", ha="center", va="bottom", fontsize=7, color="#555555")
    box(64, 27, 35.5, 6.5, "All models scored on EVAL:\nfour thresholds, domain-cluster CIs")
    box(64, 16, 35.5, 6.5, "Target calibration from CAL:\nthresholds, Platt, isotonic")
    box(64, 5, 35.5, 6.5, "In-domain reference: N_T URLs\nfrom REF, same budget and tuning")
    for yy in (30.2, 19.2, 8.2):
        arr(58.9, yy, 63.6, yy)
    fig.savefig(f"{OUT}/fig_design.png"); plt.close(fig)


def fig_decomposition():
    B = pd.read_csv("results/wp3/bootstrap_ci_cluster.csv")
    B = B[(B.view == "RAW") & (B.model == "LightGBM")]
    pairs = [("DEP", "PDD"), ("DEP", "PHI"), ("PDD", "DEP"), ("PDD", "PHI"), ("PHI", "DEP"), ("PHI", "PDD")]
    fig, ax = plt.subplots(figsize=(2.95, 2.9))
    for i, (T, S) in enumerate(pairs):
        y = len(pairs) - 1 - i
        g = lambda q, tr=S: B[(B.target == T) & (B.train == tr) & (B.quantity == q)].iloc[0][["mean", "lo", "hi"]].values.astype(float)
        d, c1, ref = g("F_t0.5"), g("F_t_cal1pct"), g("F_t_oracle", "REF")
        ax.plot([d[0], c1[0]], [y, y], color="#BBBBBB", lw=0.8, zorder=1)
        ax.errorbar(d[0], y, xerr=[[d[0] - d[1]], [d[2] - d[0]]], fmt="o", mfc="white", mec=C[S], ecolor=C[S], ms=4.5, lw=0.8, zorder=3)
        ax.errorbar(c1[0], y, xerr=[[c1[0] - c1[1]], [c1[2] - c1[0]]], fmt="o", color=C[S], ms=4.5, lw=0.8, zorder=3)
        ax.plot([ref[0]] * 2, [y - 0.3, y + 0.3], color="#333333", lw=1.4, zorder=2)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f"{NAME[S]} \u2192\n{NAME[T]}" for T, S in pairs][::-1], linespacing=1.0)
    ax.set_xlabel("Macro-F1 on target EVAL split"); ax.set_xlim(0.28, 1.02); ax.set_xticks([0.3, 0.5, 0.7, 0.9]); ax.margins(y=0.08)
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec="#555", label="threshold 0.5"),
         Line2D([], [], marker="o", ls="", color="#555", label="1% target calibration"),
         Line2D([], [], marker="|", ls="", color="#333", ms=9, mew=1.4, label="in-domain reference")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.45, 1.0), ncol=2, handletextpad=0.3, columnspacing=0.6)
    fig.savefig(f"{OUT}/fig_decomposition.png"); plt.close(fig)


def fig_budget():
    R = pd.read_csv("results/wp3/rows_curve.csv")
    R = R[(R.view == "RAW") & (R.model == "LightGBM") & (R.kind == "abs")]
    cu = R.groupby(["target", "train", "n_cal"])[["f1_mean", "f1_sd"]].mean().reset_index()
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.45))
    for k, T in enumerate(["DEP", "PDD", "PHI"]):
        ax = axs[k]
        for S in [s for s in ["PHI", "DEP", "PDD", "REF"] if s != T]:
            d = cu[(cu.target == T) & (cu.train == S)].sort_values("n_cal")
            ax.plot(d.n_cal, d.f1_mean, "-o", color=C[S], ms=3, lw=1.1)
            ax.fill_between(d.n_cal, d.f1_mean - d.f1_sd, d.f1_mean + d.f1_sd, color=C[S], alpha=0.18, lw=0)
        ax.set_xscale("log"); ax.set_xticks([25, 100, 250, 1000]); ax.set_xticklabels(["25", "100", "250", "1k"]); ax.minorticks_off()
        ax.set_title(f"Target: {NAME[T]}"); ax.margins(x=0.04, y=0.08); ax.set_xlabel("Labelled target URLs")
        if k == 0:
            ax.set_ylabel("Macro-F1 on EVAL")
        ax.text(-0.18, 1.02, "abc"[k], transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.legend(handles=[Line2D([], [], color=C[s], marker="o", ms=3, label=("trained on " if s != "REF" else "") + NAME[s])
                        for s in ["PHI", "DEP", "PDD", "REF"]], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.0); fig.savefig(f"{OUT}/fig_budget.png"); plt.close(fig)


def fig_reliability():
    rl = pd.read_csv(f"{OUT}/reliability_bins.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0))
    M = {"none": ("uncalibrated", "#999999"), "platt": ("Platt (1,000 labels)", "#CC79A7"), "iso": ("isotonic (1,000 labels)", "#56B4E9")}
    for k, T in enumerate(["DEP", "PDD"]):
        ax = axs[k]; ax.plot([0, 1], [0, 1], ls="--", color="#BBBBBB", lw=0.8)
        for m, (lab, col) in M.items():
            d = rl[(rl.target == T) & (rl.method == m)]
            ax.plot(d.mean_pred, d.obs_share, "-o", color=col, ms=3, lw=1.1, label=lab)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_aspect("equal")
        ax.set_xlabel("Mean predicted phishing probability"); ax.set_ylabel("Observed phishing share")
        ax.set_title(f"PhiUSIIL \u2192 {NAME[T]}")
        ax.text(-0.22, 1.02, "ab"[k], transform=ax.transAxes, fontweight="bold", fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.0); fig.savefig(f"{OUT}/fig_reliability.png"); plt.close(fig)


if __name__ == "__main__":
    if "--bins" in sys.argv:
        reliability_bins().to_csv(f"{OUT}/reliability_bins.csv", index=False)
    os.makedirs(OUT, exist_ok=True)
    fig_design(); fig_decomposition(); fig_budget(); fig_reliability()
    print("written:", sorted(f for f in os.listdir(OUT) if f.endswith(".png")))
