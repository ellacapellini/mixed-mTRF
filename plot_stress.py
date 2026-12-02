# Stress-test figure in the style of Nalborczyk & Buerkner (Fig. 5B): one row per fitting model, ordered by error;
# per effect strength a dot (mean over datasets), a line (range over datasets) and the single datasets as faint points.
# Data from BOTH surface generators (BM-C2, BSE-C2) are pooled, seeds 0-4 -> 10 datasets per strength.
#   left : how far behind the best fit on the same dataset (held-out Pearson r), 0 = best
#   right: shape error = 1 - shape correlation (log axis), 0 = perfect
# Dashed lines = the two "recovered" thresholds; the counts on the right = datasets that pass both (my verdict rule).
# Run from the repo root:  python plot_stress.py   -> figures/stress_<mode>.png  (+ the numbers printed)
import os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from mixed_trf.recovery import figures as F

FIT = ["mTRF", "A-C1", "A-C2", "BM-C1", "BM-C2", "BSE-C1", "BSE-C2"]
SHADES = {1.0: "#9ecae1", 2.0: "#4292c6", 3.0: "#08306b"}
rows = [r for r in F.dedupe(F.load("results/recovery/*.jsonl"))
        if r["n_electrodes"] == 128 and r.get("pool") == "mean" and r.get("patient_scale", 1.0) == 1.0
        and r["gen"] in ("BM-C2", "BSE-C2") and r["seed"] in range(5) and all(m in r["fitters"] for m in FIT)
        and r["n_times"] == 24000 and abs(r["snr"] - 0.1) < 1e-9 and r["frac_train"] == 1.0 and r["fit_patients"] == r["n_patients"]]
key = lambda r: (r.get("c2_mode", "all"), round(r.get("c2_strength", 1.0), 6))

def scores(r):
    best = max(r["fitters"][m]["pearson"] for m in FIT)
    out = {}
    for m in FIT:
        f = r["fitters"][m]; dr = best - f["pearson"]
        sc = None if m == "mTRF" else F._shape_corr(f, r)
        out[m] = (dr, None if sc is None else max(1 - sc, 1e-3), dr <= 0.01 and sc is not None and sc >= 0.9)
    return out

os.makedirs("figures", exist_ok=True)
for mode in sorted({key(r)[0] for r in rows if key(r)[1] != 1.0}):
    S = [1.0] + sorted({key(r)[1] for r in rows if key(r)[0] == mode and key(r)[1] != 1.0})
    data = {s: [scores(r) for r in rows if key(r)[1] == s and (s == 1.0 or key(r)[0] == mode)] for s in S}
    print(f"\n=== c2_mode {mode}: datasets per strength " + ", ".join(f"{s:g}x {len(data[s])}" for s in S))
    order = sorted(FIT, key=lambda m: (m == "mTRF", np.mean([d[m][1] for d in data[S[-1]]]) if m != "mTRF" else 0))
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.16), gridspec_kw={"width_ratios": [1, 1.25]})
    for k, s in enumerate(S):
        off = (k - (len(S) - 1) / 2) * 0.22
        for i, m in enumerate(order):
            y = i + off
            for p, j in ((0, 0), (1, 1)):
                v = np.array([d[m][j] for d in data[s] if d[m][j] is not None])
                if not len(v):
                    continue
                ax[p].plot([v.min(), v.max()], [y, y], color=SHADES[s], lw=1.6, solid_capstyle="round")
                ax[p].scatter(v, np.full(len(v), y), s=7, color=SHADES[s], alpha=0.45, lw=0)
                ax[p].scatter([v.mean()], [y], s=38, color=SHADES[s], edgecolor="white", lw=0.6, zorder=3, label=f"{s:g}× effect" if (i == 0 and p == 0) else None)
            n = sum(d[m][2] for d in data[s])
            ax[1].text(1.12, y, f"{s:g}×  {n}/{len(data[s])}", transform=ax[1].get_yaxis_transform(), va="center", fontsize=8, color=SHADES[s] if s != 1.0 else "#6baed6")
            print(f"  {s:g}x {m:7s} behind best r: mean {np.mean([d[m][0] for d in data[s]]):.4f}" +
                  ("" if m == "mTRF" else f"   shape corr mean {1 - np.mean([d[m][1] for d in data[s]]):.3f}") + f"   recovered {n}/{len(data[s])}")
    for p in (0, 1):
        ax[p].set_yticks(range(len(order))); ax[p].set_yticklabels(order if p == 0 else []); ax[p].set_ylim(len(order) - 0.5, -0.5)
        ax[p].spines[["top", "right"]].set_visible(False); ax[p].grid(axis="x", color="0.92")
    ax[0].axvline(0.01, color="0.35", ls="--", lw=1); ax[0].set_xlim(left=-0.002)
    ax[0].set_xlabel("how much lower its held-out r is than the best model's (0 = best)"); ax[0].set_title("Prediction: distance from the best model", loc="left", fontsize=11)
    ax[1].set_xscale("log"); ax[1].set_xlim(1e-3 * 0.9, 1.2); ax[1].axvline(0.1, color="0.35", ls="--", lw=1)
    ax[1].set_xticks([0.001, 0.01, 0.1, 1]); ax[1].set_xticklabels(["0.001", "0.01", "0.1", "1"])
    ax[1].set_xlabel("shape error  (1 − shape correlation)"); ax[1].set_title("Shape", loc="left", fontsize=11)
    ax[1].text(0.0015, order.index("mTRF"), "no modulation term", va="center", fontsize=8.5, color="0.45")
    ax[1].text(1.12, -0.9, "recovered", transform=ax[1].get_yaxis_transform(), fontsize=8.5, color="0.3")
    fig.tight_layout(); fig.subplots_adjust(right=0.88, top=0.86)
    fig.legend(*ax[0].get_legend_handles_labels(), title=None, fontsize=9, frameon=False, loc="upper center", ncol=len(S), bbox_to_anchor=(0.47, 1.0))
    fig.savefig(f"figures/stress_{mode}.png", dpi=150); plt.close(fig)
    print(f"-> figures/stress_{mode}.png")