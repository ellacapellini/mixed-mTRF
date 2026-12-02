# Stress-test figure from the RAW results: the two C2 generator rows at effect strength 1x, 2x, 3x,
# same datasets (seeds 0-4) at every strength. One figure per c2_mode found ("all" = old runs, "size" = new runs).
# Run from the repo root:  python plot_strength.py   -> figures/strength_<mode>.png, and the numbers printed.
import os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from mixed_trf.recovery import figures as F

rows = [r for r in F.dedupe(F.load("results/recovery/*.jsonl"))
        if r["n_electrodes"] == 128 and r.get("pool") == "mean" and r.get("patient_scale", 1.0) == 1.0
        and r["gen"] in ("BM-C2", "BSE-C2") and r["seed"] in range(5)
        and r["n_times"] == 24000 and abs(r["snr"] - 0.1) < 1e-9 and r["frac_train"] == 1.0 and r["fit_patients"] == r["n_patients"]]
def key(r):
    return (r.get("c2_mode", "all"), round(r.get("c2_strength", 1.0), 6))
LINES = [("mTRF", ["mTRF"], "#7f7f7f"), ("A-C1", ["A-C1"], "#8c564b"), ("A-C2", ["A-C2"], "#d62728"),
         ("B-C1 (both kernels)", ["BM-C1", "BSE-C1"], "#1f77b4"), ("B-C2 (both kernels)", ["BM-C2", "BSE-C2"], "#2ca02c")]
modes = sorted({key(r)[0] for r in rows if key(r)[1] != 1.0})
os.makedirs("figures", exist_ok=True)
for mode in modes:
    X = [1.0] + sorted({key(r)[1] for r in rows if key(r)[0] == mode and key(r)[1] != 1.0})
    pick = lambda g, x: [r for r in rows if r["gen"] == g and key(r)[1] == x and (x == 1.0 or key(r)[0] == mode)]
    fig, ax = plt.subplots(2, 2, figsize=(11, 5.16), sharex=True)
    print(f"\n=== c2_mode {mode}")
    for c, g in enumerate(["BM-C2", "BSE-C2"]):
        for x in X:
            print(f"{g} {x:g}x: {len(pick(g, x))} datasets (seeds {sorted(r['seed'] for r in pick(g, x))})")
        for rr, (lab, fn) in enumerate([("held-out Pearson r", lambda f, r: f["pearson"]), ("shape recovery", F._shape_corr)]):
            a = ax[rr, c]
            for name, ms, col in LINES:
                if rr == 1 and name == "mTRF":
                    continue
                ys = []
                for x in X:
                    v = [fn(r["fitters"][m], r) for r in pick(g, x) for m in ms if m in r["fitters"]]
                    v = [q for q in v if q is not None]
                    ys.append(np.mean(v) if v else np.nan)
                print(f"  {g} {lab:18s} {name:20s} " + "  ".join(f"{x:g}x {y:.3f}" for x, y in zip(X, ys)))
                a.plot(X, ys, "o-", color=col, lw=2.2 if name.startswith("B-C2") else 1.5, ms=5, label=name)
            a.set_xticks(X); a.set_xticklabels([("1× (main)" if x == 1 else f"{x:g}×") for x in X])
            a.grid(axis="y", color="0.9"); a.spines[["top", "right"]].set_visible(False)
            if rr == 0:
                a.set_title(f"data from {g}", fontsize=11)
            if c == 0:
                a.set_ylabel(lab)
            if rr == 1:
                a.axhline(0.9, color="0.4", ls=":", lw=1); a.set_xlabel("strength of the surprisal effect")
    ax[0, 1].legend(fontsize=8.5, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(f"figures/strength_{mode}.png", dpi=150); plt.close(fig)
    print(f"-> figures/strength_{mode}.png")