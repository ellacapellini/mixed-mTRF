"""Simulated EEG figures for the design slide, from the recovery simulator (no fitting, ~1 min).

  figures/sim_effect/sim_effect.png   the surprisal EFFECT per generating model: response to the most surprising third of words
                                      minus the least surprising third, +/- 2 SE, against the true effect (dashed)
  figures/sim_effect/sim_rerp.png     the detailed version: low- (orange) and high-surprisal (green) responses, per patient

Both use a regression ERP (Smith & Kutas, 2015): the responses to low, middle and high-surprisal words are estimated jointly by
least squares on the continuous signal, so the overlapping responses of neighbouring words are separated (a plain word-locked
average smears them). Same simulated data as fig_sim_eeg in figures.py (seed 0, 4 patients, 128 electrodes, SNR 0.1 per
electrode, half the noise shared, 10 ms electrode latency jitter). The dashed truth is the population surface at the mean
surprisal of each third, without each patient's own gain and latency.

Run from the repo root (VS Code: "Run Python File", or cell by cell with the # %% markers):  python plot_sim_effect.py
"""
# %%
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "src")
from mixed_trf.recovery.generators import Z_GRID, simulate

GEN = ["mTRF", "A-C1", "A-C2", "BM-C1", "BM-C2", "BSE-C1", "BSE-C2"]
SEED, N_PATIENTS = 0, 4
SIM = dict(n_electrodes=128, n_times=24000, snr=0.1, common_frac=0.5, electrode_shift_sd=10.0)
K0, K1 = 20, 80                                   # lags -200 .. +800 ms at 10 ms per sample
LAGS = np.arange(-K0, K1 + 1)
L = len(LAGS)
T_MS = LAGS * 10
OUT = "figures/sim_effect"
LOW, HIGH = "#d95f02", "#1b9e77"


# %%
def rerp(y, onsets, cats, ncat=3):
    """Regression ERP: one response per category, estimated jointly. Returns betas (ncat, L) and their covariance."""
    n = len(y)
    X = np.zeros((n, ncat * L))
    for c in range(ncat):
        for o in onsets[cats == c]:
            idx = o + LAGS
            ok = (idx >= 0) & (idx < n)
            X[idx[ok], c * L + np.arange(L)[ok]] += 1.0
    X = np.column_stack([X, np.ones(n)])
    A = np.linalg.inv(X.T @ X + 1e-6 * np.eye(X.shape[1]))
    beta = A @ (X.T @ y)
    res = y - X @ beta
    s2 = res @ res / (n - X.shape[1])
    return beta[:-1].reshape(ncat, L), s2 * A[:-1, :-1]


def thirds(z):
    lo, hi = np.quantile(z, [1 / 3, 2 / 3])
    return np.where(z <= lo, 0, np.where(z >= hi, 2, 1))


def truth_at(H, z):
    """True response of the generating model at surprisal z (population level)."""
    return np.array([np.interp(z, Z_GRID, H[:, k]) for k in range(H.shape[1])])


# %% simulate once, estimate everything
results = {}
for g in GEN:
    taus, H, pats = simulate(g, SEED, n_patients=N_PATIENTS, **SIM)
    per = []
    for p in pats:
        y, on, z = p["y"].mean(0), p["onsets"], p["z"]
        cats = thirds(z)
        b, C = rerp(y, on, cats)
        hi, lo = slice(2 * L, 3 * L), slice(0, L)
        var_d = np.diag(C)[hi] + np.diag(C)[lo] - 2 * np.diag(C[hi, lo])
        per.append(dict(b=b, se=np.sqrt(np.diag(C)).reshape(3, L), d=b[2] - b[0], var_d=var_d,
                        z_lo=z[cats == 0].mean(), z_hi=z[cats == 2].mean()))
    true_d = np.zeros(L)
    k = LAGS >= 0
    true_d[k] = (truth_at(H, np.mean([q["z_hi"] for q in per])) - truth_at(H, np.mean([q["z_lo"] for q in per])))[:k.sum()]
    results[g] = dict(per=per, true_d=true_d)
    print(f"{g:7s} done")

os.makedirs(OUT, exist_ok=True)

# %% figure 1: the effect, one panel per generating model (patients averaged)
fig, axs = plt.subplots(4, 2, figsize=(7.63, 6.4), sharex=True, sharey=True)
axs = axs.ravel()
for gi, g in enumerate(GEN):
    per = results[g]["per"]
    d = np.mean([q["d"] for q in per], 0)
    se = np.sqrt(np.sum([q["var_d"] for q in per], 0)) / len(per)
    a = axs[gi]
    a.fill_between(T_MS, d - 2 * se, d + 2 * se, color=HIGH, alpha=0.25, lw=0)
    a.plot(T_MS, d, color=HIGH, lw=1.2, label="estimated from the data (±2 SE)")
    a.plot(T_MS, results[g]["true_d"], color="0.15", lw=1.2, ls="--", label="true effect")
    a.axhline(0, color="0.6", lw=0.6)
    a.axvline(0, color="0.6", lw=0.5)
    a.set_title(f"data from {g}", fontsize=9.5, loc="left")
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(labelsize=8)
axs[-1].axis("off")
h, l = axs[0].get_legend_handles_labels()
axs[-1].legend(h, l, loc="center", frameon=False, fontsize=9)
for a in (axs[5], axs[6]):
    a.set_xlabel("time from word onset (ms)", fontsize=8.5)
    a.tick_params(labelbottom=True)
fig.supylabel("high − low surprisal", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "sim_effect.png"), dpi=150)
plt.close(fig)

# %% figure 2: the detail, low vs high per patient
fig, ax = plt.subplots(7, N_PATIENTS, figsize=(3.3 * N_PATIENTS, 11), sharex=True)
for gi, g in enumerate(GEN):
    for q, r in enumerate(results[g]["per"]):
        a = ax[gi, q]
        for c, col in ((0, LOW), (2, HIGH)):
            m, s = r["b"][c], r["se"][c]
            a.plot(T_MS, m, color=col, lw=1.1)
            a.fill_between(T_MS, m - s, m + s, color=col, alpha=0.25, lw=0)
        a.axvline(0, color="0.6", lw=0.5)
        a.axhline(0, color="0.6", lw=0.5)
        a.spines[["top", "right"]].set_visible(False)
        if gi == 0:
            a.set_title(f"patient {q + 1}", fontsize=9)
        if q == 0:
            a.set_ylabel(g)
ax[-1, 0].set_xlabel("time from word onset (ms)")
fig.suptitle("Simulated EEG (mean of 128 electrodes), regression ERP ± 1 SE: high surprisal (green) vs low (orange)", y=0.995)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "sim_rerp.png"), dpi=150)
plt.close(fig)
print("->", OUT)