"""Figures of the 7 x 7 model-recovery study.  python -m mixed_trf plot-recovery --glob 'results/recovery/*.jsonl' --out figures/recovery

  rec_matrix.png    P(fitter wins | generator): argmax of held-out log-lik (left) and the parsimony rule (right); Wilson 90 % CI in the cell text
  rec_delta.png     mean held-out log-lik of each fitter minus the best fitter, per generator (nats / sample x 1e3)
  rec_shape.png     correlation between the fitted and the TRUE surface h(tau | z) (z = -1, 0, 1, 2), per cell
  rec_overlay.png   SAME-SHAPE OVERLAY: true response (black) and the seven fitted responses, one column per generator, rows z = -1, 0, 2
  rec_triple.png    the PDF's Fig. 2: held-out Pearson r | max R-hat (NUTS) | shape recovery; rows = generator, columns = fitter
  rec_models.png    Burkner Fig. 1 analogue: what each of the 7 models fits - patient curves (colours), population curve + 90 % band (black), truth (dashed)
  rec_sim_eeg.png   Burkner Fig. 2 analogue: simulated EEG per patient, word-locked average for low vs high surprisal, for every generator
  rec_snr.png       Burkner Fig. 5 analogue: recovery against SNR for the seven models (A: lines, B: dot-and-interval ordered by performance)
  rec_learning.png  learning evolution: held-out log-lik (minus mTRF) of the seven models vs recording length and vs number of patients
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GEN = ["mTRF", "A-C1", "A-C2", "BM-C1", "BM-C2", "BSE-C1", "BSE-C2"]
COL = {"mTRF": "#7f7f7f", "A-C1": "#8c564b", "A-C2": "#d62728", "BM-C1": "#1f77b4", "BM-C2": "#17becf", "BSE-C1": "#2ca02c", "BSE-C2": "#bcbd22"}


def load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            line = line.strip()
            if line.startswith("{"):
                rows.append(json.loads(line))
    return rows


def is_main(r, ref):
    return (r["n_times"] == ref["n_times"] and r["fit_patients"] == r["n_patients"] and r["frac_train"] == 1.0
            and abs(r["snr"] - ref["snr"]) < 1e-9)


def wilson(k, n, z=1.645):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _confusion_rgb(M):
    """Green = recovered the right model (diagonal), red = confused with another model (off-diagonal); intensity = probability."""
    g, r = plt.cm.Greens, plt.cm.Reds
    img = np.ones(M.shape + (4,))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = float(np.clip(M[i, j], 0, 1))
            img[i, j] = (g if i == j else r)(0.08 + 0.85 * v)
    return img


def _text_on(im, v):
    """Black or white text, whichever reads on the actual colour of the cell (also for reversed colour maps)."""
    r, g, b, _ = im.cmap(im.norm(v))
    return "k" if 0.299 * r + 0.587 * g + 0.114 * b > 0.45 else "w"


def _heat(ax, M, txt, title, vmin=0, vmax=1, cmap="viridis", confusion=False, fs=6.5):
    im = ax.imshow(_confusion_rgb(M), vmin=0, vmax=1) if confusion else ax.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(7)); ax.set_xticklabels(GEN, rotation=45, ha="right"); ax.set_yticks(range(7)); ax.set_yticklabels(GEN)
    ax.set_xlabel("data-generating process"); ax.set_ylabel("fitting model"); ax.set_title(title, fontsize=10)
    for i in range(7):
        for j in range(7):
            if txt[i][j]:
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=fs, color=("w" if M[i, j] > 0.6 else "k") if confusion else _text_on(im, M[i, j]))
    for k in range(7):
        ax.add_patch(plt.Rectangle((k - .5, k - .5), 1, 1, fill=False, ec="k" if confusion else "w", lw=1.5))
    return im


def pick_main(rows):
    """The configuration with the most rows at the default size is the 'main' matrix."""
    from collections import Counter
    c = Counter((r["n_times"], round(r["snr"], 6)) for r in rows if r["fit_patients"] == r["n_patients"] and r["frac_train"] == 1.0)
    (nt, snr), _ = c.most_common(1)[0]
    return {"n_times": nt, "snr": snr}


def fig_matrix(rows, out, ref, tag=None):
    main = [r for r in rows if is_main(r, ref)]
    W = np.full((7, 7), np.nan); Wp = np.full((7, 7), np.nan); T = [[""] * 7 for _ in range(7)]; Tp = [[""] * 7 for _ in range(7)]
    D = np.full((7, 7), np.nan)
    for j, g in enumerate(GEN):
        rg = [r for r in main if r["gen"] == g]
        n = len(rg)
        if n == 0:
            continue
        for i, m in enumerate(GEN):
            k = sum(r["winner_argmax"] == m for r in rg); kp = sum(r["winner_parsimony"] == m for r in rg)
            W[i, j], Wp[i, j] = k / n, kp / n
            lo, hi = wilson(k, n); T[i][j] = f"{k / n:.2f}\n[{lo:.2f},{hi:.2f}]"
            lo, hi = wilson(kp, n); Tp[i][j] = f"{kp / n:.2f}\n[{lo:.2f},{hi:.2f}]"
            ds = [max(x["fitters"][q]["heldout_ll"] for q in GEN if q in x["fitters"]) - x["fitters"][m]["heldout_ll"] for x in rg if m in x["fitters"]]
            D[i, j] = np.mean(ds) * 1e3 if ds else np.nan
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.4))
    _heat(ax[0], np.nan_to_num(W), T, f"P(fitter wins | generator)  - argmax held-out log-lik\n(n = {len(main)} datasets, " + (tag if tag else f"snr {ref['snr']}, {ref['n_times']} samples") + ")", confusion=True)
    im = _heat(ax[1], np.nan_to_num(Wp), Tp, "same, parsimony rule: simplest model within 1 SE of the best", confusion=True)
    fig.suptitle("7 x 7 model-recovery matrix (columns sum to 1): GREEN diagonal = the right model was recovered, RED = confused with another model", y=0.99)
    fig.savefig(os.path.join(out, "rec_matrix.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = _heat(ax, np.nan_to_num(D), [[f"{D[i, j]:.2f}" if np.isfinite(D[i, j]) else "" for j in range(7)] for i in range(7)],
               "mean gap to the best fitter in held-out log-lik, x1e-3 nats/sample\n(0 = this fitter is always the best)", vmin=0, vmax=max(np.nanmax(D), 1e-6), cmap="magma_r", fs=9)
    fig.colorbar(im, shrink=0.7); fig.savefig(os.path.join(out, "rec_delta.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
    return main


def fig_shape(main, out):
    R = np.full((7, 7), np.nan)
    for j, g in enumerate(GEN):
        rg = [r for r in main if r["gen"] == g]
        for i, m in enumerate(GEN):
            cs = []
            for r in rg:
                if m not in r["fitters"]:
                    continue
                t = np.array(r["truth"]["h"]); f = np.array(r["fitters"][m]["h"])
                # shapes only: least-squares rescale per z-row is NOT applied; correlation of the whole surface (all z, all lags)
                if np.std(f) > 0 and np.std(t) > 0:
                    cs.append(np.corrcoef(t.ravel(), f.ravel())[0, 1])
            if cs:
                R[i, j] = np.mean(cs)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = _heat(ax, np.nan_to_num(R), [[f"{R[i, j]:.2f}" if np.isfinite(R[i, j]) else "" for j in range(7)] for i in range(7)],
               "correlation of the modulation h(z=+2)-h(z=-1): fitted vs TRUE", vmin=0.0, vmax=1.0, cmap="viridis")
    fig.colorbar(im, shrink=0.7); fig.savefig(os.path.join(out, "rec_shape.png"), dpi=130, bbox_inches="tight"); plt.close(fig)


def _scale(r, m):
    """One least-squares factor per (dataset, model): the models fit standardised y, so only SHAPE is compared (amplitude errors are hidden)."""
    t = np.array(r["truth"]["h"]).ravel(); f = np.array(r["fitters"][m]["h"]).ravel()
    return float(t @ f / (f @ f)) if f @ f > 0 else 1.0


def fig_overlay(main, out):
    zrows = [0, 2, 3]                                   # z = -1, +1, +2
    fig, ax = plt.subplots(len(zrows), 7, figsize=(22, 8), sharex=True)
    for j, g in enumerate(GEN):
        rg = [r for r in main if r["gen"] == g]
        if not rg:
            continue
        taus = np.array(rg[0]["truth"]["taus"]); zs = rg[0]["truth"]["z"]
        T = np.mean([r["truth"]["h"] for r in rg], 0)
        for a_i, zi in enumerate(zrows):
            a = ax[a_i, j]; a.plot(taus, T[zi], "k", lw=3, alpha=0.6, label="truth")
            for m in GEN:
                hs = [np.array(r["fitters"][m]["h"])[zi] * _scale(r, m) for r in rg if m in r["fitters"]]
                if hs:
                    a.plot(taus, np.mean(hs, 0), color=COL[m], lw=1.2, label=m)
            if a_i == 0:
                a.set_title(f"data from {g}", fontsize=10)
            if j == 0:
                a.set_ylabel(f"h(tau | z={zs[zi]:+.0f})")
            if a_i == len(zrows) - 1:
                a.set_xlabel("lag (ms)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, frameon=False); fig.suptitle("Same-shape overlay: truth vs the seven fitted responses (mean over seeds; each fit rescaled by ONE least-squares factor, so shape only)", y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97)); fig.savefig(os.path.join(out, "rec_overlay.png"), dpi=120, bbox_inches="tight"); plt.close(fig)


def fig_learning(rows, out, ref):
    lrn = [r for r in rows if r["fit_patients"] != r["n_patients"] or r["frac_train"] != 1.0 or r["n_times"] != ref["n_times"]]
    if not lrn:
        return
    gens = [g for g in GEN if any(r["gen"] == g for r in lrn)]            # only generators that were run for the learning block (no empty panels)
    fig, ax = plt.subplots(2, len(gens), figsize=(3.6 * len(gens), 6.5), squeeze=False)
    for j, g in enumerate(gens):
        for row_i, (key, xs) in enumerate((("n_times", "recording length (samples)"), ("fit_patients", "patients in the fit"))):
            ax_ = ax[row_i, j]
            rg = [r for r in rows if r["gen"] == g and (
                (key == "n_times" and r["fit_patients"] == r["n_patients"] and r["frac_train"] == 1.0) or
                (key == "fit_patients" and r["n_times"] == ref["n_times"] and r["frac_train"] == 1.0))]
            for m in GEN:
                xv = sorted({r[key] if key == "n_times" else r["fit_patients"] for r in rg})
                ys = []
                for x in xv:
                    d = [r["fitters"][m]["heldout_ll"] - r["fitters"]["mTRF"]["heldout_ll"] for r in rg
                         if (r[key] if key == "n_times" else r["fit_patients"]) == x and m in r["fitters"] and "mTRF" in r["fitters"]]
                    ys.append(np.mean(d) * 1e3 if d else np.nan)
                if len(xv) > 1:
                    ax_.plot(xv, ys, "o-", color=COL[m], lw=1.3, ms=3, label=m)
            ax_.set_xlabel(xs, fontsize=8)
            if j == 0:
                ax_.set_ylabel("held-out ll minus mTRF (x1e-3)")
            if row_i == 0:
                ax_.set_title(f"data from {g}", fontsize=9)
    h, l = ax[0, 0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="lower center", ncol=7, frameon=False)
    fig.suptitle("Learning evolution (FIXED held-out block and patients): gain over the mTRF with more training data / more fitted patients", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97)); fig.savefig(os.path.join(out, "rec_learning.png"), dpi=120, bbox_inches="tight"); plt.close(fig)


def fig_homog(rows, out):
    """Does the standard mTRF win when it IS the true model (data with NO surprisal effect and IDENTICAL patients)?  Win rate per fitter."""
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a_, key, ttl in ((ax[0], "winner_argmax", "argmax held-out log-lik"), (ax[1], "winner_parsimony", "parsimony rule (simplest within 1 SE)")):
        w = [np.mean([r[key] == m for r in rows]) for m in GEN]
        a_.bar(range(7), w, color=[COL[m] for m in GEN]); a_.set_xticks(range(7)); a_.set_xticklabels(GEN, rotation=45, ha="right"); a_.set_title(ttl, fontsize=9)
    ax[0].set_ylabel(f"P(fitter wins), n = {len(rows)} datasets")
    fig.suptitle("Sanity check: data from the mTRF with IDENTICAL patients - the group mTRF is the true model here", y=1.02)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rec_homog.png"), dpi=130, bbox_inches="tight"); plt.close(fig)


def _cell(rows, g, m, fn):
    v = [fn(r["fitters"][m], r) for r in rows if r["gen"] == g and m in r["fitters"]]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return v


def _shape_corr(f, r):
    """Shape recovery of the MODULATION: corr( h(tau|z=+2) - h(tau|z=-1) fitted , true ). Undefined when the truth has no effect (mTRF generator);
    0 for a fitter with no modulation term. (The baseline shape is recovered by every model and would saturate the metric.)"""
    T = np.array(r["truth"]["h"]); H = np.array(f["h"]); t = T[3] - T[0]; h = H[3] - H[0]
    if t.std() < 1e-9:
        return None
    return float(np.corrcoef(t, h)[0, 1]) if h.std() > 1e-9 else 0.0


def fig_triple(rows, main, out, allrows, rhat=True, name="rec_triple.png"):
    P = np.full((7, 7), np.nan); S = np.full((7, 7), np.nan); R = np.full((7, 7), np.nan); SP = np.full(7, np.nan)
    for i, g in enumerate(GEN):
        for j, m in enumerate(GEN):
            v = _cell(main, g, m, lambda f, r: f["pearson"] if "pearson" in f else None)
            P[i, j] = np.mean(v) if v else np.nan
            v = _cell(main, g, m, _shape_corr); S[i, j] = np.mean(v) if v else np.nan
            if m == "mTRF" and g != "mTRF":      # no modulation term: shape recovery is not defined (not "0")
                S[i, j] = np.nan
            if g == "mTRF":                      # no true effect: report SPURIOUS modulation instead = RMS(fitted contrast) / RMS(baseline response)
                sp_ = _cell(main, g, m, lambda f, r: float(np.sqrt(np.mean((np.array(f["h"])[3] - np.array(f["h"])[0]) ** 2)) / max(np.sqrt(np.mean(np.array(f["h"])[1] ** 2)), 1e-12)))
                SP[j] = np.mean(sp_) if sp_ else np.nan
            v = _cell(allrows, g, m, lambda f, r: (f.get("nuts") or {}).get("max_rhat")); R[i, j] = np.max(v) if v else np.nan
    panels = [(P, "held-out Pearson r (mean over datasets; green = better)", {"cmap": "RdYlGn"}),
              (R, "worst R-hat over the hyperparameters\n(NUTS; green <= 1.01 < red, hatched = above 1.01; blank = not sampled)", {"vmin": 1.0, "vmax": 1.05, "cmap": "RdYlGn_r"}),
              (S, "shape recovery: corr of h(z=+2)-h(z=-1), fitted vs true\nmTRF column = n/a (no modulation term);\ntop row = no true effect: shows SPURIOUS modulation (fraction of baseline, 0 = ideal)", {"vmin": 0.0, "vmax": 1.0, "cmap": "RdYlGn"})]
    if not rhat:
        panels = [panels[0], panels[2]]
    fig, ax = plt.subplots(1, len(panels), figsize=(21 if rhat else 14.5, 6.6))
    for a, (M, ttl, kw) in zip(np.atleast_1d(ax), panels):
        kw = dict(kw); kw.setdefault("cmap", "RdYlGn")
        vmin = kw.pop("vmin", np.nanmin(M) if np.isfinite(M).any() else 0); vmax = kw.pop("vmax", np.nanmax(M) if np.isfinite(M).any() else 1)
        cm = plt.get_cmap(kw["cmap"]).copy(); cm.set_bad("0.85")
        im = a.imshow(np.ma.masked_invalid(M), vmin=vmin, vmax=vmax, cmap=cm)
        a.set_xticks(range(7)); a.set_xticklabels(GEN, rotation=45, ha="right"); a.set_yticks(range(7)); a.set_yticklabels(GEN)
        a.set_xlabel("fitting model"); a.set_ylabel("data-generating process"); a.set_title(ttl, fontsize=10)
        for i in range(7):
            for j in range(7):
                if np.isfinite(M[i, j]):
                    a.text(j, i, f"{M[i, j]:.3f}" if M is not S else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="k")
                    if M is R and M[i, j] > 1.01:
                        a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", ec="k", lw=0))
            a.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, ec="k", lw=1.5))
        if M is S:
            for j in range(7):
                if np.isfinite(SP[j]):
                    a.text(j, 0, f"spurious\n{SP[j]:.2f}", ha="center", va="center", fontsize=7.5, color="0.25")
            for i in range(1, 7):
                a.text(0, i, "n/a", ha="center", va="center", fontsize=8, color="0.35")
        fig.colorbar(im, ax=a, shrink=0.75)
    fig.suptitle("Full 7 x 7 comparison (diagonal = fitting the generating model)", y=1.0)
    fig.savefig(os.path.join(out, name), dpi=130, bbox_inches="tight"); plt.close(fig)


def fig_verdict(main, out, shape_thr=0.9, dr_thr=0.01, spur_thr=0.05, name="rec_verdict.png"):
    """Recovery verdict per (generator, fitter): the share of datasets in which the fitter RECOVERED the generating response =
    (modulation shape corr >= shape_thr, or spurious modulation <= spur_thr when the truth has no effect) AND (held-out Pearson within dr_thr of the best fitter on that dataset).
    The thresholds are a choice, stated on the figure."""
    V = np.full((7, 7), np.nan); T = [[""] * 7 for _ in range(7)]
    for i, g in enumerate(GEN):
        rg = [r for r in main if r["gen"] == g]
        for j, m in enumerate(GEN):
            ok = []
            for r in rg:
                if m not in r["fitters"] or any(q not in r["fitters"] for q in GEN):
                    continue
                best = max(r["fitters"][q]["pearson"] for q in GEN)
                f = r["fitters"][m]; good_r = best - f["pearson"] <= dr_thr
                H = np.array(f["h"]); Tt = np.array(r["truth"]["h"])
                if (Tt[3] - Tt[0]).std() < 1e-9:     # no true effect
                    sp = float(np.sqrt(np.mean((H[3] - H[0]) ** 2)) / max(np.sqrt(np.mean(H[1] ** 2)), 1e-12)); good_s = sp <= spur_thr
                else:
                    sc = _shape_corr(f, r); good_s = (sc is not None) and sc >= shape_thr
                ok.append(good_r and good_s)
            if ok:
                V[i, j] = np.mean(ok); T[i][j] = f"{int(round(sum(ok)))}/{len(ok)}"
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("rg", ["#c0392b", "#f3b0a6", "#f6f1d8", "#a9d9a0", "#1e8449"])
    fig, a = plt.subplots(figsize=(8.2, 6.4))
    im = a.imshow(np.nan_to_num(V), vmin=0, vmax=1, cmap=cmap)
    a.set_xticks(range(7)); a.set_xticklabels(GEN, rotation=45, ha="right"); a.set_yticks(range(7)); a.set_yticklabels(GEN)
    a.set_xlabel("fitting model"); a.set_ylabel("data-generating process")
    a.set_title(f"Recovered? share of datasets where the fit recovers the generating response\n(shape corr >= {shape_thr:g} [spurious <= {spur_thr:g} if no effect] and held-out r within {dr_thr:g} of the best fit)", fontsize=9)
    for i in range(7):
        for j in range(7):
            if T[i][j]:
                a.text(j, i, T[i][j], ha="center", va="center", fontsize=10, color="k" if 0.2 < V[i, j] < 0.8 else ("w" if V[i, j] >= 0.8 else "k"))
        a.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, ec="k", lw=1.8))
    fig.colorbar(im, ax=a, shrink=0.75, label="share of datasets recovered")
    fig.savefig(os.path.join(out, name), dpi=130, bbox_inches="tight"); plt.close(fig)
    return V


def fig_m0(main, out):
    """mTRF differs from the others in TWO ways (no surprisal term, no patient hierarchy). M0 = hierarchical GP without a surprisal term (diagnostic)."""
    rg = [r for r in main if "M0" in r["fitters"]]
    if not rg:
        return
    gens = [g for g in GEN if any(r["gen"] == g for r in rg)]
    fig, ax = plt.subplots(figsize=(9, 4.5)); names = [m for m in ("mTRF", "M0", "A-C2", "BM-C1", "BM-C2") if all(m in r["fitters"] for r in rg)]
    w = 0.8 / len(names)
    for k, m in enumerate(names):
        mu, se = [], []
        for g in gens:
            d = np.array([(r["fitters"][m]["heldout_ll"] - r["fitters"]["M0"]["heldout_ll"]) * 1e3 for r in rg if r["gen"] == g])
            mu.append(d.mean()); se.append(d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0)
        ax.bar(np.arange(len(gens)) + k * w, mu, w, yerr=se, label=m, color=COL.get(m, "#555"))
    ax.set_xticks(np.arange(len(gens)) + 0.4 - w / 2); ax.set_xticklabels(gens); ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("held-out ll minus M0 (x1e-3 nats/sample)"); ax.legend(frameon=False, ncol=len(names))
    ax.set_title("Is mTRF losing because it has no surprisal term, or because it has no patient hierarchy? (M0 = hierarchical, no surprisal)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rec_m0.png"), dpi=120); plt.close(fig)


def fig_models(main, out, gen="BM-C2"):
    rg = [r for r in main if r["gen"] == gen and "h_patients_z0_z1" in next(iter(r["fitters"].values()))]
    if not rg:
        return
    r = rg[0]; taus = np.array(r["truth"]["taus"]); zs = r["truth"]["z"]
    fig, ax = plt.subplots(2, 7, figsize=(22, 6.2), sharex=True)
    cols = plt.cm.tab10(np.arange(10))
    for j, m in enumerate(GEN):
        f = r["fitters"].get(m)
        if f is None:
            continue
        for i, (zi, zlab) in enumerate(((1, 0.0), (2, 1.0))):
            a = ax[i, j]
            sc = _scale(r, m)
            for q, h in enumerate(f["h_patients_z0_z1"][i]):
                a.plot(taus, np.array(h) * sc, color=cols[q % 10], lw=0.8, alpha=0.8)
            a.fill_between(taus, np.array(f["h_lo"][zi]) * sc, np.array(f["h_hi"][zi]) * sc, color="k", alpha=0.18, lw=0)
            a.plot(taus, np.array(f["h"][zi]) * sc, "k", lw=2); a.plot(taus, r["truth"]["h"][zi], "k--", lw=1)
            if i == 0:
                a.set_title(m, fontsize=11)
            if j == 0:
                a.set_ylabel(f"response, z = {zlab:+.0f}")
            if i == 1:
                a.set_xlabel("lag (ms)")
    fig.suptitle(f"What each model fits (data from {gen}, seed {r['seed']}): patient curves in colour, population mean + 90 % band in black, truth dashed", y=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rec_models.png"), dpi=120, bbox_inches="tight"); plt.close(fig)


def fig_sim_eeg(out, seed=0, n_patients=4, n_times=24000, snr=0.1, n_electrodes=128, common_frac=0.5, electrode_shift_sd=10.0, c2_strength=1.0):
    from .generators import simulate
    fig, ax = plt.subplots(7, n_patients, figsize=(3.3 * n_patients, 11), sharex=True)
    k0, k1 = 20, 80
    for gi, g in enumerate(GEN):
        taus, H, pats = simulate(g, seed, n_patients=n_patients, n_electrodes=n_electrodes, n_times=n_times, snr=snr,
                                 common_frac=common_frac if n_electrodes > 8 else 0.0, electrode_shift_sd=electrode_shift_sd if n_electrodes > 8 else 0.0, c2_strength=c2_strength)
        for q, p in enumerate(pats):
            y = p["y"].mean(0); on, z = p["onsets"], p["z"]
            lo, hi = np.quantile(z, [1 / 3, 2 / 3]); a = ax[gi, q]
            for sel, col in ((z <= lo, "#d95f02"), (z >= hi, "#1b9e77")):
                ep = np.array([y[o - k0:o + k1 + 1] - y[o - k0:o].mean() for o in on[sel] if o - k0 >= 0 and o + k1 + 1 < len(y)])
                m = ep.mean(0); se = ep.std(0) / np.sqrt(len(ep)); t = (np.arange(-k0, k1 + 1)) * 10
                a.plot(t, m, color=col, lw=1.1); a.fill_between(t, m - se, m + se, color=col, alpha=0.25, lw=0)
            a.axvline(250, color="k", ls="--", lw=0.5); a.axvline(600, color="k", ls="--", lw=0.5)    # decomposition window
            if gi == 0:
                a.set_title(f"patient {q + 1}", fontsize=9)
            if q == 0:
                a.set_ylabel(g)
    ax[-1, 0].set_xlabel("time from word onset (ms)")
    fig.suptitle(f"Simulated EEG (mean of {n_electrodes} electrodes, SNR {snr} per electrode), word-locked average +/- 1 SE: high surprisal (green) vs low (orange); rows = data-generating model", y=0.995)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rec_sim_eeg.png"), dpi=110, bbox_inches="tight"); plt.close(fig)


def fig_snr(rows, out):
    base = [r for r in rows if r["fit_patients"] == r["n_patients"] and r["frac_train"] == 1.0 and "pearson" in next(iter(r["fitters"].values()), {})]
    snrs = sorted({round(r["snr"], 6) for r in base})
    if len(snrs) < 2:
        return
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(16, 9)); gs = fig.add_gridspec(2, len(snrs), height_ratios=[1, 1])
    axA = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1:])]
    # A: shape recovery and held-out Pearson versus SNR (median over generators and seeds)
    for k, (fn, ttl) in enumerate(((_shape_corr, "modulation-shape recovery (corr with truth)"), (lambda f, r: f["pearson"], "held-out Pearson r"))):
        a = fig.add_subplot(gs[0, 0 if k == 0 else 1:2 if k == 0 else len(snrs)]) if False else axA[k] if k < 2 else None
        for m in GEN:
            y = [np.median([fn(r["fitters"][m], r) for r in base if round(r["snr"], 6) == sn and m in r["fitters"] and fn(r["fitters"][m], r) is not None] or [np.nan]) for sn in snrs]
            a.plot(snrs, y, "o-", color=COL[m], label=m, lw=1.4, ms=4)
        a.set_xscale("log"); a.set_xlabel("SNR"); a.set_ylabel(ttl); a.set_title("AB"[k] + "  " + ttl, loc="left", fontsize=10)
    axA[1].legend(ncol=1, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    # B: Delta Pearson versus the best fitter in the dataset, per SNR, ordered by mean performance (Burkner Fig. 5B)
    delta = {m: {sn: [] for sn in snrs} for m in GEN}
    for r in base:
        best = max(r["fitters"][q]["pearson"] for q in GEN if q in r["fitters"])
        for m, f in r["fitters"].items():
            if m in delta:
                delta[m][round(r["snr"], 6)].append(f["pearson"] - best)
    order = sorted(GEN, key=lambda m: -np.mean([np.mean(v) for v in delta[m].values() if v]))
    for k, sn in enumerate(snrs):
        a = fig.add_subplot(gs[1, k])
        for yi, m in enumerate(order):
            v = np.array(delta[m][sn])
            if len(v) == 0:
                continue
            bs = [np.mean(rng.choice(v, len(v))) for _ in range(500)]
            a.errorbar(v.mean(), yi, xerr=[[v.mean() - np.percentile(bs, 5)], [np.percentile(bs, 95) - v.mean()]], fmt="o", color=COL[m], capsize=2)
        a.axvline(0, color="k", ls="--", lw=0.6); a.set_yticks(range(len(order))); a.set_yticklabels(order if k == 0 else [])
        a.set_title(f"C  SNR = {sn:g} (per electrode)", loc="left", fontsize=10); a.set_xlabel("held-out Pearson r - best model of that dataset")
    fig.suptitle("Recovery against signal-to-noise for the seven models (all generators pooled)", y=0.995)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rec_snr.png"), dpi=120, bbox_inches="tight"); plt.close(fig)


def dedupe(rows):
    """Merge rows that are the SAME simulated dataset (same generator, seed, SNR, size, electrodes, pooling, C2 strength): different jobs may have fitted
    different model subsets (plain run, NUTS rerun, the M0 diagnostic).  Union of the fitters (a fit with NUTS information wins), then the winners are
    recomputed over the seven core models."""
    from .run import winners
    groups = {}
    for r in rows:
        key = (r["gen"], r["seed"], round(r["snr"], 6), r["n_times"], r["fit_patients"], r["frac_train"], r["n_patients"], r["n_electrodes"],
               r.get("pool", "sum"), r.get("c2_strength", 1.0), r.get("c2_mode", "all"), r.get("sim_max_times"), r.get("task"), r.get("patient_scale", 1.0))
        groups.setdefault(key, []).append(r)
    out = []
    for rs in groups.values():
        rs = sorted(rs, key=lambda r: -len(r["fitters"])); base = dict(rs[0]); fit = dict(base["fitters"])
        for r in rs:
            for m, f in r["fitters"].items():
                if m not in fit or (f.get("nuts") and not fit[m].get("nuts")):
                    fit[m] = f
        base["fitters"] = fit
        core = {m: fit[m]["per_patient_ll"] for m in GEN if m in fit}
        if len(core) >= 2:
            base["winner_argmax"], base["winner_parsimony"] = winners(core)
        out.append(base)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="results/recovery/*.jsonl")
    ap.add_argument("--out", default="figures/recovery")
    ap.add_argument("--no-sim", action="store_true", help="skip the simulated-EEG figure")
    ap.add_argument("--c2_strength", type=float, default=1.0, help="use rows simulated with this C2 interaction strength")
    ap.add_argument("--electrodes", type=int, default=None, help="use only rows with this number of simulated electrodes (default: the most common)")
    a = ap.parse_args(argv)
    rows = dedupe(load(a.glob)); nuts_rows = []
    if rows:
        from collections import Counter
        E = a.electrodes or Counter(r["n_electrodes"] for r in rows).most_common(1)[0][0]
        rows = [r for r in rows if r["n_electrodes"] == E]
        if E > 8:                                  # many electrodes: only the electrode-MEAN fit is valid with shared noise (the summed one is over-confident)
            rows = [r for r in rows if r.get("pool", "sum") == "mean"]
        # R-hat comes from the NUTS block (run once, at the default c2_strength): keep those rows whatever strength the matrix is drawn at
        nuts_rows = [r for r in rows if any(f.get("nuts") for f in r["fitters"].values())]
        homog = [r for r in rows if r.get("patient_scale", 1.0) == 0.0 and r["gen"] == "mTRF"]
        rows = [r for r in rows if abs(r.get("c2_strength", 1.0) - a.c2_strength) < 1e-9 and r.get("patient_scale", 1.0) == 1.0]
        print(f"NUTS (R-hat) cells found: {sum(1 for r in nuts_rows for f in r['fitters'].values() if f.get('nuts'))} in {len(nuts_rows)} datasets"
              f" (c2_strength {sorted(set(r.get('c2_strength', 1.0) for r in nuts_rows))})")
        print(f"using rows with {E} simulated electrodes, c2_strength {a.c2_strength}")
    if not rows:
        raise SystemExit(f"no rows in {a.glob}")
    os.makedirs(a.out, exist_ok=True)
    ref = pick_main(rows)
    main_rows = fig_matrix(rows, a.out, ref); fig_shape(main_rows, a.out); fig_overlay(main_rows, a.out); fig_learning(rows, a.out, ref)
    fig_triple(rows, main_rows, a.out, nuts_rows, rhat=(float(a.c2_strength) == 1.0)); fig_verdict(main_rows, a.out); fig_models(main_rows, a.out); fig_snr(rows, a.out); fig_m0(main_rows, a.out); fig_homog(homog, a.out)
    if not a.no_sim:
        fig_sim_eeg(a.out, n_electrodes=a.electrodes, c2_strength=a.c2_strength)
    print(f"{len(rows)} rows ({len(main_rows)} in the main matrix: n_times {ref['n_times']}, snr {ref['snr']}) -> {a.out}")


if __name__ == "__main__":
    main()