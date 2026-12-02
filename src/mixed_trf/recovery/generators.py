"""Seven generators for the 7 x 7 model-recovery matrix (docs: Project Proix / Equations, Sec. 2.4, 5.3, 5.4, 6).

All generators return the population response function H(tau, z) (z = z-scored surprisal) on a fine z grid, so the SAME simulator
code produces data for every column of the matrix; patients then get a random gain and latency offset (a deviation none of the
fitters is told about).

    mTRF   H = h0(tau)                                        (no surprisal effect)
    A-C1   H = h0(tau) * (1 + kappa z)                        (shape frozen, amplitude moves)
    A-C2   H = Phi (mu + z beta), beta free                   (raised-cosine basis, shape moves)
    BM-C1  H = h0 + z h1,      h0, h1 ~ GP(Matern52)          (surprisal rides on the mean)
    BSE-C1 same with squared-exponential kernel
    BM-C2  H = h0 + z h1 + u(tau, z),  u(.,z) = sd exp(gamma z) chol K(ell exp(delta z)) xi    (surprisal changes the kernel)
    BSE-C2 same with squared-exponential kernel
In C2 the shared white-noise xi makes u continuous in z, and the length scale / amplitude move with z as in Sec. 5.4 (delta, gamma).
The fitters never see this form: B-C2 fits a GP surface over (tau, z).
"""
from __future__ import annotations

import numpy as np

from ..models.basis import make_raised_cosine_basis
from ..simulation.events import make_noise, make_words
from ..simulation.templates import DT, effect_for, erp

GENERATORS = ["mTRF", "A-C1", "A-C2", "BM-C1", "BM-C2", "BSE-C1", "BSE-C2"]
Z_GRID = np.linspace(-2.5, 5.0, 61)


def _kern(kind, taus, ell):
    r = np.abs(taus[:, None] - taus[None, :]) / ell
    if kind == "M":
        s5 = np.sqrt(5.0) * r
        K = (1 + s5 + 5.0 / 3.0 * r ** 2) * np.exp(-s5)
    else:
        K = np.exp(-0.5 * r ** 2)
    return K + (1e-4 if kind == "SE" or kind == "S" else 1e-6) * np.eye(len(taus))


def true_surface(gen, taus, seed, *, ell=60.0, sd0=0.25, sd1=0.12, sdu=0.12, kappa=0.35, delta=-0.35, gamma=0.25, c2_strength=1.0, c2_mode="all"):
    """H[z_index, lag] on Z_GRID. Seeded by the generator NAME (not list position)."""
    rng = np.random.default_rng([seed, sum(map(ord, gen))])
    base = erp(taus, 0.0, effect_for("null"))
    Z = Z_GRID
    L = len(taus)
    if gen == "mTRF":
        return np.tile(base, (len(Z), 1))
    if gen == "A-C1":
        return base[None, :] * (1.0 + kappa * Z[:, None])
    if gen == "A-C2":
        Phi = make_raised_cosine_basis(n_basis=20, tau_max=float(taus.max()), c=5.0).eval(taus)
        pinv = np.linalg.pinv(Phi)
        eff = effect_for("all")
        mu = pinv @ base
        beta = pinv @ ((erp(taus, 1.0, eff) - erp(taus, -1.0, eff)) / 2)
        return np.array([Phi @ (mu + z * beta) for z in Z])
    kind = "M" if gen.startswith("BM") else "SE"
    K = _kern(kind, taus, ell)
    C = np.linalg.cholesky(K)
    h0 = base + sd0 * C @ rng.normal(size=L)
    h1 = sd1 * C @ rng.normal(size=L)
    H = h0[None, :] + Z[:, None] * h1[None, :]
    if gen.endswith("C2"):
        if c2_mode == "size":
            sdu = sdu * c2_strength
        else:
            sdu, delta, gamma = sdu * c2_strength, delta * c2_strength, gamma * c2_strength     # c2_strength > 1: a bigger, more clearly non-linear surprisal-by-shape interaction
        xi = rng.normal(size=L)
        for i, z in enumerate(Z):
            Cz = np.linalg.cholesky(_kern(kind, taus, ell * np.exp(delta * z)))
            H[i] += sdu * np.exp(gamma * z) * (Cz @ xi)
    return H


def simulate(gen, seed, *, n_patients=8, n_electrodes=4, n_times=24000, snr=0.1, L=81, surface_seed=None, common_frac=0.0, electrode_shift_sd=0.0, c2_strength=1.0, patient_scale=1.0, c2_mode="all"):
    """Returns taus, truth surface H (len(Z_GRID), L), and per-patient dicts {onsets, z, y (E, n_times)}.
    SNR is PER ELECTRODE.  With independent noise (common_frac = 0) pooling E electrodes that share one TRF multiplies the effective SNR by ~E;
    for realistic many-electrode data use common_frac ~ 0.5 (noise shared by all electrodes of a patient: pooling then gains at most 1/common_frac)
    and electrode_shift_sd ~ 10 ms (each electrode's response is delayed by its own N(0, sd) latency, on top of its random gain)."""
    taus = np.arange(L) * DT
    H = true_surface(gen, taus, seed if surface_seed is None else surface_seed, c2_strength=c2_strength, c2_mode=c2_mode)
    rng = np.random.default_rng([seed, 7919 + sum(map(ord, gen))])
    patients = []
    for p in range(n_patients):
        w = make_words(n_times, rng)
        p_scale, p_shift = np.exp(rng.normal(0, 0.15 * patient_scale)), rng.normal(0, 8.0 * patient_scale)   # patient_scale 0 = identical patients (the standard group mTRF is then the TRUE model)
        zi = np.clip(w["z"], Z_GRID[0], Z_GRID[-1])
        # H_z (n_words, L) by linear interpolation in z, then latency offset by interpolation in tau
        j = np.clip(np.searchsorted(Z_GRID, zi) - 1, 0, len(Z_GRID) - 2)
        f = ((zi - Z_GRID[j]) / (Z_GRID[j + 1] - Z_GRID[j]))[:, None]
        Hw = (1 - f) * H[j] + f * H[j + 1]
        if abs(p_shift) > 1e-9:
            Hw = np.array([np.interp(taus - p_shift, taus, h, left=0.0, right=0.0) for h in Hw])
        Hw = Hw * p_scale
        sig = np.zeros(n_times)
        for k in range(L):
            idx = w["onsets"] + k
            ok = idx < n_times
            sig += np.bincount(idx[ok], weights=Hw[ok, k], minlength=n_times)
        common = make_noise(n_times, rng, "white")
        t_ax = np.arange(n_times, dtype=float)
        ys = []
        for e in range(n_electrodes):
            es = np.exp(rng.normal(0, 0.25))
            se = sig if electrode_shift_sd <= 0 else np.interp(t_ax - rng.normal(0, electrode_shift_sd) / DT, t_ax, sig, left=0.0, right=0.0)
            nz = np.sqrt(1 - common_frac) * make_noise(n_times, rng, "white") + np.sqrt(common_frac) * common
            nz = nz / nz.std() * np.sqrt(se.var() * es ** 2 / snr)
            ys.append(es * se + nz)
        patients.append({"onsets": w["onsets"], "z": w["z"], "y": np.array(ys)})
    return taus, H, patients
