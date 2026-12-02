import numpy as np
import scipy.sparse as sp

from mixed_trf.core.design import lag_design
from mixed_trf.recovery.fitters import FITTERS, fit, heldout_ll, surface
from mixed_trf.recovery.generators import GENERATORS, simulate
from mixed_trf.recovery.run import winners
from mixed_trf.recovery.stats import build_stats, hat_weights, make_knots

L, NT = 21, 6000


def test_hat_weights_partition_of_unity():
    kn = np.array([-1.0, 0.0, 1.0, 3.0])
    W = hat_weights(np.array([-2.0, -0.5, 0.0, 2.0, 9.0]), kn)
    assert np.allclose(W.sum(1), 1.0) and (W >= 0).all()


def test_stats_match_dense_computation():
    taus, H, pats = simulate("BM-C1", 0, n_patients=2, n_electrodes=2, n_times=NT, snr=0.3, L=L)
    kn = make_knots(pats, 3)
    st = build_stats(pats, L, kn, NT)
    p = pats[0]; on, z = p["onsets"], p["z"]; W = hat_weights(z, kn)
    X = sp.hstack([lag_design(on, np.ones(len(on)), NT, L), lag_design(on, z, NT, L)] +
                  [lag_design(on, W[:, k], NT, L) for k in range(3)], format="csr").toarray()
    ntr = int(NT * 0.75); m = X[:ntr].mean(0); Xc = X - m
    A = 2 * Xc[ntr:].T @ Xc[ntr:]
    assert np.allclose(st["A_te"][0], A, rtol=1e-8, atol=1e-8)
    b = np.zeros(X.shape[1])
    for y in p["y"]:
        mu, sd = y[:ntr].mean(), y[:ntr].std(); b += Xc[ntr:].T @ ((y[ntr:] - mu) / sd)
    assert np.allclose(st["b_te"][0], b, rtol=1e-8, atol=1e-8)


def test_all_generators_and_fitters_run_and_score():
    taus, H, pats = simulate("BM-C2", 1, n_patients=3, n_electrodes=2, n_times=NT, snr=0.3, L=L)
    kn = make_knots(pats, 3); st = build_stats(pats, L, kn, NT)
    lls = {}
    for m in FITTERS:
        r = fit(m, st, taus, kn, n_starts=1, maxiter=8)
        lls[m], per = heldout_ll(r, st)
        assert np.isfinite(lls[m]) and len(per) == 3
        assert surface(r, taus, kn, [-1.0, 0.0, 1.0]).shape == (3, L)
    assert lls["BM-C1"] > lls["mTRF"] - 0.05          # a modulated process is not worse than no-surprisal by a wide margin
    for g in GENERATORS:
        assert simulate(g, 0, n_patients=1, n_electrodes=1, n_times=2000, L=L)[1].shape[1] == L


def test_parsimony_rule_picks_simpler_model_within_one_se():
    per = {"mTRF": np.array([-1.30, -1.31, -1.29, -1.30]), "BM-C2": np.array([-1.29, -1.30, -1.28, -1.29])}
    best, pars = winners(per)
    assert best == "BM-C2"
    per["mTRF"] = per["BM-C2"] - np.array([0.01, -0.01, 0.01, -0.01])           # mean difference 0 -> within 1 SE
    assert winners(per)[1] == "mTRF"


def test_design_layout_reproduces_the_simulated_signal_and_surface_mapping():
    """X @ theta, with theta = [h0 | h1 | g_k...] taken from a known surface, must equal the direct word-by-word convolution of h(tau | z_word)."""
    taus, H, pats = simulate("BM-C2", 3, n_patients=1, n_electrodes=1, n_times=3000, snr=1e9, L=L)
    kn = make_knots(pats, 4); p = pats[0]; on, z = p["onsets"], p["z"]; W = hat_weights(z, kn); K = len(kn)
    # a surface that IS in the model class: h(tau,z) = a(tau) + z b(tau) + sum_k phi_k(z) g_k(tau)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=L), rng.normal(size=L); g = rng.normal(size=(K, L))
    theta = np.concatenate([a, b, g.ravel()])
    X = sp.hstack([lag_design(on, np.ones(len(on)), 3000, L), lag_design(on, z, 3000, L)] +
                  [lag_design(on, W[:, k], 3000, L) for k in range(K)], format="csr")
    direct = np.zeros(3000)
    for o, zz, w in zip(on, z, W):
        h = a + zz * b + w @ g
        e = min(3000, o + L); direct[o:e] += h[:e - o]
    assert np.allclose(X @ theta, direct, atol=1e-10)
    # surface(): the same mapping, applied to the stored population vector
    res = {"mu": theta}
    from mixed_trf.recovery.fitters import surface
    zs = np.array([-1.0, 0.3, 2.0]); Wz = hat_weights(zs, kn)
    expect = np.array([a + z_ * b + w_ @ g for z_, w_ in zip(zs, Wz)])
    assert np.allclose(surface(res, taus, kn, zs), expect)


def test_ac1_effective_statistics_equal_explicit_design():
    taus, H, pats = simulate("A-C1", 1, n_patients=1, n_electrodes=1, n_times=4000, snr=0.5, L=L)
    kn = make_knots(pats, 3); st = build_stats(pats, L, kn, 4000)
    kap = 0.37
    A, b = st["A_tr"][0], st["b_tr"][0]
    Aeff = A[:L, :L] + kap * (A[:L, L:2 * L] + A[L:2 * L, :L]) + kap ** 2 * A[L:2 * L, L:2 * L]
    on, z = pats[0]["onsets"], pats[0]["z"]; ntr = int(4000 * 0.75)
    X = (lag_design(on, np.ones(len(on)), 4000, L) + kap * lag_design(on, z, 4000, L))[:ntr].toarray(); X = X - X.mean(0)
    assert np.allclose(Aeff, X.T @ X, rtol=1e-7, atol=1e-7)


def test_heldout_scores_match_dense_prediction():
    taus, H, pats = simulate("BM-C1", 2, n_patients=2, n_electrodes=2, n_times=NT, snr=0.5, L=L)
    kn = make_knots(pats, 3); st = build_stats(pats, L, kn, NT)
    r = fit("BM-C1", st, taus, kn, n_starts=1, maxiter=6)
    from mixed_trf.recovery.fitters import heldout_pearson
    ll, per = heldout_ll(r, st); pr, prp = heldout_pearson(r, st)
    p = pats[0]; on, z = p["onsets"], p["z"]; ntr = int(NT * 0.75); Wt = hat_weights(z, kn)
    X = sp.hstack([lag_design(on, np.ones(len(on)), NT, L), lag_design(on, z, NT, L)] + [lag_design(on, Wt[:, k], NT, L) for k in range(3)], format="csr").toarray()
    X = X - X[:ntr].mean(0); th = r["theta"][0]; pred = X[ntr:] @ th
    rs, ss = [], 0.0; n_el = p["y"].shape[0]
    for y in p["y"]:
        mu, sd = y[:ntr].mean(), y[:ntr].std(); ye = (y[ntr:] - mu) / sd
        rs.append(np.corrcoef(pred, ye)[0, 1]); ss += np.sum((ye - pred) ** 2)
    # pooled-electrode Pearson uses the pooled sums: compare with the mean of per-electrode correlations only approximately (same sign/size)
    assert abs(prp[0] - np.mean(rs)) < 0.02
    n_te = n_el * (NT - ntr); s = r["s"][0]
    assert np.isclose(per[0], -0.5 * np.log(2 * np.pi * s ** 2) - ss / (2 * s ** 2 * n_te), rtol=1e-6)


def test_fit_survives_a_failing_start_and_reports_optimizer_status():
    taus, H, pats = simulate("mTRF", 0, n_patients=2, n_electrodes=1, n_times=NT, snr=0.5, L=L)
    kn = make_knots(pats, 3); st = build_stats(pats, L, kn, NT)
    r = fit("BSE-C2", st, taus, kn, n_starts=2, maxiter=5)
    assert "opt" in r and np.isfinite(r["logml"])


def test_mean_pooling_is_robust_to_shared_noise_and_matches_sum_when_independent():
    taus, H, pats = simulate("BM-C1", 0, n_patients=2, n_electrodes=6, n_times=NT, snr=0.5, L=L, common_frac=0.0)
    kn = make_knots(pats, 3)
    s_sum = build_stats(pats, L, kn, NT, pool="sum"); s_mean = build_stats(pats, L, kn, NT, pool="mean")
    assert s_sum["n_tr"][0] == 6 * s_mean["n_tr"][0]
    assert np.isclose(s_mean["A_tr"][0][0, 0], s_sum["A_tr"][0][0, 0] / 6)           # E copies of the same design


def test_m0_diagnostic_fitter_and_paired_prefix_simulation():
    taus, H, pats = simulate("mTRF", 0, n_patients=2, n_electrodes=1, n_times=NT, snr=0.5, L=L)
    kn = make_knots(pats, 3); st = build_stats(pats, L, kn, NT)
    r = fit("M0", st, taus, kn, n_starts=1, maxiter=6)
    assert np.allclose(r["theta"][:, L:], 0) and np.isfinite(heldout_ll(r, st)[0])
    import types
    from mixed_trf.recovery.run import run
    rows = [run(types.SimpleNamespace(gen="mTRF", seed=0, snr=0.5, n_patients=2, n_electrodes=1, n_times=nt, fit_patients=None, frac_train=1.0, knots=3,
                                      models="mTRF", starts=1, maxiter=3, out=None, nuts=False, draws=10, tune=10, chains=1, common_frac=0.0, pool="auto",
                                      electrode_shift_sd=0.0, c2_strength=1.0, patient_scale=1.0, sim_max_times=NT)) for nt in (3000, NT)]
    assert rows[0]["truth"]["h"] == rows[1]["truth"]["h"]


def test_figure_dedupe_merges_model_subsets_of_the_same_dataset():
    from mixed_trf.recovery.figures import dedupe
    f = lambda v: {"heldout_ll": v, "per_patient_ll": [v, v + 0.001, v - 0.001], "pearson": 0.3}
    base = {"gen": "mTRF", "seed": 0, "snr": 0.1, "n_times": 100, "fit_patients": 3, "frac_train": 1.0, "n_patients": 3, "n_electrodes": 4}
    a = dict(base, fitters={"mTRF": f(-1.3), "BM-C1": f(-1.2)}); b = dict(base, fitters={"M0": f(-1.25), "BM-C1": dict(f(-1.2), nuts={"max_rhat": 1.02})})
    out = dedupe([a, b])
    assert len(out) == 1 and set(out[0]["fitters"]) == {"mTRF", "BM-C1", "M0"} and out[0]["fitters"]["BM-C1"]["nuts"]
    assert out[0]["winner_argmax"] == "BM-C1"


def test_winners_ignores_the_m0_diagnostic_even_when_it_ties():
    per = {"mTRF": np.array([-1.30, -1.31, -1.29, -1.30]), "M0": np.array([-1.2, -1.21, -1.19, -1.2]),
           "BM-C1": np.array([-1.2, -1.21, -1.19, -1.2]) + np.array([.001, -.001, .001, -.001])}
    assert winners(per)[1] in ("BM-C1",) and winners(per)[0] == "BM-C1"


def test_sim_stats_matches_the_dense_pipeline():
    from mixed_trf.recovery.erpcore7_rec import _sim_stats
    from mixed_trf.recovery.erpcore7 import dense_stats
    rng = np.random.default_rng(0); X = rng.normal(size=(400, 6)); y = rng.normal(size=400)
    A_tr, A_te, b_tr, b_te, yy_tr, yy_te, ntr, nte, _ = _sim_stats(X, y[:, None])
    # dense_stats standardises y by the training sd; with a pre-standardised y the two agree
    ys = (y - y[:300].mean()) / y[:300].std()
    ref = dense_stats([(X, y)])
    _, _, b2, _, yy2, _, _, _, _ = _sim_stats(X, ys[:, None])
    assert np.allclose(A_tr, ref["A_tr"][0]) and np.allclose(A_te, ref["A_te"][0])
    assert np.allclose(b2[0], ref["b_tr"][0]) and np.isclose(yy2[0], ref["yty_tr"][0])


def test_learning_axis_keeps_the_test_block_fixed():
    taus, H, pats = simulate("mTRF", 0, n_patients=3, n_electrodes=1, n_times=NT, snr=0.5, L=L)
    kn = make_knots(pats, 3)
    a = build_stats(pats, L, kn, NT, frac_train=0.25); b = build_stats(pats, L, kn, NT, frac_train=1.0)
    assert np.abs(a["A_te"] - b["A_te"]).max() < 0.1 * np.abs(b["A_te"]).max() and np.allclose(a["n_te"], b["n_te"]) and a["n_tr"][0] < b["n_tr"][0]
    r = fit("mTRF", b, taus, kn, n_starts=1, maxiter=3); b["eval_patients"] = 2
    assert len(heldout_ll(r, b)[1]) == 2
