"""Regression tests: the refactored package must reproduce the legacy scripts' results (floats to rel 1e-4, abs 1e-6; everything else exactly).
Fixtures were produced by the pre-refactor erp_testbed.py / ieeg_stage1.py / summarize_ieeg1.py."""
import json
import pathlib
import subprocess
import sys

import pytest

FIX = pathlib.Path(__file__).parent / "fixtures"
BASE = ["--n_patients", "4", "--electrodes", "20", "--n_times", "40000", "--select_k", "4", "--snr", "0.1",
        "--seed", "3", "--modes", "null", "gain", "latency", "width"]


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if not k.startswith("t_")}   # timings differ run to run
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _assert_close(a, b, path="row", rel=1e-4, abs_=1e-6):
    """Same structure; ints/bools/strings exactly equal; floats equal to rel 1e-4 / abs 1e-6 (parameters are of order 0.1 or 10 ms, so this is ~1e-5 of the smallest effect of interest).
    (Exact float equality is not portable: Linux and Apple-silicon BLAS differ in the last digits.)"""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), f"{path}: keys differ"
        for k in a:
            _assert_close(a[k], b[k], f"{path}.{k}", rel, abs_)
    elif isinstance(a, list):
        assert len(a) == len(b), f"{path}: length differs"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_close(x, y, f"{path}[{i}]", rel, abs_)
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, rel=rel, abs=abs_), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def _rows(path):
    return [_strip(json.loads(l)) for l in open(path) if l.strip()]


@pytest.mark.parametrize("name,extra", [
    ("stage1_firstorder", ["--band", "lfp"]),
    ("stage1_binned", ["--band", "hg", "--estimator", "binned"]),
    ("stage1_rhythm", ["--band", "lfp", "--estimator", "binned", "--rhythm", "isochronous", "--violation_p", "0.1"]),
])
def test_stage1_matches_legacy(tmp_path, name, extra):
    from mixed_trf.stage1.pipeline import main
    out = tmp_path / "o.jsonl"
    main(BASE + extra + ["--out", str(out)])
    _assert_close(_rows(out), _rows(FIX / f"{name}.jsonl"))


def test_summarizer_matches_legacy(tmp_path):
    ref = (FIX / "summarize_ref.txt").read_text()
    r = subprocess.run([sys.executable, "-m", "mixed_trf", "summarize", "--glob", str(FIX / "results_in" / "*.jsonl"), "--table"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == ref.strip()


def test_stage1_figures_render(tmp_path):
    """Every stage-1 figure function runs on the small fixture results (smoke test, not pixel comparison)."""
    from mixed_trf.evaluation.figures import main_stage1
    main_stage1(["--glob", str(FIX / "results_in" / "*.jsonl"), "--out", str(tmp_path)])
    assert (tmp_path / "s1_recovery.png").exists() and (tmp_path / "s1_detection.png").exists()


def test_stage2_figures_smoke(tmp_path):
    """The Stage-2 figure suite (recovery grid, N x N comparison, overlay) runs on synthetic rows."""
    import json
    import numpy as np
    from mixed_trf.estimators.decomposition import decompose
    from mixed_trf.evaluation.figures import main_stage2
    from mixed_trf.simulation.templates import effect_for, erp
    taus = np.arange(81) * 10.0; rng = np.random.default_rng(0); rows = []
    for model in ("A-pop-ss", "B-pop-amp-ss"):
        for mode in ("null", "gain", "latency"):
            eff = effect_for("gain" if mode == "null" else mode)
            h0 = erp(taus, 0.0, eff); h1 = (erp(taus, 1.0, eff) - erp(taus, -1.0, eff)) / 2 * (0 if mode == "null" else 1)
            for seed in range(3):
                m0 = h0 * .4 + rng.normal(0, .01, 81); m1 = h1 * .4 + rng.normal(0, .003, 81); g, sh, w, _ = decompose(m0, m1, taus)
                rows.append({"model": model, "mode": mode, "snr": 0.1, "seed": seed, "n_patients": 8, "fit_patients": 8, "n_times": 24000,
                             "n_divergences": 0, "convergence_curve_h_pop": [{"draw_frac": 1.0, "max_rhat": 1.0, "min_ess": 500}],
                             "est": {"gain": g, "shift_ms": sh, "width": w},
                             "est_90ci": {"gain": [g - .02, g + .02], "shift_ms": [sh - 2, sh + 2], "width": [w - .02, w + .02]},
                             "truth": {"gain": 0.0, "shift_ms": 0.0, "width": 0.0},
                             "trf": {"taus": taus.tolist(), "mean": [m0.tolist(), m1.tolist()], "lo": [(m0 - .05).tolist(), (m1 - .05).tolist()],
                                     "hi": [(m0 + .05).tolist(), (m1 + .05).tolist()], "truth": [h0.tolist(), h1.tolist()]}})
    f = tmp_path / "r.jsonl"; f.write_text("\n".join(json.dumps(r) for r in rows))
    main_stage2(["--glob", str(f), "--out", str(tmp_path / "figs")])
    for name in ("s2_recovery_grid.png", "s2_compare.png", "s2_overlay.png", "s2_ladder.png"):
        assert (tmp_path / "figs" / name).exists()