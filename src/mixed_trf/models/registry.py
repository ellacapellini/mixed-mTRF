"""One interface for every model of the ladder.

    from mixed_trf.models.registry import MODELS, fit
    res = fit("B-pop-hyp", suffstats, patient_idx, taus, draws=500, tune=500, chains=2)

Models (each differs from the previous by exactly one ingredient):
    A-pop      raised-cosine basis (20 functions), weights pooled across patients/electrodes   (Model A)
    A-pop-10   same with 10 functions (original resolution; underfits N1/N400 peaks)
    B-pop-amp  GP prior on h(tau), amplitude pooled, ONE shared length scale
    B-pop-hyp  GP deviations with hierarchical length scale + amplitude         (Model B with population mean)
    *-ss       the same three models on patient-pooled sufficient statistics (one unit per patient; fast)
"""
from __future__ import annotations

MODELS = {
    "A-pop": dict(kind="raised_cosine", hierarchy="amplitude", n_basis=20),      # 20 functions: 10 is too coarse for sharp ERP peaks
    "A-pop-10": dict(kind="raised_cosine", hierarchy="amplitude", n_basis=10),   # the original Model A resolution, kept for the comparison
    "B-pop-amp": dict(kind="matern52", hierarchy="amplitude"),
    "B-pop-hyp": dict(kind="matern52", hierarchy="hyperparameter"),
    "B-pop-amp-se": dict(kind="squared_exponential", hierarchy="amplitude"),
    "B-pop-hyp-se": dict(kind="squared_exponential", hierarchy="hyperparameter"),
}


# "-ss" = patient-level (summary-statistic) versions in the spirit of Nalborczyk & Burkner: each patient's electrodes are pooled
# into ONE unit (shared TRF, exact likelihood from the pooled sufficient statistics); the hierarchy is population -> patient only.
# ~1000 electrode units become 8 patient units, so the hyperparameter hierarchy is affordable.
for _b in ("A-pop", "B-pop-amp", "B-pop-hyp"):
    MODELS[_b + "-ss"] = dict(MODELS[_b], unit_level=False, pooled=True)


def fit(name, ss, patient_idx, taus, **kw):
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    from .pop_trf import fit_pop_trf, pool_by_patient      # lazy: PyMC is only needed for Stage 2
    cfg = dict(MODELS[name])
    if cfg.pop("pooled", False):
        from .pop_trf_marg import fit_pop_trf_marg          # collapsed engine: TRF coefficients integrated out exactly
        ss, _ = pool_by_patient(ss, patient_idx)
        cfg.pop("unit_level", None)
        return fit_pop_trf_marg(ss, taus, **{**cfg, **{k: v for k, v in kw.items() if k != "tune" or True}})
    return fit_pop_trf(ss, patient_idx, taus, **{**cfg, **kw})
