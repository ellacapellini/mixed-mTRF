"""ERP CORE (Kappenman et al. 2021) loader: BIDS raw EEGLAB files -> one preprocessed channel + event regressors.

Preprocessing (deliberately minimal and documented; no ICA): re-reference to the mastoid-adjacent P9/P10 average,
0.1-30 Hz band-pass, resample to `fs` Hz, keep one ROI channel, z-score. Samples beyond +-`clip` SD are clipped.

Event coding (verified from the BIDS events.tsv of the first subjects; counts and sequence are consistent):
  P3   stimulus 11..55 : first digit = block target letter, second = presented letter; target iff digits equal (20 % of trials).
  N400 stimulus 1xx = prime word, 2xx = target word; second digit 1 = related pair, 2 = unrelated pair; third digit = list.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

TASKS = {"P3": {"roi": "Pz"}, "N400": {"roi": "CPz"}}


def _zs(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def load_subject(root, sub, task, fs=100.0, band=(0.1, 30.0), roi=None, clip=6.0):
    import mne
    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore")
    roi = roi or TASKS[task]["roi"]
    base = os.path.join(root, sub, "eeg", f"{sub}_task-{task}")
    raw = mne.io.read_raw_eeglab(base + "_eeg.set", preload=True)
    ev = pd.read_csv(base + "_events.tsv", sep="\t")
    ref = [c for c in ("P9", "P10") if c in raw.ch_names]
    if ref:
        raw.set_eeg_reference(ref, verbose=False)
    raw.filter(*band, picks="eeg", verbose=False)
    raw.resample(fs)
    y = raw.copy().pick([roi]).get_data()[0] * 1e6
    y = np.clip(_zs(y), -clip, clip)
    st = ev[ev.trial_type == "stimulus"].reset_index(drop=True)
    ons = np.round(st.onset.values * fs).astype(int)
    v = st.value.values
    if task == "P3":
        tgt = (v // 10 == v % 10).astype(float)
        regs = {"event": ons, "z": _zs(tgt), "raw_cond": tgt, "nuis": []}
    elif task == "N400":
        is_target = v // 100 == 2
        unrel = ((v // 10) % 10 == 2).astype(float)
        regs = {"event": ons[is_target], "z": _zs(unrel[is_target]), "raw_cond": unrel[is_target],
                "nuis": [ons[~is_target]]}
    else:
        raise ValueError(task)
    return {"sub": sub, "task": task, "roi": roi, "fs": fs, "y": y, **regs}
