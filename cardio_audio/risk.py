"""Surge/fade risk maps — where applied ML enters the product.

The class-balanced pace-change model (trained on 753 real FitRec runners) is
run over the user's own recorded runs. Its per-moment P(surge) and
P(slowdown) are averaged into a time-binned map of the user's typical run:
"surges tend to happen here, fades there."

The sequencer then places music WITH the runner, never against them:
beloved high-energy tracks staged where surges tend to ignite (ride the
wave), calm familiar ones where fades tend to arrive (let the recovery be
kind — reduce perceived exertion, don't rattle a tired body).

Domain note: the model was trained on FitRec's ~10 s resampling; the user's
Strava runs are 5 s. All features are relative ratios (speed vs
median-so-far), which is what makes this transfer defensible. Retraining on
the user's own full-resolution history is the upgrade path.
"""

from __future__ import annotations

import os
import pickle

import numpy as np

from . import predictor
from .music import Segment
from .runs import Run

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(_HERE, "data", "pace_model_balanced.pkl")
BIN_MIN = 2.5      # matches the musical segmenter's minimum mood length
MIN_WINDOWS = 4    # bins with fewer model calls than this aren't trusted


def risk_curves(runs: list[Run], model_path: str = MODEL_PATH,
                bin_min: float = BIN_MIN):
    """(bin_centers_min, fade_risk, surge_risk) — each risk normalized 0..1
    across the run, or None when the model or data is missing."""
    if not os.path.exists(model_path) or not runs:
        return None
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    clf = bundle["model"]
    keep = [i for i, f_ in enumerate(predictor.FEATURES)
            if f_ in bundle["features"]]

    durs = [r.duration_min for r in runs]
    Xs = []
    for k, run in enumerate(runs):
        others = runs[:k] + runs[k + 1:]
        typical = float(np.median([d for j, d in enumerate(durs) if j != k])
                        if len(runs) > 1 else durs[k])
        X, _ = predictor.run_examples(run, others, typical)
        if len(X):
            Xs.append(X)
    if not Xs:
        return None
    X = np.concatenate(Xs)
    proba = clf.predict_proba(X[:, keep])   # columns: slowdown, hold, surge
    elapsed = X[:, predictor.FEATURES.index("elapsed_min")]

    n_bins = max(int(np.ceil(elapsed.max() / bin_min)), 1)
    idx = np.minimum((elapsed / bin_min).astype(int), n_bins - 1)
    fade = np.full(n_bins, np.nan)
    surge = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = idx == b
        if m.sum() >= MIN_WINDOWS:
            fade[b] = proba[m, 0].mean()
            surge[b] = proba[m, 2].mean()

    def _norm(v: np.ndarray) -> np.ndarray:
        if not np.isfinite(v).any():
            return np.zeros_like(v)
        v = np.where(np.isnan(v), np.nanmean(v), v)
        v = np.convolve(np.pad(v, 1, mode="edge"), [0.25, 0.5, 0.25],
                        mode="valid")  # light smoothing
        lo, hi = v.min(), v.max()
        return (v - lo) / (hi - lo) if hi - lo > 1e-6 else np.zeros_like(v)

    centers = (np.arange(n_bins) + 0.5) * bin_min
    return centers, _norm(fade), _norm(surge)


def annotate_segments(segs: list[Segment], runs: list[Run],
                      model_path: str = MODEL_PATH, verbose: bool = True) -> bool:
    """Write surge_risk / fade_risk onto each musical segment. True if the
    model contributed; False leaves every risk at its 0.0 default."""
    curves = risk_curves(runs, model_path)
    if curves is None:
        if verbose:
            print("  (no risk model/data — placement falls back to plan only)")
        return False
    centers, fade, surge = curves
    for s in segs:
        m = (centers >= s.start_s / 60.0) & (centers < s.end_s / 60.0)
        if m.any():
            s.fade_risk = float(fade[m].mean())
            s.surge_risk = float(surge[m].mean())
    if verbose:
        top_s = max(segs, key=lambda s: s.surge_risk)
        top_f = max(segs, key=lambda s: s.fade_risk)
        print(f"  ML risk map ({len(runs)} runs): surge peaks "
              f"{top_s.start_s/60:.0f}-{top_s.end_s/60:.0f} min, fade risk peaks "
              f"{top_f.start_s/60:.0f}-{top_f.end_s/60:.0f} min")
    return True
