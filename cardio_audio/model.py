"""The effort model: learns a runner's habitual effort curve from their history
and produces a coached target curve for the next run.

Effort is 0..1 (fraction of heart-rate reserve). Each run is normalized to
run-fraction so runs of different lengths align, then combined with:
  - recency weighting (recent runs matter more, half-life ~3 weeks)
  - shrinkage toward a generic prior when history is thin
  - a small progressive-overload push that grows week over week
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from .runs import Run, DEFAULT_HABITS, effort_template

GRID = 240  # points on the normalized run-fraction grid
RECENCY_HALF_LIFE_DAYS = 21.0
PRIOR_WEIGHT_RUNS = 6.0  # prior counts as this many runs' worth of evidence


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    k = np.ones(win) / win
    return np.convolve(np.pad(x, win, mode="edge"), k, mode="same")[win:-win]


@dataclass
class IntervalRecipe:
    """How the runner structures interval runs, averaged across detections."""
    n_runs: int        # real HR runs examined
    n_detected: int    # how many of them read as interval runs
    reps: float        # work bouts per run (median)
    work_min: float    # hard-bout length
    rest_min: float    # recovery length
    effort_hi: float   # effort during work bouts
    effort_lo: float   # effort during recoveries

    @property
    def is_interval_style(self) -> bool:
        return self.n_detected >= 2 and self.n_detected * 2 >= self.n_runs


@dataclass
class RunnerProfile:
    hr_rest: float
    hr_max: float
    effort_curve: np.ndarray      # GRID points, habitual effort over run fraction
    cadence_curve: np.ndarray     # GRID points, steps/min
    typical_duration_min: float
    n_runs: int
    weeks_of_history: float
    trend_per_week: float         # observed change in mean effort per week
    intervals: IntervalRecipe | None = None  # from real HR runs only


def _run_effort(run: Run, hr_rest: float, hr_max: float) -> np.ndarray:
    valid = np.isfinite(run.hr)
    hr = np.interp(np.arange(len(run.hr)), np.flatnonzero(valid), run.hr[valid])
    e = (hr - hr_rest) / (hr_max - hr_rest)
    return np.clip(e, 0.0, 1.1)


def _to_grid(v: np.ndarray) -> np.ndarray:
    src = np.linspace(0, 1, len(v))
    return np.interp(np.linspace(0, 1, GRID), src, v)


def detect_intervals(effort: np.ndarray, duration_min: float) -> dict | None:
    """Read one run's effort curve for a work/rest oscillation.

    Detrends the curve, then treats contiguous above/below-trend stretches as
    work bouts and recoveries. Returns the run's recipe stats, or None when
    the run reads as steady."""
    n = len(effort)
    e = _smooth(np.nan_to_num(effort, nan=float(np.nanmean(effort))),
                max(n // 48, 3))
    trend = _smooth(e, n // 6)
    resid = e - trend
    amp = float(np.percentile(resid, 90) - np.percentile(resid, 10))
    if amp < 0.10:  # oscillation too shallow: a steady run with noise
        return None

    sec_per_pt = duration_min * 60.0 / n
    hi = resid > 0.0
    edges = np.concatenate([[0], np.flatnonzero(np.diff(hi)) + 1, [n]])
    segs = [(edges[i], edges[i + 1], bool(hi[edges[i]]))
            for i in range(len(edges) - 1)
            if (edges[i + 1] - edges[i]) * sec_per_pt >= 45]  # drop blips
    works = [(a, b) for a, b, h in segs if h]
    rests = [(a, b) for a, b, h in segs if not h]
    if len(works) < 3 or len(rests) < 2:
        return None
    work_s = float(np.median([b - a for a, b in works])) * sec_per_pt
    rest_s = float(np.median([b - a for a, b in rests])) * sec_per_pt
    if not (45 <= work_s <= 600 and 30 <= rest_s <= 600):
        return None  # bouts that long are just run phases, not intervals
    return {
        "reps": len(works),
        "work_min": work_s / 60.0,
        "rest_min": rest_s / 60.0,
        "effort_hi": float(np.mean([e[a:b].mean() for a, b in works])),
        "effort_lo": float(np.mean([e[a:b].mean() for a, b in rests])),
    }


def fit(runs: list[Run], now: datetime | None = None) -> RunnerProfile:
    if not runs:
        raise ValueError("need at least one run")
    now = now or datetime.now(timezone.utc)

    runs = [r for r in runs if len(r.hr) >= 2 and np.isfinite(r.hr).any()]
    if not runs:
        raise ValueError("No usable heart-rate history")
    all_hr = np.concatenate([r.hr[np.isfinite(r.hr)] for r in runs])
    hr_rest = float(np.percentile(all_hr, 1)) - 10.0
    hr_max = float(np.percentile(all_hr, 99.5)) + 8.0

    curves, cadences, weights, dates, means, durs = [], [], [], [], [], []
    recipes = []
    newest = max(r.start for r in runs)
    for r in runs:
        if np.all(np.isnan(r.hr)):
            continue
        e = _to_grid(_run_effort(r, hr_rest, hr_max))
        # Relative ages preserve the weighting without underflow on old exports.
        age_days = max((newest - r.start).total_seconds() / 86400.0, 0.0)
        w = 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)
        curves.append(e)
        weights.append(w)
        dates.append(r.start)
        means.append(float(e.mean()))
        durs.append(r.duration_min)
        if r.source != "synthetic":
            recipes.append(detect_intervals(e, r.duration_min))
        cad = r.cadence
        valid_cad = np.isfinite(cad) & (cad > 0)
        if valid_cad.any():
            clean = np.interp(np.arange(len(cad)), np.flatnonzero(valid_cad), cad[valid_cad])
            cadences.append(_to_grid(clean))

    curves = np.array(curves)
    weights = np.array(weights)

    # generic recreational-runner prior, used when history is thin
    rng = np.random.default_rng(0)
    prior = _to_grid(effort_template(GRID, rng, DEFAULT_HABITS))
    w_data = weights.sum()
    observed = (curves * weights[:, None]).sum(axis=0) / w_data
    blend = w_data / (w_data + PRIOR_WEIGHT_RUNS * weights.max())
    effort_curve = _smooth(blend * observed + (1 - blend) * prior, GRID // 24)

    if cadences:
        cadence_curve = _smooth(np.mean(cadences, axis=0), GRID // 24)
    else:
        cadence_curve = 160 + 14 * (effort_curve - 0.55)  # sensible default

    # fitness trend: weighted regression of per-run mean effort vs. weeks ago
    t_weeks = np.array([(now - d).total_seconds() / (86400 * 7) for d in dates])
    if len(t_weeks) >= 4 and np.ptp(t_weeks) > 1:
        A = np.vstack([-t_weeks, np.ones_like(t_weeks)]).T
        coef, *_ = np.linalg.lstsq(A * weights[:, None], np.array(means) * weights,
                                   rcond=None)
        trend = float(np.clip(coef[0], -0.02, 0.02))
    else:
        trend = 0.0

    dur = float(np.average(durs, weights=weights))
    span_w = (max(dates) - min(dates)).total_seconds() / (86400 * 7)

    intervals = None
    if recipes:
        det = [d for d in recipes if d]
        intervals = IntervalRecipe(
            n_runs=len(recipes), n_detected=len(det),
            reps=float(np.median([d["reps"] for d in det])) if det else 0.0,
            work_min=float(np.median([d["work_min"] for d in det])) if det else 0.0,
            rest_min=float(np.median([d["rest_min"] for d in det])) if det else 0.0,
            effort_hi=float(np.mean([d["effort_hi"] for d in det])) if det else 0.0,
            effort_lo=float(np.mean([d["effort_lo"] for d in det])) if det else 0.0,
        )

    return RunnerProfile(hr_rest=hr_rest, hr_max=hr_max,
                         effort_curve=effort_curve, cadence_curve=cadence_curve,
                         typical_duration_min=dur, n_runs=len(curves),
                         weeks_of_history=span_w, trend_per_week=trend,
                         intervals=intervals)


def coach_target(profile: RunnerProfile, week_offset: int = 0,
                 push: float = 0.02, duration_min: float | None = None,
                 ) -> tuple[np.ndarray, np.ndarray, float]:
    """Turn the runner's habits into next week's target — progressive overload
    bounded so a week never jumps more than ~4%.

    Steady runners get their habitual curve with the fade softened and the
    pushes raised. Interval runners get their own recipe back — warmup, then
    work/rest rounds, then a kick — with the work bouts slightly longer and
    harder. Pass duration_min to plan a specific run length; the interval
    recipe is laid out in real minutes, so it needs the true duration.

    Returns (target_effort, target_cadence, duration_min).
    """
    if profile.intervals and profile.intervals.is_interval_style:
        return _interval_target(profile, week_offset, push, duration_min)

    e = profile.effort_curve.copy()
    base = np.median(e)

    # soften the fade: lift the lowest dips 30% back toward baseline
    dip = e < base - 0.04
    e[dip] += 0.3 * ((base - 0.04) - e[dip])

    # raise the work, not the recovery: scale above-baseline effort up
    lift = 1.0 + min(push * (1 + week_offset), 0.04)
    above = e > base
    e[above] = base + (e[above] - base) * lift + (lift - 1) * 0.5

    e = np.clip(e, 0.2, 0.95)
    cad = profile.cadence_curve * (1 + (lift - 1) * 0.3)
    dur = duration_min or profile.typical_duration_min * (1 + 0.03 * (1 + week_offset))
    return e, cad, float(np.clip(dur, 15, max(profile.typical_duration_min + 8,
                                              duration_min or 0)))


def _interval_target(profile: RunnerProfile, week_offset: int, push: float,
                     duration_min: float | None) -> tuple[np.ndarray, np.ndarray, float]:
    """Lay the runner's own interval recipe onto the run: warmup ramp, as many
    work/rest rounds as fit, finishing kick. Overload = slightly longer and
    harder work bouts; extra duration buys extra rounds by itself."""
    iv = profile.intervals
    lift = 1.0 + min(push * (1 + week_offset), 0.04)
    dur = duration_min or profile.typical_duration_min * (1 + 0.03 * (1 + week_offset))
    dur = float(np.clip(dur, 15, max(profile.typical_duration_min + 8, duration_min or 0)))

    e_lo = float(np.clip(iv.effort_lo, 0.25, 0.9))
    e_hi = float(np.clip(iv.effort_hi * lift + (lift - 1) * 0.5, e_lo + 0.08, 0.95))
    work = iv.work_min * (1 + (lift - 1) * 1.5)  # the overload lives here
    rest = iv.rest_min

    warm = float(np.clip(0.10 * dur, 4.0, 10.0))
    kick = float(np.clip(0.06 * dur, 2.0, 5.0))
    # the last round needs no trailing rest — the kick follows it
    reps = max(int((dur - warm - kick - work) // (work + rest)) + 1, 1)

    t = np.linspace(0, dur, GRID)
    e = np.full(GRID, e_lo)
    m = t < warm
    e[m] = 0.30 + (e_lo - 0.30) * (t[m] / warm)
    for k in range(reps):
        a = warm + k * (work + rest)
        m = (t >= a) & (t < min(a + work, dur - kick))
        e[m] = e_hi
    m = t >= dur - kick
    e_end = min(e_hi + 0.05, 0.95)
    e[m] = e_lo + (e_end - e_lo) * (t[m] - (dur - kick)) / kick

    e = np.clip(_smooth(e, GRID // 60), 0.2, 0.95)  # round the HR-lag corners

    cad_mid = float(np.median(profile.cadence_curve))
    cad = (cad_mid + 12.0 * (e - float(np.median(e)))) * (1 + (lift - 1) * 0.3)
    return e, cad, dur


def sparkline(v: np.ndarray, width: int = 72) -> str:
    """ASCII sparkline for terminal output."""
    bars = "▁▂▃▄▅▆▇█"
    x = np.interp(np.linspace(0, 1, width), np.linspace(0, 1, len(v)), v)
    lo, hi = x.min(), x.max()
    idx = ((x - lo) / max(hi - lo, 1e-9) * (len(bars) - 1)).astype(int)
    return "".join(bars[i] for i in idx)
