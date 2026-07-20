"""Pace-change predictor: will the runner slow down, hold, or surge in the
next two minutes?

Every feature is computable live mid-run (no peeking at the future, no
whole-run statistics — "so far" only). Runner-habit features come from that
runner's OTHER runs, so the model learns "this person usually fades around
minute 40," not the current run's answer.

Trains on the synthetic population (`runs.population`) until real data
arrives — either logged runs or the FitRec/Endomondo dataset (`load_fitrec`).
"""

from __future__ import annotations

import json

import numpy as np

from .runs import DT, Run

LOOKBACK_S = 120.0   # the "recent past" window
HORIZON_S = 120.0    # how far ahead we predict
STEP_S = 30.0        # one training example per 30 s of running
THRESH = 0.04        # ±4% pace change = a real slowdown/surge
CLASSES = ["slowdown", "hold", "surge"]
HABIT_GRID = 48      # points on the run-fraction grid for habit curves

FEATURES = [
    "elapsed_min",          # how long they've been running
    "frac_of_typical",      # elapsed / their typical run length
    "pace_rel",             # recent speed vs median-so-far (above/below cruise)
    "pace_slope",           # relative speed change across the lookback window
    "hr_rel",               # recent HR vs median-so-far
    "hr_slope",             # HR drift across the lookback window
    "cadence_rel",          # recent cadence vs median-so-far
    "habit_speed_here",     # what this runner usually does at this run fraction
    "habit_speed_ahead",    # what they usually do next (the habit's slope)
    "dev_from_habit",       # current speed vs their habit at this fraction
]


def _habit_curve(runs: list[Run]) -> np.ndarray | None:
    """Runner's habitual relative-speed shape over run fraction."""
    curves = []
    for r in runs:
        s = r.speed
        med = np.nanmedian(s)
        if not np.isfinite(med) or med <= 0:
            continue
        src = np.linspace(0, 1, len(s))
        curves.append(np.interp(np.linspace(0, 1, HABIT_GRID), src, s / med))
    return np.mean(curves, axis=0) if curves else None


def _rel_window(v: np.ndarray, i0: int, i1: int, med_so_far: float) -> float:
    w = v[i0:i1]
    w = w[~np.isnan(w)]
    if len(w) == 0 or not np.isfinite(med_so_far) or med_so_far <= 0:
        return np.nan
    return float(np.mean(w) / med_so_far)


def run_examples(run: Run, other_runs: list[Run],
                 typical_min: float) -> tuple[np.ndarray, np.ndarray]:
    """(X, y) for one run: features every STEP_S, labels from the future window."""
    habit = _habit_curve(other_runs)
    s = run.speed
    n = len(s)
    lb = max(int(LOOKBACK_S / run.dt), 1)
    hz = max(int(HORIZON_S / run.dt), 1)
    step = max(int(STEP_S / run.dt), 1)
    rows, labels = [], []
    if n - hz <= lb:  # too short to form even one example
        return np.empty((0, len(FEATURES))), np.empty(0, int)
    for i in range(lb, n - hz, step):
        past = np.nanmean(s[i - lb:i])
        fut = np.nanmean(s[i:i + hz])
        if not (np.isfinite(past) and np.isfinite(fut)) or past <= 0.3:
            continue
        rel = fut / past - 1.0
        y = 0 if rel < -THRESH else (2 if rel > THRESH else 1)

        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                med_s = float(np.nanmedian(s[:i]))
                med_h = float(np.nanmedian(run.hr[:i]))
                med_c = float(np.nanmedian(run.cadence[:i]))  # NaN if no cadence
        elapsed_min = i * run.dt / 60.0
        frac = elapsed_min / max(typical_min, 1.0)
        pace_rel = _rel_window(s, i - lb, i, med_s)
        pace_slope = (_rel_window(s, i - lb // 2, i, med_s)
                      - _rel_window(s, i - lb, i - lb // 2, med_s))
        hr_rel = _rel_window(run.hr, i - lb, i, med_h)
        hr_slope = (_rel_window(run.hr, i - lb // 2, i, med_h)
                    - _rel_window(run.hr, i - lb, i - lb // 2, med_h))
        cad_rel = _rel_window(run.cadence, i - lb, i, med_c)

        if habit is not None:
            hidx = min(int(np.clip(frac, 0, 1) * (HABIT_GRID - 1)), HABIT_GRID - 2)
            habit_here = float(habit[hidx])
            habit_ahead = float(habit[hidx + 1] - habit[hidx])
            dev = pace_rel - habit_here if np.isfinite(pace_rel) else np.nan
        else:
            habit_here = habit_ahead = dev = np.nan

        rows.append([elapsed_min, frac, pace_rel, pace_slope, hr_rel,
                     hr_slope, cad_rel, habit_here, habit_ahead, dev])
        labels.append(y)
    return np.array(rows, float), np.array(labels, int)


def build_dataset(crowd: list[list[Run]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, y, runner_id) across a population; habit features leave the
    current run out so nothing leaks."""
    X, y, g = [], [], []
    for rid, runs in enumerate(crowd):
        durs = [r.duration_min for r in runs]
        for k, run in enumerate(runs):
            others = runs[:k] + runs[k + 1:]
            typical = float(np.median([d for j, d in enumerate(durs) if j != k]) or 35.0)
            Xi, yi = run_examples(run, others, typical)
            if len(Xi):
                X.append(Xi); y.append(yi); g.append(np.full(len(yi), rid))
    return np.concatenate(X), np.concatenate(y), np.concatenate(g)


def train(X: np.ndarray, y: np.ndarray):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_depth=4,
        l2_regularization=1.0, random_state=0)  # shallow + regularized: small data
    clf.fit(X, y)
    return clf


def load_fitrec(path: str, max_users: int | None = None) -> list[list[Run]]:
    """FitRec/Endomondo processed JSON (one workout per line) -> population.

    Expects the re-sampled version from the FitRec project
    (https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html): fields
    userId, sport, timestamp, heart_rate, speed. Untested until the
    dataset is downloaded — check field names against your copy."""
    from datetime import datetime, timezone
    by_user: dict = {}
    with open(path) as f:
        for line in f:
            w = json.loads(line.replace("'", '"')) if line.lstrip().startswith("{'") \
                else json.loads(line)
            if w.get("sport") not in ("run", "running"):
                continue
            ts = np.array(w["timestamp"], float)
            t = ts - ts[0]
            grid = np.arange(0, t[-1], DT)
            def rs(key):
                v = w.get(key)
                if not v:
                    return np.full(len(grid), np.nan)
                return np.interp(grid, t, np.array(v, float))
            run = Run(
                start=datetime.fromtimestamp(ts[0], tz=timezone.utc), dt=DT,
                hr=rs("heart_rate"), speed=rs("speed") / 3.6,  # km/h -> m/s
                cadence=np.full(len(grid), np.nan),
                source=f"fitrec:{w.get('id', '?')}")
            if 10 <= run.duration_min <= 180:
                by_user.setdefault(w["userId"], []).append(run)
            if max_users and len(by_user) > max_users:
                break
    return [sorted(rs_, key=lambda r: r.start)
            for rs_ in by_user.values() if len(rs_) >= 3]


def load_fitrec_pkl(path: str, min_runs: int = 3, max_runners: int | None = None,
                    ) -> list[list[Run]]:
    """Population from the compact file produced by scripts/prepare_fitrec.py
    (list of {user, hr, speed, t?}). Speed units don't matter — every feature
    is relative (speed / median-so-far) — so no unit conversion is needed.
    Runs without a real timestamp are assumed uniformly sampled; we set dt so
    the lookback/horizon windows stay in real seconds when possible."""
    import pickle
    from datetime import datetime, timedelta, timezone

    with open(path, "rb") as f:
        items = pickle.load(f)

    by_user: dict = {}
    epoch = datetime(2020, 1, 1, tzinfo=timezone.utc)
    for it in items:
        hr = np.asarray(it["hr"], float)
        spd = np.asarray(it["speed"], float)
        n = len(hr)
        t = it.get("t")
        if t is not None and len(t) == n and n > 1:
            dt = float(np.median(np.diff(t)))
            start = datetime.fromtimestamp(float(t[0]), tz=timezone.utc)
        else:
            dt = DT  # unknown cadence of sampling; treat grid as DT-spaced
            start = epoch
        if not (5.0 <= dt <= 60.0):
            dt = DT
        seq = min(n, 4000)
        run = Run(start=start, dt=dt, hr=hr[:seq], speed=spd[:seq],
                  cadence=np.full(seq, np.nan), source=f"fitrec:{it['user']}")
        by_user.setdefault(it["user"], []).append(run)

    crowd = []
    for i, (u, rs_) in enumerate(by_user.items()):
        if len(rs_) < min_runs:
            continue
        # give timestamp-less runs a stable order so leave-one-out is deterministic
        for j, r in enumerate(rs_):
            if r.start == epoch:
                r.start = epoch + timedelta(days=j)
        crowd.append(sorted(rs_, key=lambda r: r.start))
        if max_runners and len(crowd) >= max_runners:
            break
    return crowd
