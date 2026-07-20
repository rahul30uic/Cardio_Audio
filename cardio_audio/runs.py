"""Run data: loading real exports and generating synthetic training history.

A Run is a uniform time series sampled every `dt` seconds:
  hr (bpm), speed (m/s), cadence (steps/min, both feet).
"""

from __future__ import annotations

import csv
import glob
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

DT = 5.0  # seconds between samples


@dataclass
class Run:
    start: datetime
    dt: float
    hr: np.ndarray
    speed: np.ndarray
    cadence: np.ndarray
    source: str = "synthetic"
    meta: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.hr) * self.dt

    @property
    def duration_min(self) -> float:
        return self.duration_s / 60.0


# ---------------------------------------------------------------------------
# Synthetic runner
# ---------------------------------------------------------------------------

def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x
    k = np.ones(win) / win
    return np.convolve(np.pad(x, win, mode="edge"), k, mode="same")[win:-win]


def effort_template(n: int, rng: np.random.Generator, habits: dict) -> np.ndarray:
    """Effort in [0, 1] over the run. Encodes the runner's habitual shape:
    warmup ramp, steady state, a habitual mid-run fade, and a finishing kick."""
    t = np.linspace(0, 1, n)
    steady = habits["steady"]

    effort = np.full(n, steady)
    # warmup: ramp from easy up to steady over the first ~10-12% of the run
    w_end = habits["warmup_frac"] * (1 + 0.15 * rng.standard_normal())
    w_end = float(np.clip(w_end, 0.05, 0.2))
    ramp = t < w_end
    effort[ramp] = 0.35 + (steady - 0.35) * (t[ramp] / w_end)

    # habitual mid-run fade (where this runner "usually slows down")
    d_center = habits["dip_at"] + 0.04 * rng.standard_normal()
    d_depth = habits["dip_depth"] * (1 + 0.3 * rng.standard_normal())
    d_width = 0.10
    effort -= d_depth * np.exp(-0.5 * ((t - d_center) / d_width) ** 2)

    # finishing kick over the last ~8-10%
    k_start = 1 - habits["kick_frac"] * (1 + 0.2 * rng.standard_normal())
    kick = t > k_start
    effort[kick] += habits["kick_height"] * ((t[kick] - k_start) / (1 - k_start))

    # interval archetype: a work/rest square wave through the middle of the run
    iv = habits.get("interval")
    if iv:
        total_min = n * DT / 60.0
        t_min = t * total_min
        cyc = iv["work_min"] + iv["rest_min"]
        phase = ((t_min - w_end * total_min) % cyc) < iv["work_min"]
        mid = (t > w_end) & (t < k_start)
        effort[mid & phase] += iv["delta"]
        effort[mid & ~phase] -= iv["delta"] * 0.6

    # slow drift + noise
    drift = np.cumsum(rng.standard_normal(n)) * 0.002
    effort += _smooth(drift - drift.mean(), n // 10)
    effort += 0.015 * rng.standard_normal(n)
    return np.clip(_smooth(effort, max(3, n // 60)), 0.15, 1.0)


DEFAULT_HABITS = {
    "steady": 0.62,       # habitual steady-state effort (0..1)
    "warmup_frac": 0.11,  # fraction of run spent warming up
    "dip_at": 0.62,       # where the habitual fade happens
    "dip_depth": 0.14,    # how much they fade
    "kick_frac": 0.09,    # finishing kick length
    "kick_height": 0.22,  # how hard the kick is
}


def synthetic_history(
    weeks: int = 8,
    runs_per_week: int = 3,
    seed: int = 7,
    habits: dict | None = None,
    end: datetime | None = None,
) -> list[Run]:
    """A few months of a recreational runner who improves slowly week to week."""
    rng = np.random.default_rng(seed)
    habits = {**DEFAULT_HABITS, **(habits or {})}
    end = end or datetime.now(timezone.utc)
    hr_rest, hr_max = 60.0, 192.0

    runs = []
    for w in range(weeks):
        fitness = w / max(weeks - 1, 1)  # 0 (oldest) -> 1 (most recent)
        for r in range(runs_per_week):
            dur_min = 26 + 10 * fitness + rng.uniform(-3, 3)
            n = int(dur_min * 60 / DT)
            h = dict(habits)
            # as fitness improves the fade shrinks and steady effort holds higher
            h["dip_depth"] = habits["dip_depth"] * (1 - 0.45 * fitness)
            h["steady"] = habits["steady"] + 0.05 * fitness
            effort = effort_template(n, rng, h)

            # beginners take walk breaks near the fade
            if fitness < 0.4 and rng.random() < 0.6:
                b = int(n * (h["dip_at"] + rng.uniform(-0.05, 0.05)))
                blen = int(rng.uniform(30, 75) / DT)
                effort[b : b + blen] = 0.22

            # HR lags effort (~30 s time constant)
            hr_target = hr_rest + effort * (hr_max - hr_rest)
            hr = np.empty(n)
            hr[0] = hr_target[0]
            alpha = DT / 30.0
            for i in range(1, n):
                hr[i] = hr[i - 1] + alpha * (hr_target[i] - hr[i - 1])
            hr += rng.standard_normal(n) * 1.5

            base_speed = 2.35 + 0.55 * fitness  # m/s at steady effort
            speed = base_speed * (0.55 + 0.75 * effort)
            speed[effort < 0.25] = 1.4  # walking
            cadence = 156 + 20 * (effort - 0.5) + 4 * fitness
            cadence = _smooth(cadence + rng.standard_normal(n) * 1.2, 5)
            cadence[effort < 0.25] = 112.0

            start = end - timedelta(weeks=weeks - 1 - w, days=rng.integers(0, 6) * 1.0)
            runs.append(Run(start=start, dt=DT, hr=hr, speed=speed,
                            cadence=cadence, source="synthetic",
                            meta={"week": w, "fitness": fitness}))
    return sorted(runs, key=lambda r: r.start)


def population(n_runners: int = 40, weeks: int = 8, seed: int = 11,
               ) -> list[list[Run]]:
    """A diverse crowd of synthetic runners for training/evaluating models.

    Habits are sampled per runner: steady level, warmup length, fade location
    and depth, kick size — and ~35% are interval runners with their own
    work/rest recipe. Returns one run history per runner."""
    rng = np.random.default_rng(seed)
    crowd = []
    for _ in range(n_runners):
        habits = {
            "steady": float(rng.uniform(0.50, 0.72)),
            "warmup_frac": float(rng.uniform(0.06, 0.18)),
            "dip_at": float(rng.uniform(0.45, 0.80)),
            "dip_depth": float(rng.uniform(0.02, 0.22)),
            "kick_frac": float(rng.uniform(0.04, 0.14)),
            "kick_height": float(rng.uniform(0.05, 0.30)),
        }
        if rng.random() < 0.35:
            habits["interval"] = {
                "work_min": float(rng.uniform(2.0, 7.0)),
                "rest_min": float(rng.uniform(1.5, 5.0)),
                "delta": float(rng.uniform(0.10, 0.25)),
            }
        crowd.append(synthetic_history(
            weeks=weeks, runs_per_week=int(rng.integers(2, 5)),
            seed=int(rng.integers(1_000_000)), habits=habits))
    return crowd


# ---------------------------------------------------------------------------
# Real data: GPX (Garmin/Strava export) and simple CSV
# ---------------------------------------------------------------------------

def _resample(t: np.ndarray, v: np.ndarray, dt: float) -> np.ndarray:
    grid = np.arange(t[0], t[-1], dt)
    return np.interp(grid, t, v)


def load_gpx(path: str) -> Run:
    """Parse a GPX export. Reads hr/cad from Garmin TrackPointExtension when present."""
    ns = {
        "g": "http://www.topografix.com/GPX/1/1",
        "tpx": "http://www.garmin.com/xmlschemas/TrackPointExtension/v1",
    }
    root = ET.parse(path).getroot()
    times, lats, lons, hrs, cads = [], [], [], [], []
    for pt in root.iter("{http://www.topografix.com/GPX/1/1}trkpt"):
        tm = pt.find("g:time", ns)
        if tm is None:
            continue
        times.append(datetime.fromisoformat(tm.text.replace("Z", "+00:00")))
        lats.append(float(pt.get("lat")))
        lons.append(float(pt.get("lon")))
        hr = pt.find(".//tpx:hr", ns)
        cad = pt.find(".//tpx:cad", ns)
        hrs.append(float(hr.text) if hr is not None else np.nan)
        cads.append(float(cad.text) * 2 if cad is not None else np.nan)  # GPX cad is per-foot

    t = np.array([(x - times[0]).total_seconds() for x in times])
    lat, lon = np.radians(lats), np.radians(lons)
    dphi, dlmb = np.diff(lat), np.diff(lon)
    a = np.sin(dphi / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlmb / 2) ** 2
    dist = 6371000 * 2 * np.arcsin(np.sqrt(a))
    speed = np.concatenate([[0], dist / np.maximum(np.diff(t), 0.5)])

    def fill(v):
        v = np.asarray(v, float)
        if np.all(np.isnan(v)):
            return None
        idx = np.arange(len(v))
        ok = ~np.isnan(v)
        return np.interp(idx, idx[ok], v[ok])

    hr, cad = fill(hrs), fill(cads)
    speed_r = _smooth(_resample(t, speed, DT), 4)
    n = len(speed_r)
    hr_r = _resample(t, hr, DT)[:n] if hr is not None else np.full(n, np.nan)
    cad_r = _resample(t, cad, DT)[:n] if cad is not None else np.full(n, np.nan)
    return Run(start=times[0], dt=DT, hr=hr_r, speed=speed_r, cadence=cad_r,
               source=os.path.basename(path))


def load_runs_dir(dirpath: str) -> list[Run]:
    runs = []
    for p in sorted(glob.glob(os.path.join(dirpath, "*.gpx"))):
        try:
            runs.append(load_gpx(p))
        except Exception as e:  # keep going; one bad export shouldn't kill the model
            print(f"  ! skipped {os.path.basename(p)}: {e}")
    for p in sorted(glob.glob(os.path.join(dirpath, "*.csv"))):
        try:
            runs.append(load_csv(p))
        except Exception as e:
            print(f"  ! skipped {os.path.basename(p)}: {e}")
    return sorted(runs, key=lambda r: r.start)


def load_csv(path: str) -> Run:
    """CSV with columns: seconds, hr, speed_ms (optional), cadence (optional)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["seconds"]) for r in rows])

    def col(name, default=np.nan):
        return np.array([float(r[name]) if r.get(name) not in (None, "") else default
                         for r in rows])

    hr = _resample(t, col("hr"), DT)
    n = len(hr)
    speed = _resample(t, col("speed_ms"), DT)[:n] if "speed_ms" in rows[0] else np.full(n, np.nan)
    cad = _resample(t, col("cadence"), DT)[:n] if "cadence" in rows[0] else np.full(n, np.nan)
    st = datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc)
    return Run(start=st, dt=DT, hr=hr, speed=speed, cadence=cad,
               source=os.path.basename(path))
