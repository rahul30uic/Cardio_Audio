"""Turn a target effort curve into a sequence of musical segments.

Each segment carries a duration, a target BPM (anchored to the runner's
cadence so footstrikes lock to the beat) and a target energy (from effort).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_SEG_S = 150.0   # don't ask for musical moods shorter than ~2.5 min
MERGE_EPS = 0.045   # adjacent windows closer than this in effort get merged


@dataclass
class Segment:
    start_s: float
    duration_s: float
    effort: float      # 0..1
    bpm: float         # target song BPM (cadence-locked)
    energy: float      # 0..1 Spotify-style energy target
    label: str
    surge_risk: float = 0.0  # ML: how often this runner surges around here (0..1)
    fade_risk: float = 0.0   # ML: how often they fade around here (0..1)

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


def _label(effort: float, i: int, n: int, base: float) -> str:
    if i == 0:
        return "warmup"
    if i == n - 1:
        return "cooldown" if effort < base - 0.03 else "finishing kick"
    if effort > base + 0.06:
        return "push"
    if effort < base - 0.05:
        return "recover"
    return "steady"


def segment_run(effort: np.ndarray, cadence: np.ndarray,
                duration_min: float) -> list[Segment]:
    total_s = duration_min * 60.0
    n_win = max(int(total_s // MIN_SEG_S), 3)
    edges = np.linspace(0, len(effort), n_win + 1).astype(int)

    # window means, then merge neighbours that ask for the same mood
    wins = [(edges[i], edges[i + 1]) for i in range(n_win)]
    merged = [wins[0]]
    for a, b in wins[1:]:
        pa, pb = merged[-1]
        if abs(effort[pa:pb].mean() - effort[a:b].mean()) < MERGE_EPS:
            merged[-1] = (pa, b)
        else:
            merged.append((a, b))

    base = float(np.median(effort))
    segs = []
    for i, (a, b) in enumerate(merged):
        e = float(effort[a:b].mean())
        cad = float(cadence[a:b].mean())
        start = a / len(effort) * total_s
        dur = (b - a) / len(effort) * total_s
        segs.append(Segment(
            start_s=start, duration_s=dur, effort=e,
            bpm=round(cad, 1),
            energy=effort_to_energy(e),
            label=_label(e, i, len(merged), base),
        ))
    return segs


def effort_to_energy(effort: float) -> float:
    """Map run effort to a song-energy target. Slightly super-linear: pushes
    deserve disproportionately energetic music."""
    return float(np.clip(0.25 + 0.85 * effort ** 1.3, 0.2, 0.98))


def tempo_distance(track_bpm: float, target_bpm: float) -> float:
    """Distance in BPM allowing half- and double-time lock (a 85 BPM song
    locks to 170 steps/min). Double/half-time carries a small penalty."""
    cands = [(abs(track_bpm - target_bpm), 0.0),
             (abs(track_bpm * 2 - target_bpm), 3.0),
             (abs(track_bpm / 2 - target_bpm), 3.0)]
    return min(d + p for d, p in cands)
