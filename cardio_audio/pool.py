"""Build the candidate track pool.

Real mode: your top tracks (taste anchor) + ReccoBeats recommendations
aimed at each segment's tempo/energy target, all with real audio features.
Demo mode: a deterministic offline pool so the pipeline runs with no network.
"""

from __future__ import annotations

import random

from . import recco
from .music import Segment
from .sequencer import Track


def build_real_pool(taste: list[dict], segments: list[Segment],
                    per_segment: int = 12, verbose: bool = True) -> list[Track]:
    taste_ids = [t["spotify_id"] for t in taste]

    if verbose:
        print(f"  fetching audio features for {len(taste_ids)} of your tracks…")
    feats = recco.audio_features(taste_ids)
    details_needed = [t["spotify_id"] for t in taste if not t.get("duration_ms")]
    details = recco.track_details(details_needed) if details_needed else {}

    pool: dict[str, Track] = {}
    for t in taste:
        sid = t["spotify_id"]
        f = feats.get(sid)
        dur = t.get("duration_ms") or details.get(sid, {}).get("duration_ms")
        if f and dur:
            pool[sid] = Track(id=sid, name=t["name"], artist=t["artist"],
                              duration_ms=dur, tempo=f["tempo"],
                              energy=f["energy"], familiar=True,
                              on_repeat=t.get("on_repeat", False),
                              danceability=f.get("danceability", 0.6),
                              valence=f.get("valence", 0.5))

    # expand toward each distinct musical target, seeded by the user's taste
    rng = random.Random(42)
    targets = {(round(s.bpm / 4) * 4, round(s.energy, 1)) for s in segments}
    for bpm, energy in sorted(targets):
        seeds = rng.sample(taste_ids, min(5, len(taste_ids)))
        for tempo in {float(bpm), bpm / 2.0}:  # half-time songs lock too
            try:
                recs = recco.recommend(seeds, size=per_segment,
                                       tempo=tempo, energy=energy)
            except Exception as e:
                if verbose:
                    print(f"  ! recommendation fetch failed ({e}); continuing")
                continue
            new_ids = [r["spotify_id"] for r in recs if r["spotify_id"] not in pool]
            rec_feats = recco.audio_features(new_ids) if new_ids else {}
            for r in recs:
                sid = r["spotify_id"]
                f = rec_feats.get(sid)
                if sid not in pool and f:
                    pool[sid] = Track(id=sid, name=r["name"], artist=r["artist"],
                                      duration_ms=r["duration_ms"],
                                      tempo=f["tempo"], energy=f["energy"],
                                      danceability=f.get("danceability", 0.6),
                                      valence=f.get("valence", 0.5))
    if verbose:
        print(f"  candidate pool: {len(pool)} tracks with tempo/energy data")
    return list(pool.values())


def build_demo_pool(n: int = 60, seed: int = 3) -> list[Track]:
    """Offline synthetic pool spanning the tempo/energy space a run needs."""
    rng = random.Random(seed)
    moods = [("Ember", 0.35), ("Glide", 0.5), ("Stride", 0.62),
             ("Surge", 0.78), ("Redline", 0.92)]
    pool = []
    for i in range(n):
        mood, base_e = moods[i % len(moods)]
        tempo = rng.choice([84, 88, 92, 150, 156, 160, 165, 170, 175, 180])
        tempo += rng.uniform(-2, 2)
        pool.append(Track(
            id=f"demo{i:03d}", name=f"{mood} #{i // len(moods) + 1}",
            artist="Demo Artist",
            duration_ms=int(rng.uniform(165, 260) * 1000),
            tempo=round(tempo, 1),
            energy=round(min(max(base_e + rng.uniform(-0.08, 0.08), 0.1), 1.0), 2),
        ))
    return pool
