"""Skip-to-surge DJ: while you run, a high-energy cadence-matched song from
your own library is always ARMED. Skip the current track and the DJ injects
it — your thumb is the surge trigger, no prediction accuracy required.

Why armed app-side instead of parked in Spotify's queue: the queue is
append-only (no remove/reorder), so a pre-queued song would force itself into
the run even if you never skip. Instead we poll playback (~2 s); when a skip
is detected we queue the armed track and jump to it. Cost: the planned next
track plays for a beat before the surge lands, and one planned track gets
passed over. Runs anywhere (laptop at home is fine) — Spotify Connect
controls whatever device is playing.

  .venv/bin/python -m cardio_audio.dj             # live
  .venv/bin/python -m cardio_audio.dj --dry-run   # log only, never intervenes

First run asks for the new playback-control permissions in the browser.
"""

from __future__ import annotations

import argparse
import time

from . import recco, spotify_client
from .music import tempo_distance

POLL_S = 2.0        # playback poll interval
END_GRACE_MS = 10_000   # ended within 10s of track end -> natural advance, not a skip
MIN_ENERGY = 0.70
MIN_DANCE = 0.50
MAX_TEMPO_DIST = 6.0


def surge_candidates(sp, cadence: float, verbose: bool = True) -> list[dict]:
    """High-energy, beat-locked tracks from the user's own music, best first."""
    taste = spotify_client.taste_tracks(sp)
    feats = recco.audio_features([t["spotify_id"] for t in taste])
    out = []
    for t in taste:
        f = feats.get(t["spotify_id"])
        if not f:
            continue
        if f["energy"] < MIN_ENERGY or f.get("danceability", 0) < MIN_DANCE:
            continue
        dist = tempo_distance(f["tempo"], cadence)
        if dist > MAX_TEMPO_DIST:
            continue
        out.append({**t, "energy": f["energy"], "tempo": f["tempo"],
                    "score": (2.0 if t.get("on_repeat") else 0.0)
                             + f["energy"] - 0.05 * dist})
    out.sort(key=lambda x: -x["score"])
    if verbose:
        print(f"surge pool: {len(out)} tracks locking to {cadence:.0f} steps/min")
        for t in out[:5]:
            print(f"  {t['name']} — {t['artist']}  "
                  f"[{t['tempo']:.0f} bpm, energy {t['energy']:.2f}"
                  + (", on repeat" if t.get("on_repeat") else "") + "]")
    return out


def target_cadence(default: float = 165.0) -> float:
    """Runner's cadence from the fitted model when Strava history is at hand."""
    try:
        import numpy as np
        from . import model, strava
        runs = strava.fetch_runs()
        prof = model.fit(runs)
        return float(np.median(prof.cadence_curve))
    except Exception:
        return default


def run_dj(dry_run: bool = False, cadence: float | None = None) -> None:
    sp = spotify_client.client()
    cad = cadence or target_cadence()
    pool = surge_candidates(sp, cad)
    if not pool:
        print("No surge candidates found — is the taste pool reachable?")
        return
    armed = pool.pop(0)
    print(f"\nARMED: {armed['name']} — {armed['artist']}   "
          f"(skip any track to surge{' — DRY RUN' if dry_run else ''})")

    last_id, last_progress, last_dur = None, 0, 0
    expect_id = None  # track we injected ourselves; not a user skip
    while True:
        try:
            pb = sp.current_playback()
        except Exception as e:
            print(f"  ! playback poll failed ({e}); retrying")
            time.sleep(POLL_S * 2)
            continue
        if not pb or not pb.get("is_playing") or not pb.get("item"):
            time.sleep(POLL_S)
            continue
        tid = pb["item"]["id"]
        progress = pb.get("progress_ms", 0)
        dur = pb["item"]["duration_ms"]

        if last_id is not None and tid != last_id:
            if tid == expect_id:
                expect_id = None       # our own injection landing
            elif last_progress < last_dur - END_GRACE_MS:
                # user skipped mid-track -> surge
                name = f"{armed['name']} — {armed['artist']}"
                if dry_run:
                    print(f"  skip detected -> would inject: {name}")
                else:
                    try:
                        sp.add_to_queue(f"spotify:track:{armed['spotify_id']}")
                        sp.next_track()
                        expect_id = armed["spotify_id"]
                        print(f"  skip detected -> SURGING: {name}")
                    except Exception as e:
                        print(f"  ! injection failed ({e}) — is a device active?")
                if pool:
                    armed = pool.pop(0)
                    print(f"  re-armed: {armed['name']} — {armed['artist']}")
                else:
                    print("  surge pool exhausted")
                    return
            # else: track ended naturally; planned sequence continues

        last_id, last_progress, last_dur = tid, progress, dur
        time.sleep(POLL_S)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="log skips and intended injections; never intervene")
    ap.add_argument("--cadence", type=float, default=None,
                    help="target steps/min (default: from your fitted model)")
    args = ap.parse_args()
    try:
        run_dj(dry_run=args.dry_run, cadence=args.cadence)
    except KeyboardInterrupt:
        print("\nDJ stopped.")
