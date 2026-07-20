"""Load the 6 GB FitRec .npy ONCE, keep only running workouts with heart rate
and speed, downcast to float32, and save a compact file for training.

After this runs, use data/fitrec_runs.pkl (small) and never touch the 6 GB
file again.
"""
import os
import pickle
import sys
import time

import numpy as np

SRC = "/Users/rahulreddy/Downloads/processed_endomondoHR_proper_interpolate.npy"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "data", "fitrec_runs.pkl")


def pick(keys, *candidates):
    """First candidate key that exists (case-insensitive)."""
    low = {k.lower(): k for k in keys}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


def main():
    t0 = time.time()
    print(f"Loading {SRC} … (6 GB pickle, expect a minute+)", flush=True)
    arr = np.load(SRC, allow_pickle=True)
    arr = arr.ravel()  # shape was (1, N)
    print(f"  loaded {len(arr):,} records in {time.time() - t0:.0f}s", flush=True)

    rec0 = arr[0]
    keys = list(rec0.keys()) if isinstance(rec0, dict) else []
    print(f"\nrecord 0 is a {type(rec0).__name__} with keys: {keys}", flush=True)
    for k in keys:
        v = rec0[k]
        if isinstance(v, (list, np.ndarray)):
            v = np.asarray(v)
            print(f"  {k:<16} seq len={len(v)} dtype={v.dtype} head={v[:3]}", flush=True)
        else:
            print(f"  {k:<16} {type(v).__name__} = {v}", flush=True)

    k_sport = pick(keys, "sport", "sport_type", "activity")
    k_user = pick(keys, "userId", "user_id", "user")
    # the plain heart_rate/derived_speed fields are z-score normalized (can be
    # negative); the tar_ fields hold the real-scale bpm / speed we need.
    k_hr = pick(keys, "tar_heart_rate", "heart_rate", "heartrate", "hr")
    k_spd = pick(keys, "tar_derived_speed", "derived_speed", "speed", "velocity")
    k_ts = pick(keys, "timestamp", "time", "since_begin")
    print(f"\nusing keys -> sport={k_sport} user={k_user} hr={k_hr} "
          f"speed={k_spd} ts={k_ts}", flush=True)

    sports = {}
    kept = []
    for rec in arr:
        if not isinstance(rec, dict):
            continue
        sp = rec.get(k_sport, "?") if k_sport else "?"
        sports[sp] = sports.get(sp, 0) + 1
        is_run = (not k_sport) or ("run" in str(sp).lower())
        if not is_run or k_hr is None or k_spd is None:
            continue
        hr = np.asarray(rec[k_hr], dtype=np.float32)
        spd = np.asarray(rec[k_spd], dtype=np.float32)
        if len(hr) < 30 or len(spd) != len(hr):
            continue
        med_hr = float(np.nanmedian(hr))
        if not (50 <= med_hr <= 210):  # drop implausible / mis-scaled sequences
            continue
        item = {"user": rec.get(k_user, -1),
                "hr": hr, "speed": np.clip(spd, 0, None)}
        if k_ts:
            item["t"] = np.asarray(rec[k_ts], dtype=np.float64)
        kept.append(item)

    print(f"\nsport histogram: "
          + ", ".join(f"{s}:{n}" for s, n in sorted(sports.items(),
                                                     key=lambda x: -x[1])[:8]), flush=True)
    print(f"kept {len(kept):,} running workouts with HR+speed", flush=True)
    if kept:
        mh = np.array([np.nanmedian(k["hr"]) for k in kept])
        ms = np.array([np.nanmedian(k["speed"]) for k in kept])
        users = len({k["user"] for k in kept})
        print(f"  median HR   p10/50/90: {np.percentile(mh, [10,50,90]).round(0)}", flush=True)
        print(f"  median speed p10/50/90: {np.percentile(ms, [10,50,90]).round(1)}", flush=True)
        print(f"  distinct users: {users:,}", flush=True)

    del arr
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump(kept, f, protocol=4)
    print(f"saved -> {OUT} ({os.path.getsize(OUT) / 1e6:.0f} MB) "
          f"in {time.time() - t0:.0f}s total", flush=True)


if __name__ == "__main__":
    main()
