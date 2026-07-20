"""Replay demo: the predictive DJ working against one of your real recorded
runs, replayed as if live.

The run's sensor stream is fed to the trained model tick by tick (every
feature is causal — nothing peeks ahead). When P(surge) spikes, the DJ arms/
queues a high-energy track to ride the wave; when P(slowdown) spikes, it
eases the music down to keep the fade kind. Philosophy: music moves WITH the
runner, never against them.

At the end it grades itself honestly: how many alerts were followed by the
real thing within the 2-minute horizon?

  .venv/bin/python scripts/replay_demo.py               # terminal only
  .venv/bin/python scripts/replay_demo.py --speed 120   # faster playback
  .venv/bin/python scripts/replay_demo.py --live        # drive real Spotify queue
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cardio_audio import predictor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SURGE_T = 0.45      # P(surge) alert threshold
FADE_T = 0.45       # P(slowdown) alert threshold
COOLDOWN_S = 240    # min gap between interventions

ap = argparse.ArgumentParser()
ap.add_argument("--speed", type=float, default=60.0,
                help="replay speed-up (60 = 1 run-minute per real second)")
ap.add_argument("--run", type=int, default=None,
                help="which run to replay (default: longest with HR)")
ap.add_argument("--live", action="store_true",
                help="actually drive the Spotify queue (needs active device)")
args = ap.parse_args()

from cardio_audio import strava
runs = [r for r in strava.fetch_runs() if not np.all(np.isnan(r.hr))]
run = runs[args.run] if args.run is not None else \
    max(runs, key=lambda r: r.duration_min)
print(f"Replaying: {run.meta.get('name', run.source)} — "
      f"{run.start:%b %d}, {run.duration_min:.0f} min\n")

with open(os.path.join(HERE, "data", "pace_model_balanced.pkl"), "rb") as f:
    bundle = pickle.load(f)
clf = bundle["model"]
keep = [i for i, f_ in enumerate(predictor.FEATURES) if f_ in bundle["features"]]

others = [r for r in runs if r is not run]
typical = float(np.median([r.duration_min for r in others]) if others
                else run.duration_min)
X, y = predictor.run_examples(run, others, typical)  # causal windows, in order
proba = clf.predict_proba(X[:, keep])
elapsed = X[:, predictor.FEATURES.index("elapsed_min")]

sp = armed = None
if args.live:
    import spotipy
    from cardio_audio import dj, spotify_client
    sp = spotify_client.client()
    pool = dj.surge_candidates(sp, dj.target_cadence(), verbose=False)
    calm_pool = [t for t in spotify_client.taste_tracks(sp)][:0]  # calm side below

alerts = []          # (kind, window_index)
last_fire = -1e9
for i in range(len(X)):
    t_min = elapsed[i]
    p_slow, p_surge = proba[i, 0], proba[i, 2]
    bar = "▁▂▃▄▅▆▇█"[min(int(p_surge * 8), 7)]
    line = f"{int(t_min):3d}:{int(t_min % 1 * 60):02d}  surge {p_surge:.2f} {bar}  fade {p_slow:.2f}"
    fired = ""
    if t_min * 60 - last_fire >= COOLDOWN_S:
        if p_surge >= SURGE_T:
            fired = "⚡ SURGE building — queueing a high-energy favorite"
            alerts.append(("surge", i))
            last_fire = t_min * 60
            if sp and pool:
                trk = pool.pop(0)
                try:
                    sp.add_to_queue(f"spotify:track:{trk['spotify_id']}")
                    fired += f" [{trk['name']}]"
                except Exception as e:
                    fired += f" [queue failed: {e}]"
        elif p_slow >= FADE_T:
            fired = "~ fade coming — easing the music down"
            alerts.append(("fade", i))
            last_fire = t_min * 60
    if fired:
        print(f"{line}   {fired}")
    elif i % 4 == 0:
        print(line)
    time.sleep(predictor.STEP_S / args.speed)

# ---- honest self-grading: was each alert followed by the real thing? ----
print("\n— Self-grading (alert vs what the recorded run actually did) —")
hits = {"surge": [0, 0], "fade": [0, 0]}
label_of = {"surge": 2, "fade": 0}
for kind, i in alerts:
    hits[kind][1] += 1
    if y[i] == label_of[kind]:
        hits[kind][0] += 1
for kind, (h, n) in hits.items():
    if n:
        print(f"  {kind:>5}: {h}/{n} alerts confirmed within the 2-min horizon")
base = {predictor.CLASSES[i]: f"{np.mean(y == i):.0%}" for i in range(3)}
print(f"  base rates in this run: {base}")
