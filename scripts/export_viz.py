"""Export run streams + playlist energy profile as JSON for the chart."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/Users/rahulreddy/PycharmProjects/cardio-audio")
os.chdir("/Users/rahulreddy/PycharmProjects/cardio-audio")

from cardio_audio import model, recco, spotify_client, strava
from cardio_audio.music import segment_run
from cardio_audio.runs import load_runs_dir, synthetic_history

PLAYLIST_ID = "4T9SAapudZcdO6MM0E9nyr"
DURATION_MIN = 75.0
STEP_S = 15.0

out = {}

# ---- runs (recent, real) ----
real = strava.fetch_runs()
runs_out = []
for r in real:
    if r.start.year < 2026:
        continue  # stale one-off from last September
    n = len(r.hr)
    t = np.arange(n) * r.dt
    grid = np.arange(0, t[-1], STEP_S)
    def rs(v):
        return np.interp(grid, t, v)
    hr = rs(r.hr)
    speed = rs(r.speed)
    with np.errstate(divide="ignore"):
        pace = np.where(speed > 0.5, 1000.0 / speed / 60.0, np.nan)  # min/km
    runs_out.append({
        "label": f"{r.start:%b %-d} · {r.meta.get('name', 'Run')}",
        "t_min": [round(x / 60.0, 2) for x in grid],
        "hr": [None if np.isnan(v) else round(v, 1) for v in hr],
        "pace": [None if (v is None or np.isnan(v) or v > 12) else round(v, 2)
                 for v in pace],
        "has_hr": bool(not np.all(np.isnan(hr))),
    })
out["runs"] = runs_out

# ---- coached segments for the 75-min plan ----
history = load_runs_dir("data/runs") if os.path.isdir("data/runs") else []
history += real
if len(history) < 6:
    history += synthetic_history(weeks=8, seed=7)
profile = model.fit(history)
effort, cadence, _ = model.coach_target(profile, week_offset=0,
                                        duration_min=DURATION_MIN)
segs = segment_run(effort, cadence, DURATION_MIN)
out["segments"] = [{
    "start_min": round(s.start_s / 60.0, 2),
    "end_min": round(s.end_s / 60.0, 2),
    "label": s.label,
    "energy": round(s.energy, 2),
} for s in segs]
out["profile"] = {"hr_rest": round(profile.hr_rest), "hr_max": round(profile.hr_max)}

# ---- the actual playlist, in order, with energies ----
sp = spotify_client.client()
items, offset = [], 0
while True:
    page = sp.playlist_items(PLAYLIST_ID, offset=offset, limit=100)
    items += page["items"]
    if not page.get("next"):
        break
    offset += 100
ids = [it["track"]["id"] for it in items if it.get("track")]
feats = recco.audio_features(ids)
tracks, cue = [], 0.0
for it in items:
    t = it["track"]
    f = feats.get(t["id"], {})
    tracks.append({
        "name": t["name"],
        "artist": ", ".join(a["name"] for a in t["artists"]),
        "start_min": round(cue / 60.0, 2),
        "dur_min": round(t["duration_ms"] / 60000.0, 2),
        "energy": round(f.get("energy", 0), 2) if f else None,
        "tempo": round(f.get("tempo", 0)) if f else None,
    })
    cue += t["duration_ms"] / 1000.0
out["playlist"] = tracks

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viz_data.json")
with open(path, "w") as fh:
    json.dump(out, fh)
print(f"runs: {[r['label'] for r in runs_out]}")
print(f"segments: {len(out['segments'])}, tracks: {len(tracks)}, "
      f"missing energy: {sum(1 for t in tracks if t['energy'] is None)}")
print(f"wrote {path} ({os.path.getsize(path)} bytes)")
