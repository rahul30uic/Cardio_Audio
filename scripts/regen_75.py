"""Regenerate a 75-min coached playlist and replace the existing one in place."""
import os
import sys
from datetime import date

sys.path.insert(0, "/Users/rahulreddy/PycharmProjects/cardio-audio")
os.chdir("/Users/rahulreddy/PycharmProjects/cardio-audio")

from cardio_audio import model, pool, spotify_client, strava
from cardio_audio.music import segment_run
from cardio_audio.runs import load_runs_dir, synthetic_history
from cardio_audio.sequencer import describe, sequence

PLAYLIST_ID = "4T9SAapudZcdO6MM0E9nyr"
DURATION_MIN = 75.0

runs = load_runs_dir("data/runs") if os.path.isdir("data/runs") else []
runs += strava.fetch_runs()
if len(runs) < 6:
    runs += synthetic_history(weeks=8, seed=7)

profile = model.fit(runs)
effort, cadence, _ = model.coach_target(profile, week_offset=0,
                                        duration_min=DURATION_MIN)
segs = segment_run(effort, cadence, DURATION_MIN)

from cardio_audio import risk
risk.annotate_segments(segs, [r for r in runs if r.source != "synthetic"])

sp = spotify_client.client()
taste = spotify_client.taste_tracks(sp)
tracks = pool.build_real_pool(taste, segs)
playlist = sequence(segs, tracks)

print(f"Playlist ({playlist.duration_s / 60:.0f} min of music):")
print(describe(playlist))
fam = sum(1 for p in playlist.placed if p.track.familiar)
print(f"\n{fam}/{len(playlist.placed)} tracks from liked songs")

sp.playlist_replace_items(PLAYLIST_ID, playlist.uris)
name = f"Run Coach · {date.today():%b %d} · {DURATION_MIN:.0f} min"
sp.playlist_change_details(PLAYLIST_ID, name=name)
print(f"\nReplaced contents of playlist: {name}")
print(f"https://open.spotify.com/playlist/{PLAYLIST_ID}")
