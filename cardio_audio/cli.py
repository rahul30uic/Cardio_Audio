"""Cardio Audio CLI.

  demo      offline end-to-end: synthetic runner -> effort model -> playlist plan
  plan      fit the model on your real runs (data/runs/) and show the coached target
  generate  full pipeline with real music; writes the playlist to Spotify
            (use --dry-run to print it instead)
"""

from __future__ import annotations

import argparse
import os
from datetime import date

from . import model, pool, spotify_client
from .music import segment_run
from .runs import load_runs_dir, synthetic_history
from .sequencer import describe, sequence

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(HERE, "data", "runs")
TOP_TRACKS_CSV = os.path.expanduser("~/my_top_tracks.csv")


def _load_history(args) -> tuple[list, str]:
    real = load_runs_dir(RUNS_DIR) if os.path.isdir(RUNS_DIR) else []
    if os.path.exists(os.path.join(HERE, ".strava_cache")) and not args.synthetic_only:
        try:
            from . import strava
            real += strava.fetch_runs()
        except Exception as e:
            print(f"  ! Strava fetch failed ({e}); using local files only")
    if real and not args.synthetic_only:
        note = f"{len(real)} real run(s)"
        if len(real) < 6 and not args.real_only:
            # thin history: blend in synthetic backfill so the model has a prior
            synth = synthetic_history(weeks=args.weeks, seed=args.seed)
            note += f" + {len(synth)} synthetic backfill runs"
            return real + synth, note
        return real, note
    synth = synthetic_history(weeks=args.weeks, seed=args.seed)
    return synth, f"{len(synth)} synthetic runs ({args.weeks} weeks)"


def _fit_and_target(args):
    runs, note = _load_history(args)
    print(f"History: {note}")
    profile = model.fit(runs)
    print(f"Runner:  HR {profile.hr_rest:.0f}-{profile.hr_max:.0f}, "
          f"typical run {profile.typical_duration_min:.0f} min, "
          f"trend {profile.trend_per_week:+.3f} effort/week")
    iv = profile.intervals
    if iv:
        if iv.is_interval_style:
            print(f"Style:   intervals ({iv.n_detected}/{iv.n_runs} real runs) — "
                  f"~{iv.reps:.0f} × ({iv.work_min:.1f} min hard @ {iv.effort_hi:.2f}"
                  f" / {iv.rest_min:.1f} min easy @ {iv.effort_lo:.2f}); "
                  f"target below is built from this recipe")
        else:
            print(f"Style:   steady ({iv.n_detected}/{iv.n_runs} real runs "
                  f"read as intervals)")

    effort, cadence, duration = model.coach_target(
        profile, week_offset=args.week, duration_min=args.duration)
    print(f"\nHabitual effort curve ({profile.n_runs} runs):")
    print(f"  {model.sparkline(profile.effort_curve)}")
    print(f"Coached target for next run ({duration:.0f} min, week +{args.week}):")
    print(f"  {model.sparkline(effort)}")

    segs = segment_run(effort, cadence, duration)

    from . import risk
    real = [r for r in runs if r.source != "synthetic"]
    risk.annotate_segments(segs, real)

    print(f"\nRun plan — {len(segs)} segments:")
    for s in segs:
        m0, m1 = int(s.start_s // 60), int(s.end_s // 60)
        tag = ""
        if s.surge_risk >= 0.6:
            tag = f"  ⚡ surge-prone ({s.surge_risk:.1f})"
        elif s.fade_risk >= 0.6:
            tag = f"  ~ fade-prone ({s.fade_risk:.1f})"
        print(f"  {m0:2d}-{m1:2d} min  {s.label:<14} effort {s.effort:.2f}  "
              f"{s.bpm:.0f} steps/min  energy {s.energy:.2f}{tag}")
    return segs, duration


def cmd_demo(args):
    args.synthetic_only = True
    segs, _ = _fit_and_target(args)
    tracks = pool.build_demo_pool()
    playlist = sequence(segs, tracks)
    print(f"\nPlaylist ({playlist.duration_s / 60:.0f} min of music, offline demo pool):")
    print(describe(playlist))


def cmd_plan(args):
    _fit_and_target(args)


def cmd_generate(args):
    segs, duration = _fit_and_target(args)

    sp = None
    taste, source = [], ""
    try:
        sp = spotify_client.client()
        taste = spotify_client.taste_tracks(sp)
        n_hot = sum(1 for t in taste if t.get("on_repeat"))
        source = f"your Spotify liked songs ({n_hot} on heavy rotation)"
    except Exception as e:
        print(f"  ! could not fetch liked songs ({e}); trying CSV fallback")
    if not taste and os.path.exists(TOP_TRACKS_CSV):
        taste = spotify_client.top_tracks_csv(TOP_TRACKS_CSV)
        source = TOP_TRACKS_CSV
    if not taste:
        print("No taste source found — export your top tracks first.")
        return
    print(f"\nTaste anchor: {len(taste)} tracks from {source}")
    tracks = pool.build_real_pool(taste, segs)
    playlist = sequence(segs, tracks)
    print(f"\nPlaylist ({playlist.duration_s / 60:.0f} min of music):")
    print(describe(playlist))

    if args.dry_run:
        print("\n(dry run — nothing written to Spotify)")
        return

    sp = sp or spotify_client.client()
    name = f"Run Coach · {date.today():%b %d} · {duration:.0f} min"
    desc = ("Auto-generated by cardio-audio: tuned to your predicted effort "
            "curve — warmup, pushes and recoveries land where you need them.")
    url = spotify_client.create_playlist(sp, name, playlist.uris, desc)
    print(f"\nCreated Spotify playlist: {name}\n{url}")


def main():
    p = argparse.ArgumentParser(prog="cardio-audio", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in [("demo", cmd_demo), ("plan", cmd_plan),
                     ("generate", cmd_generate)]:
        sp_ = sub.add_parser(name)
        sp_.add_argument("--duration", type=float, default=None,
                         help="run length in minutes (default: coached)")
        sp_.add_argument("--week", type=int, default=0,
                         help="progression offset: 0=this week, 1=next…")
        sp_.add_argument("--weeks", type=int, default=8,
                         help="weeks of synthetic history")
        sp_.add_argument("--seed", type=int, default=7)
        sp_.add_argument("--synthetic-only", action="store_true")
        sp_.add_argument("--real-only", action="store_true",
                         help="never blend synthetic backfill")
        if name == "generate":
            sp_.add_argument("--dry-run", action="store_true")
        sp_.set_defaults(fn=fn)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
