# Cardio Audio

A running coach that speaks in music. It learns your effort rhythm from your
run history — when you warm up, where you habitually fade, when you kick —
and builds a Spotify playlist whose tempo and energy *breathe* with that
rhythm, nudging you a little harder each week.

## How it works

1. **Ingest** — runs come from Strava, GPX exports, or CSVs dropped in
   `data/runs/`. Thin history is blended with a synthetic prior so the model
   works from day one.
2. **Effort model** (`model.py`) — each run's heart rate becomes an effort
   curve (0..1 of heart-rate reserve), aligned on run-fraction, combined with
   recency weighting + shrinkage toward a generic-runner prior. It also
   estimates your week-over-week fitness trend.
3. **Coach** — the target curve keeps your natural shape but softens the
   habitual fade ~30% and raises the pushes ≤4% per week (progressive
   overload), stretching duration ~3%.
4. **Music mapping** (`music.py`) — the curve is segmented into moods
   (warmup / steady / push / recover / finishing kick). Target song BPM is
   locked to your cadence (half/double-time counts), energy follows effort.
5. **Sequencer** (`sequencer.py`) — tiles the segments with tracks from your
   taste pool, minimizing tempo + energy mismatch, no repeats.
6. **Output** — a private Spotify playlist, cue-sheeted to your run.

Track tempo/energy comes from **ReccoBeats** (free, takes Spotify IDs),
since Spotify deprecated its Audio Features API for new apps in 2024.

## Usage

```bash
.venv/bin/python -m cardio_audio.cli demo                 # offline end-to-end demo
.venv/bin/python -m cardio_audio.cli plan                 # your model + coached target
.venv/bin/python -m cardio_audio.cli generate --dry-run   # real music, print only
.venv/bin/python -m cardio_audio.cli generate             # write playlist to Spotify
```

Useful flags: `--duration 30` (minutes), `--week 1` (next week's progression),
`--real-only` (no synthetic backfill).

## Setup

- **Spotify**: client id/secret in `.env` (already set). NOTE: Spotify now
  requires the developer-app owner to hold an active Premium subscription —
  if `generate` returns 403, open <https://developer.spotify.com/dashboard>
  with your Premium account, create/move the app there, update `.env`, and
  delete `.spotify_cache` to re-auth.
- **Strava** (optional): create an app at <https://www.strava.com/settings/api>,
  add `STRAVA_CLIENT_ID` / `STRAVA_CLIENT_SECRET` to `.env`, then run
  `python -m cardio_audio.strava` once to authorize. After that every
  `plan`/`generate` pulls your latest runs automatically.
- **Manual runs**: drop `.gpx` (Garmin/Strava export) or CSV
  (`seconds,hr,speed_ms,cadence`) files into `data/runs/`.

## Roadmap

- Live mode: adjust in-run from watch HR broadcast instead of prediction
- Better sequencing: dynamic programming over song sections (intros/drops)
  so builds land exactly at push starts
- Recovery awareness: ease the coach off after hard weeks (HRV / resting HR)
- Cadence retraining: gradually pull a low-cadence runner toward 170+
