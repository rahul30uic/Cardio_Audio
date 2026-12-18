# Cardio Audio

## Use the app

[Open Cardio Audio](https://cardio-audio.onrender.com/) or [try the demo](https://cardio-audio.onrender.com/demo).
The free host clears connections, plans and feedback when it sleeps or restarts.
Playlists saved to Spotify remain there. Local SQLite installations retain history.

The web app includes encrypted connections, easy-run
and rhythm-based plans, playlist previews, explicit Spotify saving, a run journal,
optional Strava activity linking, and post-run enjoyment/music-fit feedback.

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m webapp.app
```

Open **http://127.0.0.1:8080**. The demo needs no accounts.
Personalized playlists require Spotify and Strava with at least one recent
run that includes heart-rate data. Your existing `.env`
can supply provider credentials; the web app requests its own account consent.
Progression is optional and off by default. Feedback is collected for future
improvements; song-selection weights are still a documented rules baseline.

- [Setup, provider access, and deployment](docs/SETUP.md)
- [Architecture and step-by-step learning guide](docs/ARCHITECTURE.md)
- Checks: `.venv/bin/python -m pytest`
- Browser checks: `.venv/bin/python scripts/browser_smoke.py` (install Chromium first)

## Why

If you've ever tried to get into running, you know the biggest challenge is
the constant negotiation in your head between what your mind wants and what
your body wants. At every moment you're pushing, and your body just wants to
stop. Sports science has a name for how hard that feels: perceived exertion.

The thing that helps me manage that internal dialogue is music. When the
right song plays at the right time, you forget about the pain and just fly.
It's a joyous feeling. The closest thing to flight in my books.

Streaming services know this. They have personalized running playlists,
curated ones too, and they help me a lot. But they share one flaw: they are
built almost entirely to hype you up. Most people starting out can only run
in intervals, and when you slow down to recover, you've still got some
180 BPM track blaring in your ears. That's the mismatch: the most intense
songs hit exactly when you're at your limit, fighting for breath.

Music can work the other way too. Just as the right song can lift you into a
surge, a calm, familiar song at the right moment can help you settle, catch
your breath, and recover. So what if a playlist understood both effects, knew
your runs well enough to see each moment coming, and used your own music to
meet it?

That's the shot this project takes. Cardio Audio builds a picture of how you
actually run from your logged Strava runs. Underneath it sits a model trained
on about 39,000 real runs, using pace and heart rate to predict when a runner
is about to surge or slow down. The sequencer turns those signals into a
playlist from your own library, biased toward your favorites, so the music
moves with you rather than against you: driving tracks where you tend to
ignite, calm ones where you tend to fade. You stop managing the run and just
go with the flow of the music.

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

- **Spotify**: client id/secret in `.env`. NOTE: Spotify now
  requires the developer-app owner to hold an active Premium subscription —
  if `generate` returns 403, open <https://developer.spotify.com/dashboard>
  with your Premium account, create/move the app there, update `.env`, and
  delete `.spotify_cache` to re-auth.
- **Strava** (required for personalized web plans, optional for the CLI): create an app at <https://www.strava.com/settings/api>,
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
