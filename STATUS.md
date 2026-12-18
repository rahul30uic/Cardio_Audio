# Current release — December 2026

The usable pilot now includes persistent SQLite accounts, encrypted OAuth tokens,
validated provider state, CSRF protection, a mobile-friendly planning UI, explicit
preview/save flow, easy/rhythm intentions with opt-in progression, run history,
manual or Strava-linked feedback, decision snapshots, automated tests and CI.
Spotify playlist calls use the 2026 endpoints. Tests and demo browser checks run
without provider credentials. Live provider consent and publication still need
account-holder verification.

See [setup](docs/SETUP.md) and [architecture](docs/ARCHITECTURE.md) for current
behavior. The Render blueprint uses a free web service without a disk.
Local SQLite persists across runs. Hosted history and connections reset on sleep or restart. Music weights remain hand-tuned, and feedback does not yet retrain
a ranker. The model benchmarks below are historical reports, not newly rerun
experiments or proof of effects on mileage/enjoyment.

---

The following is an archived development log. Its old setup steps, quotas, and
statements about absent tests/Git/session persistence are superseded above.

# Cardio Audio — Project Status

*Updated: Jul 12, 2026*

**One-liner:** a running coach that speaks in music — it learns how you actually run
(from Strava heart-rate data), plans next run's effort, and builds a Spotify playlist
whose tempo locks to your footsteps and whose energy follows the plan.

---

## How it works (the pipeline)

```
Strava runs ──► effort model ──► coached target ──► musical segments ──► sequencer ──► Spotify playlist
 (HR, pace,      (what you        (what you          (each phase gets     (pick real
  cadence)        usually do)      should do next)    a BPM + energy)      songs to fit)
```

| Stage | File | Core idea |
|---|---|---|
| Ingest | `strava.py`, `runs.py` | Runs as uniform time series (HR, speed, cadence every 5 s). GPX/CSV also supported. |
| Effort model | `model.py` | HR → effort (0..1 of heart-rate reserve). Averages runs with recency weighting (21-day half-life) + shrinkage toward a generic-runner prior when history is thin. |
| Interval awareness | `model.py` | Each real run's effort curve is checked for a work/rest oscillation. If ≥half of runs are intervals, the coach plans **your recipe** (warmup → N × hard/easy → kick) instead of a smoothed average. |
| Coach | `model.py` | Progressive overload capped at ~4 %/week. Steady runners: softened fade + raised pushes. Interval runners: slightly longer/harder work bouts; longer runs earn extra rounds. |
| Music mapping | `music.py` | Segments ≥2.5 min. Song BPM locks to cadence (half/double-time counts). Energy = 0.25 + 0.85·effort^1.3 (pushes get disproportionately energetic music). |
| Sequencer | `sequencer.py` | Greedy tiling: at each moment pick the cheapest unused track (cost ladder below). |
| Track data | `recco.py` | ReccoBeats (free) supplies tempo/energy/danceability/valence — Spotify deprecated its own audio-features API. |
| Output | `spotify_client.py` | Private playlist, cue-sheeted to the run. |

### The sequencer's cost ladder (why a song wins a slot)

| Term | Weight | Meaning |
|---|---|---|
| Tempo mismatch | 1.0 / BPM | The anchor — footstrike lock is the whole mechanism |
| Energy mismatch | 60 / unit | Music intensity follows planned effort |
| Not in your library | +12 | Recommendations are gap-fillers, never first choice |
| On your heavy rotation | **−8** | Current top tracks (last ~4 weeks) win ties |
| Weak beat (danceability < 0.40) | +40 × shortfall | Can't lock cadence to a buried beat |
| Valence, push/kick only | ±3 | Uplifting music at hard efforts (tiebreak, not a filter) |

Preference order that falls out: **on-repeat > liked > recommendation**.

---

## Where the project is

- ✅ End-to-end pipeline works against real data: Strava → model → playlist
- ✅ **7 real runs logged → the synthetic prior is now OFF**; plans are fitted
  purely from real running (duration caveat below is resolved)
- ✅ Spotify Premium active; playlist created & updated in place:
  [Run Coach · Jul 11 · 75 min](https://open.spotify.com/playlist/4T9SAapudZcdO6MM0E9nyr)
- ✅ Interval style detected & coached: currently **~7 × (6.8 min hard / 4.8 min easy)**
- ✅ Visual check page (energy vs your HR/pace, shared clock):
  <https://claude.ai/code/artifact/09ea4dac-30cf-4b6a-8128-229fbac9314d>
- ✅ **ML pace-change predictor** (`predictor.py`): predicts slowdown/hold/surge
  2 min ahead. **Now trained on real data** (FitRec, `data/pace_model.pkl`,
  tag `fitrec-v1`). See the reality-check table below.
- ✅ **Web app** (`webapp/app.py`): Spotify + Strava OAuth consent flows →
  coached playlist in the browser. Verified end-to-end locally on
  <http://127.0.0.1:8080>. Local single-user token store; see deployment notes
  in the file header before serving strangers.
- ✅ **FitRec/Endomondo dataset processed**: the 6 GB `.npy` (102,992 workouts)
  is filtered to **39,206 running workouts / 753 runners** and cached compactly
  at `data/fitrec_runs.pkl` (193 MB, real-scale HR+speed). Rebuild with
  `scripts/prepare_fitrec.py`; the 6 GB source is not needed again.
  <https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html>

### Pace predictor: synthetic vs real (the honest number)

| | Synthetic runners | **Real runners (FitRec)** |
|---|---|---|
| Held-out accuracy | 85.4% | **63.2%** |
| Majority baseline | 61.2% | 51.8% |
| Macro F1 (vs baseline) | 0.81 (0.25) | **0.55 (0.23)** |
| Test set | 12 runners | 168 unseen runners, 1.28M examples |

**Read this honestly:** the 85% was measuring "can the model reverse-engineer
our synthetic generator's rules" — not skill at predicting humans. On 168 real
runners it beats chance by a clear margin (macro F1 more than doubles) but real
pace changes are genuinely hard: `hold` is easy (0.86 recall), `slowdown` is
hard (0.24 recall). Top features on real data: current pace vs cruise
(`pace_rel`), then its slope; runner-habit features matter less at FitRec's
coarse 300-samples-per-run resolution. **63% is the real capability** — treat
the synthetic model as a pipeline test, this as the truth.

### Transformer vs boosted trees — matched benchmark (`scripts/train_transformer.py`)

PaceFormer: 156K-param, 3-layer transformer encoder over the raw last-3-min
sequence (speed + HR per step, median-so-far normalized), class-balanced loss,
aux head forecasting 2-min-ahead mean HR. Same task, labels, and 506/168
runner split as the GBT. The GBT was then retrained with matched class
balancing (`--balanced`) because the first comparison confounded architecture
with loss weighting:

| Held-out (168 runners, ~1.26M windows) | GBT (plain) | GBT (balanced) | Transformer |
|---|---|---|---|
| Accuracy | **0.632** | 0.604 | 0.600 |
| Macro F1 | 0.548 | **0.569** | 0.566 |
| Slowdown recall | 0.24 | 0.42 | **0.45** |
| Aux HR forecast (2-min mean) | — | — | RMSE 15.5 bpm |

**Finding (the honest one):** with loss weighting matched, the transformer and
boosted trees are statistically tied — the transformer's apparent F1 edge was
the class balancing, not the architecture. On ~10-signal windows at FitRec's
resolution, trees are all you need; the transformer's real value is as the
platform for sequence-native extensions (attention interpretability,
contrastive pretraining, full-resolution personal data). Class balancing
itself is the big win either way: slowdown recall 0.24 → 0.41–0.45.
Artifacts: `data/paceformer.pt`, `data/pace_model_balanced.pkl`,
`reports/transformer_results.json`.

### Few-shot personalization (`scripts/fewshot_eval.py`)

Frozen population model + K runs of a brand-new runner as context (habit
curves + typical duration); scored on the same later runs for every K.
80 held-out runners, 114,729 examples per K:

| K (runs shown) | 0 | 1 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Accuracy | .605 | .605 | .605 | .607 | .607 |
| Macro F1 | .531 | .544 | .546 | .545 | .545 |

**Finding:** one run of context captures nearly all the personalization
benefit (+1.4 macro-F1 pts), saturating by K=3. Consistent with habit
features ranking mid-pack on FitRec's coarse 300-point resampling — on
full-resolution personal data (synthetic cohort, Strava) habit features rank
top-3, so the ceiling is a data-resolution artifact, not a method failure.
Curve: `reports/fewshot_curve.png`.

### Applied ML in the product (Jul 19) — risk-aware placement + replay demo

**Design philosophy (user's call, and the right one):** music moves WITH the
runner, never against them. Surges get ridden — beloved high-energy tracks
staged where they tend to ignite. Fades get cushioned — calm familiar songs
where they tend to arrive, easing perceived exertion instead of rattling a
tired body. (Corrects the earlier "fight the fade with bangers" assumption;
also aligns the product with the model's strongest class — surge recall 0.62.)

- **`risk.py`**: the balanced FitRec model runs over the user's own Strava
  runs → per-2.5-min P(surge)/P(slowdown) map → written onto musical segments.
  On 8 real runs: surge-prone first ~40 min + kick, fade risk 42–70 min
  (matches the observed HR sag). Caveat: minute 0–2 "surge" is the standing
  start; FitRec→Strava domain transfer rests on relative features.
- **`sequencer.py`**: four new cost terms consume the risks (`W_SURGE_RIDE`,
  `W_SURGE_FAV`, `W_FADE_CALM`, `W_FADE_COMFORT`). Visible effect in the
  regenerated playlist: fade window now carries 0.43–0.48-energy comfort
  tracks (below target on purpose); surge pushes carry 0.85–0.90 favorites.
- **`scripts/replay_demo.py`**: replays a recorded run as if live; the model
  fires interventions in real time (optionally driving the actual Spotify
  queue with `--live`), then **grades itself**: on the 91-min Jul 11 run —
  surge alerts 7/12 confirmed (2.1× the 28% base rate); fade alerts 3/8
  (below this run's 53% base — fade detection is honestly weak, but the
  design makes fade errors cheap: a calm song at the wrong time barely costs).
- Honest status: learned model → product decisions is real applied ML; the
  four consumption weights are still hand-set until outcome logging exists.

### Skip-to-surge DJ (`cardio_audio/dj.py`)

Live playback companion: a high-energy, cadence-locked track from your own
library is always **armed**; skip any track mid-song and the DJ injects it
within ~2 s. Your thumb is the surge trigger — works at any model accuracy,
the predictor is optional polish. Design constraint that shaped it: Spotify's
queue is append-only (no remove/reorder), so the track is armed app-side and
injected on skip-detection rather than parked in the queue. Requires the two
playback scopes (added to `SCOPE`; one-time re-auth) + Premium + any active
device. `--dry-run` observes without intervening.

### Usage

```bash
.venv/bin/python -m cardio_audio.cli plan --duration 75      # show the coached plan
.venv/bin/python -m cardio_audio.cli generate --duration 75  # new playlist on Spotify
.venv/bin/python scripts/regen_75.py                         # refresh the existing playlist in place
.venv/bin/python -m cardio_audio.dj                          # skip-to-surge live DJ (--dry-run to test)
.venv/bin/python scripts/train_predictor.py --fitrec         # GBT baseline on real data
.venv/bin/python scripts/train_transformer.py                # transformer benchmark
.venv/bin/python scripts/fewshot_eval.py                     # few-shot personalization curve
```

---

## Decisions taken (and why)

| Decision | Why |
|---|---|
| Taste pool = live liked songs, CSV only as fallback | The CSV was stale; liked songs are the living source |
| Familiarity cost (+12) on recommendations | First playlist was full of unknown songs — recs matched targets *too* well and out-competed your own music |
| Tempo stays the dominant cost | Footstrike-to-beat lock is physiology; everything else is preference |
| Valence is a push/kick tiebreak, **not** a global target | Valence = happiness, not intensity; a dark banger is great for a push |
| Danceability soft floor, not a hard cut | Feature estimates are noisy; a hard cut would silently delete good songs |
| "On repeat" via the top-tracks endpoint (`user-top-read` scope) | Spotify blocked API access to its algorithmic playlists (Nov 2024); top-tracks is the same signal |
| Interval recipe averaged in *parameters*, not time | Averaging timelines cancels out-of-phase surges (the flat-curve problem); rep length/effort average safely |
| Synthetic backfill only while < 6 real runs | Works day one, disappears as real data arrives |
| `coach_target` takes `duration_min` up front | The recipe is in real minutes; stretching a 39-min plan to 75 min would double the bout lengths |

## What changed recently (this session)

| File | Change |
|---|---|
| `model.py` | Fixed crash on HR-less runs (duration/weights mismatch) · `detect_intervals()` · `IntervalRecipe` on the profile · interval-aware `coach_target` (+ last-round-needs-no-rest fix) |
| `sequencer.py` | Cost ladder: familiarity, on-repeat bonus, danceability floor, push/kick valence · new Track fields |
| `spotify_client.py` | `user-top-read` scope · `top_tracks()` · `taste_tracks()` (liked ∪ top, flagged) |
| `pool.py` | Taste tracks marked familiar/on-repeat; features threaded through |
| `cli.py` | Liked-songs taste source with CSV fallback · interval style in `plan` output · duration passthrough |
| `scripts/` | `regen_75.py` (update playlist in place), `export_viz.py` (chart data) — rescued from scratch space |

### Jul 12

| File | Change |
|---|---|
| `runs.py` | Interval archetype in `effort_template` · `population()` — diverse synthetic crowd (~35% interval runners) |
| `predictor.py` | **New**: live-computable features, leakage-free habit curves, slowdown/hold/surge labels · `load_fitrec_pkl` for the compact real dataset · short-run / large-dt / all-NaN-cadence guards found via real data |
| `scripts/train_predictor.py` | **New**: runner-level split, baselines, permutation importance · `--fitrec` flag · auto-drops all-missing feature columns |
| `scripts/prepare_fitrec.py` | **New**: one-time 6 GB→193 MB conversion; picks real-scale `tar_` fields (plain fields are z-normalized), sanity-filters HR range |
| `scripts/inspect_fitrec.py` | **New**: reads `.npy` header without loading 6 GB |
| `strava.py` | `fetch_runs(access_token=…)` for per-user web use |
| `webapp/app.py` | **New**: Flask app — Spotify/Strava OAuth, refresh handling, generate flow with preview mode |

### Jul 18–19

| File | Change |
|---|---|
| `seq_model.py` | **New**: PaceFormer transformer (PyTorch, MPS) — raw-sequence input, class head + aux HR-forecast head |
| `scripts/train_transformer.py` | **New**: trains + benchmarks on the identical runner split |
| `scripts/train_predictor.py` | `--balanced` flag (matched class-weighting; saves `pace_model_balanced.pkl` separately) |
| `scripts/fewshot_eval.py` | **New**: K-run personalization curve on frozen population model |
| `dj.py` | **New**: skip-to-surge live DJ (armed track + skip detection + queue injection) |
| `spotify_client.py` | Added playback-state/modify scopes (one-time re-auth on next use) |

## Known caveats (glance before trusting numbers)

- ⚠️ **Hardcoded numbers are still hardcoded.** The tuning plan (log cue sheets +
  listening history, then cross-validate model constants and fit taste weights
  from skips) is designed but **not built**. The predictor's leave-runners-out
  evaluation in `scripts/train_predictor.py` is the template to reuse.
- ⚠️ The pace predictor knows synthetic physiology only — don't trust it on real
  runners until retrained on FitRec / logged runs.
- ⚠️ `hr_rest ≈ 95` is "quietest moment while running," not true resting HR.
- ⚠️ Runs without HR are invisible to the effort model — wear the strap.
- ⚠️ Web app is deploy-ready but NOT yet live: `Dockerfile` + `render.yaml`
  shipped, per-visitor sessions + OAuth `state` + no-auth `/demo` mode built.
  Remaining steps are account-holder actions (see "Going live" below).
  Spotify dev mode = max 25 allowlisted users (the `/demo` page is what
  anonymous visitors/recruiters get); Strava default = 1-athlete cap.
  Single-worker in-memory sessions by design (fine at demo scale).
- ⚠️ No git repo, no tests yet.
- ✅ ~~Synthetic prior skews duration~~ — resolved: ≥6 real runs logged.

## Going live (the resume link) — remaining account-holder steps

1. Push the repo to GitHub (public or private).
2. Create a Render account → New → Blueprint → point at the repo
   (`render.yaml` drives it; free tier). First deploy gives the URL.
3. In Render env vars: set the four Spotify/Strava credentials, `BASE_URL`
   to the assigned URL, `CONTACT_EMAIL` to yours.
4. Spotify developer dashboard → app settings → add redirect URI
   `{BASE_URL}/callback`; User Management → add allowlisted emails (≤25).
5. Strava API settings → Authorization Callback Domain → the Render host;
   request athlete-cap raise if inviting others.
6. Redeploy. Resume link = the Render URL (anonymous visitors land on the
   no-auth `/demo`; allowlisted users connect accounts for real playlists).
   Free-tier note: the service sleeps when idle — first click may take ~40 s
   to wake. Keep-alive ping or a paid tier fixes that if it bothers you.

## What can be done next (in rough priority)

1. **`git init` + a small pytest suite** — now guarding model, sequencer, predictor, and webapp
2. **Logging + evaluation** (the hardcoded-numbers plan): save cue sheets per generate, snapshot post-run listening, score cadence-lock % and effort-adherence per run
3. **Download FitRec, retrain the predictor on real runners** (`predictor.load_fitrec` is ready; validate field names against the download)
4. **Deploy the web app**: pick a host (Fly/Render/Railway), per-user token store, register HTTPS redirects, request Spotify extended quota + Strava athlete-cap raise
5. **`generate --update`** — promote `scripts/regen_75.py` into the CLI
6. **Cache ReccoBeats features** — cuts generate from ~1 min to seconds
7. **Structure-aware sequencing**: song drops land on work-bout starts
8. **Variety penalty** so week 2 ≠ week 1; then live mode (watch HR) later
9. **Wire the predictor into the product**: mid-run it forecasts fades 2 min out — the future live mode can queue a surge song *before* the fade happens
