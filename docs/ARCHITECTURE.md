# Cardio Audio: an architecture you can learn from

The first usable release closes the product loop: connect → choose a run →
preview → save a playlist → record the run → give feedback. A trained pace
predictor informs placement, while music ranking remains a transparent rules
baseline. No improvement in enjoyment or mileage has yet been established.

## Follow one request

```mermaid
flowchart LR
    UI[Browser forms] --> App[Flask routes]
    App --> Auth[OAuth and token refresh]
    Auth --> DB[(SQLite)]
    App --> Plan[Planning service]
    Plan --> Runs[Strava history for personal plans, simulated runs for demos]
    Runs --> Effort[Effort model and run intention]
    Effort --> Segments[Musical phases]
    Segments --> Rank[Candidate pool and sequencing]
    Rank --> DB
    DB --> Preview[Preview and journal]
    Preview --> Spotify[Explicit save to Spotify]
    Preview --> Feedback[Run details and feedback]
    Feedback --> DB
```

| Read in this order | Responsibility | Concept to study |
|---|---|---|
| `webapp/templates/home.html`, `plan.html` | User controls and feedback | Objective definition; explicit labels |
| `webapp/app.py` | Validation, ownership, preview/save workflow | Application boundaries; idempotency |
| `webapp/auth.py` | Provider consent, stable account identity, refresh | OAuth state; browser sessions versus provider tokens |
| `webapp/storage.py` | Users, encrypted tokens, plans, activities, feedback | Relational modeling; transactions; data isolation |
| `webapp/planning.py` | Orchestrate a run plan and save decision evidence | Separation of prediction, decisions, and outcomes |
| `cardio_audio/model.py`, `music.py` | History → effort → musical phases | Priors, feature engineering, context |
| `cardio_audio/risk.py`, `predictor.py` | Historical surge/fade tendencies | Domain transfer; calibration; forecasting |
| `cardio_audio/pool.py`, `sequencer.py` | Retrieve candidates and pick songs | Retrieval versus ranking; constrained selection |
| `tests/`, `scripts/browser_smoke.py` | Behavioral checks | Reproducibility and integration testing |

## Accounts and persistence

A browser holds a signed opaque user ID and CSRF token, never provider tokens.
Spotify login maps its provider ID to a persistent internal account. Anonymous
demo records belong to that browser and are not merged into an authenticated
account. Strava can only attach after Spotify login. Both callbacks validate a
random state tied to that browser, consume it once, and reject it after ten
minutes. All application writes use CSRF-protected POST forms.

The database schema is version 1 (`PRAGMA user_version`). Future schema changes
need explicit migrations rather than silently relying on `CREATE IF NOT EXISTS`.
Each operation uses a short connection with foreign keys and transactions;
SQLite WAL supports the single-host threaded pilot. Tokens are encrypted at
rest. Every plan, activity, and feedback lookup is scoped to the requesting user.

## Preview and publication are different events

Generating a plan only creates a local preview. A unique form request key makes
resubmission return the same plan. Spotify publication requires a separate POST.
An atomic status transition prevents simultaneous duplicate publication. Once
Spotify returns a playlist ID, it is saved before replacing playlist contents;
a failed item write can safely retry against that same ID. If creation times out
before an ID is returned, the result is marked uncertain and is not blindly
retried. Exactly-once creation cannot be guaranteed across a third-party API
without remote idempotency support. Interrupted generation is shown explicitly;
it is not automatically resumed in this release.

## What is personalized today

Personalized generation and publication require both Spotify and Strava.
If there are no usable Strava heart-rate runs, the planner offers the demo.
The runner's heart-rate history and interval pattern shape the plan. Their liked
and top songs provide taste signals. The pace model estimates where surges and
fades tend to occur; easy mode disables surge bonuses. The ranker uses common
hand-set weights, with tempo, energy, familiarity, and on-repeat bonuses.

Easy mode makes a calmer musical plan, not a validated physiological training
zone. Follow-my-rhythm preserves the habitual curve or interval recipe; explicit
progression enables the existing coach. Requested duration is always user-chosen.

The sequence uses whole songs and greedy selection, so transitions may miss
exact phase boundaries. Too few candidates produces a visible coverage warning
and prevents exporting an incomplete playlist. Tempo distance permits half-time
and double-time matches. Musical energy is a track descriptor, not measured
exertion or a guaranteed effect on the runner.

## The data we can learn from next

Each plan stores policy/schema version, model checksum when used, weights,
candidate attributes, segment context, selected tracks, score components, and
coverage diagnostics. This is a deterministic recommendation snapshot. It is
**not** a playback exposure log, randomized policy, or counterfactual dataset.

Feedback stores two separate 1–5 labels (enjoyment and music fit), completed date,
duration, distance, notes, and an optional explicitly selected Strava activity.
An activity cannot count for two plans. Feedback updates replace the existing
check-in. Demo records are excluded from real-run totals. The home page reports
only check-ins made here, not all Strava mileage.

Before learning weights, define a target and collect enough real evidence.
Run-level ratings cannot simply be copied onto every song as independent labels.
Skips are ambiguous, especially in the separate skip-to-surge DJ. Future playback
logging needs explicit exposure events and distinct skip-intent labels.

## Learning sequence and honest limitations

1. Trace a demo through the modules and inspect a saved plan in a temporary DB.
2. Change one ranking weight in an experiment and compare the cost components.
3. Define reliable labels; distinguish recommendation, exposure, and outcome.
4. Build a chronological evaluation: user-held-out and time-held-out splits answer
   different questions. Existing predictor habit features can include later runs;
   its benchmarks are not proof of prospective personalization performance.
5. Compare a simple learned ranker against the rules using real held-out feedback.
6. Measure uncertainty by runner. Correlated windows are not independent people.
7. Explore sequence-aware selection and then contextual bandits when logged
   exploration and sufficient feedback make that experiment meaningful.

Risk values are min–max normalized within the historical run map; they are
relative scores, not calibrated probabilities. FitRec models describe pace,
not causal effects of songs. Automatic feedback-based retraining, provider
playback tracking, background jobs, horizontal scaling, and randomized user
experiments remain future work. Persisting the observations now makes those
future improvements testable.
