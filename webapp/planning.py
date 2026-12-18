"""Application use case: history + intentions + candidates -> a saved preview.

No HTTP or database writes here. The decision snapshot can be replayed and
studied independently of Flask. Feedback does not train a ranker yet.
"""
from dataclasses import asdict
import hashlib
import logging
from pathlib import Path

import numpy as np

from cardio_audio import model, music, pool, risk, sequencer, spotify_client, strava
from cardio_audio.runs import synthetic_history

POLICY_VERSION = 'rules-v2'


def build_plan(duration, intent, progression, demo=False, sp=None, strava_token=None):
    warnings = []
    if demo:
        usable = synthetic_history(weeks=8, seed=7)
    else:
        if sp is None or not strava_token:
            raise ValueError('Connect Spotify and Strava to build a personalized plan.')
        runs = strava.fetch_runs(limit=15, access_token=strava_token)
        usable = [r for r in runs if r.source != 'synthetic' and np.isfinite(r.hr).sum() >= 2]
        if not usable:
            raise ValueError('We couldn’t find a recent Strava run with heart-rate data. '
                             'Sync a run with heart rate to Strava and try again, or try the demo.')
        if len(usable) < 6:
            warnings.append('Your profile is still taking shape. More heart-rate runs will help it reflect your habits.')
    profile = model.fit(usable)
    if intent == 'easy':
        # A deliberately calmer plan, not a promise of a physiological zone.
        effort = np.clip(profile.effort_curve * 0.85, 0.25, 0.58)
        cadence = profile.cadence_curve.copy()
    elif progression:
        effort, cadence, _ = model.coach_target(profile, duration_min=duration)
    else:
        # Keep interval structure without adding load or extending duration.
        if profile.intervals and profile.intervals.is_interval_style:
            effort, cadence, _ = model.coach_target(profile, duration_min=duration, push=0.0)
        else:
            effort, cadence = profile.effort_curve.copy(), profile.cadence_curve.copy()
    segments = music.segment_run(effort, cadence, duration)
    if intent == 'easy':
        for i, segment in enumerate(segments):
            segment.label = 'warmup' if i == 0 else ('cooldown' if i == len(segments) - 1 else 'easy')
    risk_used = False
    if not demo:
        try:
            risk_used = risk.annotate_segments(segments, usable, verbose=False)
        except Exception as exc:
            logging.getLogger(__name__).warning('Risk model unavailable (%s)', type(exc).__name__)
            warnings.append('Pace prediction is unavailable; music follows your effort plan.')
    if intent == 'easy':
        for segment in segments:
            segment.surge_risk = 0.0
    if demo:
        tracks = pool.build_demo_pool(n=100)
    else:
        taste = spotify_client.taste_tracks(sp)
        if not taste:
            raise ValueError('No liked or top tracks were available. Like some songs in Spotify, then try again.')
        # Bounded network expansion; the user's own library is the primary pool.
        targets = segments[::max(1, len(segments) // 3)][:3]
        tracks = pool.build_real_pool(taste, targets, verbose=False)
    playlist = sequencer.sequence(segments, tracks)
    if not playlist.placed:
        raise ValueError('No playable tracks with tempo data were found. Try again after adding more liked songs.')
    if len(playlist.placed) > 100:
        raise ValueError('This plan needs too many short tracks. Choose a shorter duration.')
    covered = playlist.duration_s >= duration * 60
    if not covered:
        warnings.append('There are not enough matching songs to cover this run without repeats. Try a shorter duration or add more liked songs.')
    selections = []
    for placed in playlist.placed:
        components = sequencer.cost_components(placed.track, placed.segment)
        components['boundary'] = 0.02 * max(placed.track.duration_s - (placed.segment.end_s - placed.cue_s) - 60, 0)
        selections.append({'track': asdict(placed.track), 'segment': asdict(placed.segment),
                           'cue_s': placed.cue_s, 'cost_components': components,
                           'cost': sum(components.values())})
    model_hash = None
    if risk_used:
        model_hash = hashlib.sha256(Path(risk.MODEL_PATH).read_bytes()).hexdigest()
    return {
        'schema_version': 1, 'policy_version': POLICY_VERSION,
        'duration_min': duration, 'intent': intent, 'progression': progression,
        'history_runs': 0 if demo else len(usable),
        'risk_used': risk_used, 'risk_model_sha256': model_hash,
        'segments': [asdict(s) for s in segments], 'selections': selections,
        'candidates': [asdict(t) for t in tracks],
        'weights': {k: v for k, v in vars(sequencer).items() if k.startswith('W_')},
        'duration_s': playlist.duration_s, 'covered': covered, 'warnings': warnings,
        'familiar_fraction': sum(p.track.familiar for p in playlist.placed) / len(playlist.placed),
        'mean_tempo_distance': float(np.mean([music.tempo_distance(p.track.tempo, p.segment.bpm) for p in playlist.placed])),
        'decision_type': 'recommendation_only',
    }
