from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest

from cardio_audio import model, music, sequencer, spotify_client
from cardio_audio.pool import build_demo_pool
from cardio_audio.runs import synthetic_history
from webapp import planning


def test_missing_hr_has_clear_error_and_partial_hr_is_interpolated():
    run = synthetic_history(weeks=1)[0]
    with pytest.raises(ValueError, match='heart-rate'):
        model.fit([replace(run, hr=np.full_like(run.hr, np.nan))])
    run.hr[::3] = np.nan
    run.hr[4] = np.inf
    run.cadence[:] = np.nan
    profile = model.fit([run])
    assert np.isfinite(profile.effort_curve).all()
    assert np.isfinite(profile.cadence_curve).all()


def test_old_history_does_not_underflow():
    run = synthetic_history(weeks=1)[0]
    run.start = datetime(1900, 1, 1, tzinfo=timezone.utc)
    assert np.isfinite(model.fit([run]).effort_curve).all()


@pytest.mark.parametrize('duration', [15, 30, 75, 120])
def test_interval_plan_respects_duration_and_bounds(duration):
    profile = model.fit(synthetic_history())
    profile.intervals = model.IntervalRecipe(4, 4, 4, 4, 3, .7, .4)
    effort, cadence, actual = model.coach_target(profile, duration_min=duration)
    assert actual == duration
    assert np.isfinite(cadence).all()
    assert effort.min() >= .2 and effort.max() <= .95
    segments = music.segment_run(effort, cadence, actual)
    assert segments[0].start_s == 0
    assert segments[-1].end_s == pytest.approx(duration * 60)


def test_sequence_coverage_uniqueness_empty_and_invalid_pool():
    segments = [music.Segment(0, 1800, .5, 165, .6, 'steady')]
    tracks = build_demo_pool()
    playlist = sequencer.sequence(segments, tracks)
    assert playlist.duration_s >= 1800
    assert len(playlist.uris) == len(set(playlist.uris))
    assert not sequencer.sequence([], tracks).placed
    assert not sequencer.sequence(segments, []).placed
    broken = replace(tracks[0], duration_ms=0)
    assert not sequencer.sequence(segments, [broken]).placed
    assert sequencer.sequence(segments, tracks[:1]).duration_s < 1800


def test_half_time_and_cost_evidence():
    assert music.tempo_distance(82.5, 165) == 3
    track = build_demo_pool()[0]
    segment = music.Segment(0, 200, .5, 165, .6, 'push', .8, .2)
    assert sum(sequencer.cost_components(track, segment).values()) == sequencer._cost(track, segment)


def test_easy_plan_has_no_surges_or_progression_and_snapshot_is_finite():
    import json
    plan = planning.build_plan(30, 'easy', False, demo=True)
    assert plan['covered']
    assert all(s['surge_risk'] == 0 for s in plan['segments'])
    assert max(s['effort'] for s in plan['segments']) <= .58
    assert plan['decision_type'] == 'recommendation_only'
    json.dumps(plan, allow_nan=False)


@pytest.mark.parametrize('source', ['empty', 'no_hr', 'synthetic'])
def test_personalized_plan_requires_real_hr_history(monkeypatch, source):
    runs = synthetic_history(weeks=1)
    if source == 'empty':
        runs = []
    elif source == 'no_hr':
        runs = [replace(r, source='strava:1', hr=np.full_like(r.hr, np.nan)) for r in runs]
    monkeypatch.setattr(planning.strava, 'fetch_runs', lambda **kw: runs)
    with pytest.raises(ValueError, match='Strava run with heart-rate data'):
        planning.build_plan(30, 'easy', False, strava_token='token', sp=object())


@pytest.mark.parametrize('sp,token', [(None, 'token'), (object(), None), (None, None)])
def test_both_accounts_required_for_personalized_planning(sp, token):
    with pytest.raises(ValueError, match='Spotify and Strava'):
        planning.build_plan(30, 'easy', False, sp=sp, strava_token=token)


def test_spotify_uses_current_playlist_routes():
    from unittest.mock import Mock
    sp = Mock()
    sp._post.return_value = {'id': 'abc', 'external_urls': {'spotify': 'https://open.spotify.com/playlist/abc'}}
    spotify_client.create_playlist(sp, 'A run', ['spotify:track:x'])
    assert sp._post.call_args_list[0].args == ('me/playlists',)
    assert sp._post.call_args_list[1].args == ('playlists/abc/items',)
    spotify_client.replace_playlist(sp, 'abc', ['spotify:track:x'])
    sp._put.assert_called_once_with('playlists/abc/items', payload={'uris': ['spotify:track:x']})


def test_bundled_risk_model_loads_and_returns_finite_scores():
    from cardio_audio import risk
    runs = synthetic_history(weeks=1)
    for run in runs:
        run.source = 'test-recorded'
    result = risk.risk_curves(runs)
    assert result is not None
    centers, fade, surge = result
    assert len(centers) == len(fade) == len(surge)
    assert np.isfinite(fade).all() and np.isfinite(surge).all()
    assert min(fade) >= 0 and max(fade) <= 1
