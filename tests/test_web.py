from datetime import date
import time
from urllib.parse import parse_qs, urlparse
from unittest.mock import Mock

import pytest
import requests

from conftest import demo_plan, form
from webapp import auth, planning
from webapp.app import create_app


def account(app, client):
    client.get('/')
    store = app.extensions['store']
    uid = store.spotify_user('test-spotify', 'Test Runner')
    store.save_token(uid, 'spotify', {'access_token': 'secret-access', 'refresh_token': 'secret-refresh', 'expires_at': time.time()+3600})
    with client.session_transaction() as session:
        session['uid'] = uid
    return uid


def connected_account(app, client):
    uid = account(app, client)
    app.extensions['store'].save_token(uid, 'strava', {
        'access_token': 'test-activity-token', 'expires_at': time.time() + 3600})
    return uid


def real_plan(app, client, monkeypatch):
    uid = connected_account(app, client)
    payload = planning.build_plan(30, 'easy', False, demo=True)
    payload['history_runs'] = 3
    monkeypatch.setattr(planning, 'build_plan', lambda *args, **kwargs: payload)
    response = client.post('/generate', data=form(client, duration='30', intent='easy', request_key='real-request-key-12345'))
    return uid, response.location


@pytest.mark.parametrize('route', ['/', '/health', '/demo', '/history', '/privacy'])
def test_public_pages(client, route):
    response = client.get(route)
    assert response.status_code == 200
    assert 'no-store' in response.headers['Cache-Control']


def test_full_demo_feedback_and_history(client):
    url = demo_plan(client)
    response = client.get(url)
    assert response.status_code == 200
    assert b'Your soundtrack.' in response.data
    response = client.post(url+'/feedback', data=form(client, completed_on=date.today().isoformat(), duration_min='28', distance_miles='2.5', enjoyment='4', music_fit='5', notes='<script>alert(1)</script>'), follow_redirects=True)
    assert response.status_code == 200
    assert b'Feedback saved' in response.data
    assert b'&lt;script&gt;' in response.data
    assert b'<script>alert(1)</script>' not in response.data
    assert b'2.5 mi' in client.get('/history').data
    assert b'runs logged' not in client.get('/').data


def test_csrf_and_session_isolation(app, client):
    assert client.post('/generate', data={'demo': '1'}).status_code == 400
    url = demo_plan(client)
    other = app.test_client()
    assert other.get(url).status_code == 404
    assert other.post(url+'/publish', data=form(other)).status_code == 404
    assert other.post(url+'/feedback', data=form(other)).status_code == 404


@pytest.mark.parametrize('duration', ['nan', 'inf', '-10', '0', '121', 'bad'])
def test_invalid_duration(client, duration):
    response = client.post('/generate', data=form(client, demo='1', duration=duration, request_key='long-enough-key-123'))
    assert response.status_code == 400


def test_duplicate_generate_does_not_create_another_plan(app, client):
    first = demo_plan(client)
    second = demo_plan(client)
    assert first == second
    with client.session_transaction() as session:
        assert len(app.extensions['store'].history(session['uid'])) == 1


def test_demo_cannot_publish(client):
    url = demo_plan(client)
    assert client.post(url+'/publish', data=form(client)).status_code == 400


def test_preview_never_publishes_and_publish_is_idempotent(app, client, monkeypatch):
    create = Mock(return_value={'id': 'playlist-123'})
    replace = Mock()
    from cardio_audio import spotify_client
    monkeypatch.setattr(spotify_client, 'create_empty_playlist', create)
    monkeypatch.setattr(spotify_client, 'replace_playlist', replace)
    uid, url = real_plan(app, client, monkeypatch)
    create.assert_not_called()
    assert app.extensions['store'].plan(uid, url.rsplit('/', 1)[1])['status'] == 'preview'
    for _ in range(2):
        assert client.post(url+'/publish', data=form(client)).status_code == 302
    create.assert_called_once()
    replace.assert_called_once()
    assert b'Open in Spotify' in client.get(url).data


def test_partial_publication_retries_same_playlist(app, client, monkeypatch):
    from cardio_audio import spotify_client
    uid, url = real_plan(app, client, monkeypatch)
    create = Mock(return_value={'id': 'existing'})
    replace = Mock(side_effect=[requests.Timeout(), None])
    monkeypatch.setattr(spotify_client, 'create_empty_playlist', create)
    monkeypatch.setattr(spotify_client, 'replace_playlist', replace)
    client.post(url+'/publish', data=form(client))
    assert app.extensions['store'].plan(uid, url.rsplit('/',1)[1])['status'] == 'publish_failed'
    client.post(url+'/publish', data=form(client))
    create.assert_called_once()
    assert replace.call_count == 2


def test_uncertain_remote_creation_is_not_repeated(app, client, monkeypatch):
    from cardio_audio import spotify_client
    uid, url = real_plan(app, client, monkeypatch)
    create = Mock(side_effect=requests.Timeout())
    monkeypatch.setattr(spotify_client, 'create_empty_playlist', create)
    client.post(url+'/publish', data=form(client))
    client.post(url+'/publish', data=form(client))
    create.assert_called_once()
    assert app.extensions['store'].plan(uid, url.rsplit('/',1)[1])['status'] == 'publish_uncertain'


@pytest.mark.parametrize('provider,callback', [('spotify', '/callback'), ('strava', '/strava/callback')])
def test_oauth_rejects_wrong_expired_replayed_and_foreign_state(app, client, monkeypatch, provider, callback):
    account(app, client)
    post = Mock()
    monkeypatch.setattr(auth.requests, 'post', post)
    response = client.get('/connect/'+provider)
    state = parse_qs(urlparse(response.location).query)['state'][0]
    assert app.test_client().get(callback+'?code=code&state='+state).status_code == 400
    assert client.get(callback+'?code=code&state=wrong').status_code == 400
    assert client.get(callback+'?code=code&state='+state).status_code == 400
    client.get('/connect/'+provider)
    with client.session_transaction() as session:
        pending = session['oauth_'+provider]
        pending['created'] = time.time()-1000
        session['oauth_'+provider] = pending
        state = pending['state']
    assert client.get(callback+'?code=code&state='+state).status_code == 400
    post.assert_not_called()


def test_spotify_reconnect_recovers_account_after_restart(app, client, monkeypatch):
    uid = account(app, client)
    first = demo_plan(client)
    restarted = create_app(dict(app.config))
    other = restarted.test_client()
    response = other.get('/connect/spotify')
    state = parse_qs(urlparse(response.location).query)['state'][0]
    token_response = Mock()
    token_response.json.return_value = {'access_token': 'new-token', 'refresh_token': 'refresh', 'expires_in': 3600}
    monkeypatch.setattr(auth.requests, 'post', Mock(return_value=token_response))
    sp = Mock()
    sp.me.return_value = {'id': 'test-spotify', 'display_name': 'Runner'}
    monkeypatch.setattr(auth, 'spotify', lambda token: sp)
    assert other.get('/callback?code=code&state='+state).status_code == 302
    assert other.get(first).status_code == 200
    assert other.get('/callback?code=code&state='+state).status_code == 400
    assert restarted.extensions['store'].token(uid, 'spotify')['access_token'] == 'new-token'


def test_tokens_encrypted_and_refresh_is_persisted(app, client, monkeypatch):
    uid = account(app, client)
    store = app.extensions['store']
    store.save_token(uid, 'spotify', {'access_token': 'sensitive-value', 'refresh_token': 'keep-refresh', 'expires_at': 1})
    response = Mock(status_code=200)
    response.json.return_value = {'access_token': 'updated', 'expires_in': 3600}
    monkeypatch.setattr(auth.requests, 'post', Mock(return_value=response))
    with app.test_request_context('/'):
        from flask import session
        session['uid'] = uid
        assert auth.access_token('spotify') == 'updated'
    assert store.token(uid, 'spotify')['refresh_token'] == 'keep-refresh'
    with store.connect() as db:
        encrypted = db.execute('SELECT encrypted FROM tokens').fetchone()[0]
        assert b'updated' not in encrypted and b'keep-refresh' not in encrypted


def test_feedback_updates_and_cannot_link_foreign_activity(app, client, monkeypatch):
    uid, url = real_plan(app, client, monkeypatch)
    values = dict(completed_on=date.today().isoformat(), duration_min='30', distance_miles='3', enjoyment='4', music_fit='4')
    for _ in range(2):
        assert client.post(url+'/feedback', data=form(client, **values)).status_code == 302
    assert b'<strong>1</strong><span>runs logged' in client.get('/').data
    assert client.post(url+'/feedback', data=form(client, **values, activity_id='foreign')).status_code == 400


def test_disconnect_and_delete_cascade(app, client):
    uid = account(app, client)
    url = demo_plan(client)
    client.post('/disconnect/spotify', data=form(client))
    assert app.extensions['store'].token(uid, 'spotify') is None
    assert client.get(url).status_code == 200
    assert client.post('/delete-account', data=form(client, confirm='no')).status_code == 400
    client.post('/delete-account', data=form(client, confirm='DELETE'))
    assert app.extensions['store'].user(uid) is None
    assert client.get(url).status_code == 404


def test_production_requires_persistent_keys(tmp_path):
    with pytest.raises(ValueError, match='require SECRET_KEY'):
        create_app({'DATABASE': str(tmp_path/'production.sqlite3'), 'BASE_URL': 'https://example.com',
                    'SECRET_KEY': None, 'TOKEN_ENCRYPTION_KEY': None})


def test_strava_success_binds_to_current_account(app, client, monkeypatch):
    uid = account(app, client)
    response = client.get('/connect/strava')
    state = parse_qs(urlparse(response.location).query)['state'][0]
    response = Mock()
    response.json.return_value = {'access_token': 'strava-access', 'refresh_token': 'strava-refresh', 'expires_at': time.time()+3600}
    monkeypatch.setattr(auth.requests, 'post', Mock(return_value=response))
    assert client.get('/strava/callback?code=test&state='+state+'&scope=read,activity:read_all').status_code == 302
    assert app.extensions['store'].token(uid, 'strava')['access_token'] == 'strava-access'


def test_invalid_refresh_requires_reconnect_without_stale_token(app, client, monkeypatch):
    uid = account(app, client)
    app.extensions['store'].save_token(uid, 'spotify', {'access_token': 'expired', 'refresh_token': 'invalid', 'expires_at': 1})
    monkeypatch.setattr(auth.requests, 'post', Mock(return_value=Mock(status_code=400)))
    response = client.post('/generate', data=form(client, duration='30', intent='easy', request_key='refresh-fail-key-12345'), follow_redirects=True)
    assert b'Please reconnect Spotify' in response.data
    assert app.extensions['store'].token(uid, 'spotify') is None


def test_strava_activity_link_supplies_trusted_metrics_and_is_unique(app, client, monkeypatch):
    uid, url = real_plan(app, client, monkeypatch)
    store = app.extensions['store']
    store.save_activities(uid, [{'id': 42, 'start_date': date.today().isoformat()+'T10:00:00Z',
                                'name': 'Morning run', 'distance': 3218.688, 'moving_time': 1500}])
    response = client.post(url+'/feedback', data=form(client, activity_id='42', enjoyment='5', music_fit='4', duration_min='999', distance_miles='999'))
    assert response.status_code == 302
    feedback = store.feedback(uid, url.rsplit('/',1)[1])
    assert feedback['distance_miles'] == pytest.approx(2)
    assert feedback['duration_min'] == 25
    duplicate = client.post('/generate', data=form(client, duration='30', intent='easy', request_key='second-real-key-12345'))
    assert client.post(duplicate.location+'/feedback', data=form(client, activity_id='42', enjoyment='4', music_fit='4')).status_code == 400


def test_incomplete_playlist_cannot_publish(app, client, monkeypatch):
    uid, url = real_plan(app, client, monkeypatch)
    store = app.extensions['store']
    pid = url.rsplit('/',1)[1]
    payload = store.plan(uid, pid)['payload']
    payload['covered'] = False
    store.update_plan(uid, pid, payload=payload)
    assert client.post(url+'/publish', data=form(client)).status_code == 400


def test_production_cookie_security(tmp_path):
    from cryptography.fernet import Fernet
    app = create_app({'TESTING': True, 'DATABASE': str(tmp_path/'secure.sqlite3'),
                      'BASE_URL': 'https://example.com', 'SECRET_KEY': 'test-key',
                      'TOKEN_ENCRYPTION_KEY': Fernet.generate_key()})
    response = app.test_client().get('/', base_url='https://example.com')
    cookie = response.headers['Set-Cookie']
    assert 'Secure' in cookie and 'HttpOnly' in cookie and 'SameSite=Lax' in cookie


@pytest.fixture
def render_app(tmp_path, monkeypatch):
    monkeypatch.setenv('RENDER', 'true')
    monkeypatch.setenv('RENDER_EXTERNAL_URL', 'https://cardio-audio.onrender.com/')
    monkeypatch.setenv('BASE_URL', '')
    monkeypatch.delenv('DATABASE_PATH', raising=False)
    return create_app({'TESTING': True, 'DATABASE': str(tmp_path/'free.sqlite3'),
                       'SECRET_KEY': None, 'TOKEN_ENCRYPTION_KEY': None,
                       'SPOTIFY_CLIENT_ID': 'example-id', 'SPOTIFY_CLIENT_SECRET': 'example-secret',
                       'STRAVA_CLIENT_ID': 'example-id', 'STRAVA_CLIENT_SECRET': 'example-secret'})


def test_free_render_callbacks_and_encryption(render_app, monkeypatch):
    client = render_app.test_client()
    uid = account(render_app, client)
    assert b'clears connections' in client.get('/').data
    assert 'Secure' in client.get('/connect/spotify').headers['Set-Cookie']
    probe = Mock(return_value=Mock(status_code=302))
    monkeypatch.setattr(auth.requests, 'get', probe)
    for provider, callback in [('spotify', '/callback'), ('strava', '/strava/callback')]:
        response = client.get('/connect/'+provider, headers={'X-Forwarded-Host': 'example.invalid'})
        params = parse_qs(urlparse(response.location).query)
        assert params['redirect_uri'] == ['https://cardio-audio.onrender.com'+callback]
    assert probe.call_args.kwargs['params']['state'] != params['state'][0]
    assert not probe.call_args.kwargs['allow_redirects']
    restarted = create_app({'DATABASE': render_app.config['DATABASE'],
                            'SECRET_KEY': None, 'TOKEN_ENCRYPTION_KEY': None})
    assert restarted.extensions['store'].token(uid, 'spotify')['access_token'] == 'secret-access'


def test_strava_domain_error_keeps_demo_available(render_app, monkeypatch):
    client = render_app.test_client()
    account(render_app, client)
    monkeypatch.setattr(auth.requests, 'get', Mock(return_value=Mock(status_code=400, text='redirect_uri')))
    response = client.get('/connect/strava', follow_redirects=True)
    assert b'callback domain' in response.data and b'Try the demo' in response.data
    assert b'class="form-body" disabled' in response.data
    with client.session_transaction() as browser:
        assert 'oauth_strava' not in browser


def test_render_never_falls_back_to_localhost(monkeypatch):
    monkeypatch.setenv('RENDER', 'true')
    monkeypatch.setenv('RENDER_EXTERNAL_URL', '')
    with pytest.raises(ValueError, match='RENDER_EXTERNAL_URL'):
        create_app({'BASE_URL': ''})


def test_strava_and_spotify_from_library_to_private_playlist(app, client, monkeypatch):
    connected_account(app, client)
    from cardio_audio.runs import synthetic_history
    runs = synthetic_history(weeks=1)
    for i, run in enumerate(runs):
        run.source = f'strava:{i}'
    fetch = Mock(return_value=runs)
    monkeypatch.setattr(planning.strava, 'fetch_runs', fetch)
    sp = Mock()
    songs = [{'track': {'id': str(i), 'name': f'Track {i}', 'artists': [{'name': f'Artist {i}'}],
                        'duration_ms': 210000}} for i in range(12)]
    sp.current_user_saved_tracks.side_effect = [{'items': songs}, {'items': []}]
    sp.current_user_top_tracks.return_value = {'items': []}
    sp._post.return_value = {'id': 'test-playlist'}
    monkeypatch.setattr(auth, 'spotify', lambda token: sp)
    monkeypatch.setattr(planning.pool.recco, 'audio_features',
                        lambda ids: {i: {'tempo': 160, 'energy': .55} for i in ids})
    monkeypatch.setattr(planning.pool.recco, 'recommend', lambda *args, **kwargs: [])
    result = client.post('/generate', data=form(client, duration='30', intent='easy',
                                                request_key='personalized-request-123'))
    page = client.get(result.location)
    fetch.assert_called_once_with(limit=15, access_token='test-activity-token')
    assert b'Save to Spotify' in page.data and b'From your library' in page.data
    assert f'Based on {len(runs)} Strava run'.encode() in page.data
    sp._post.assert_not_called()
    client.post(result.location+'/publish', data=form(client))
    assert sp._post.call_args.kwargs['payload']['public'] is False
    assert len(sp._put.call_args.kwargs['payload']['uris']) >= 9


@pytest.mark.parametrize('missing', ['spotify', 'strava'])
def test_disconnect_blocks_generation_and_publishing(app, client, monkeypatch, missing):
    uid, url = real_plan(app, client, monkeypatch)
    assert b'class="form-body" disabled' not in client.get('/').data
    client.post('/disconnect/' + missing, data=form(client))
    assert b'class="form-body" disabled' in client.get('/').data
    assert b'Save to Spotify' not in client.get(url).data
    response = client.post('/generate', data=form(client, request_key='requires-both-accounts'))
    assert response.location == '/'
    assert len(app.extensions['store'].history(uid)) == 1
    assert client.post(url+'/publish', data=form(client)).location == '/'
    assert app.extensions['store'].plan(uid, url.split('/')[-1])['status'] == 'preview'
    assert client.get(demo_plan(client)).status_code == 200


def test_missing_strava_history_offers_demo_instead_of_fake_plan(app, client, monkeypatch):
    connected_account(app, client)
    monkeypatch.setattr(planning.strava, 'fetch_runs', lambda **kwargs: [])
    response = client.post('/generate', data=form(client, request_key='empty-strava-history'),
                           follow_redirects=True)
    assert b'Strava run with heart-rate data' in response.data
    assert b'href="/demo"' in response.data
    assert b'Save to Spotify' not in response.data


def test_previous_starter_playlist_cannot_publish(app, client, monkeypatch):
    uid, url = real_plan(app, client, monkeypatch)
    store = app.extensions['store']
    pid = url.split('/')[-1]
    payload = store.plan(uid, pid)['payload']
    payload['history_runs'] = 0
    store.update_plan(uid, pid, payload=payload)
    assert b'Rebuild with Strava' in client.get(url).data
    assert client.post(url+'/publish', data=form(client)).status_code == 400
