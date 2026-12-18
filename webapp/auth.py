"""Provider OAuth with browser-bound, expiring, single-use state."""
import secrets
import time
from urllib.parse import urlencode

import requests
import spotipy
from flask import Blueprint, abort, current_app, flash, redirect, request, session, url_for

bp = Blueprint('auth', __name__)
PROVIDERS = {
    'spotify': ('https://accounts.spotify.com/authorize', 'https://accounts.spotify.com/api/token',
                'user-library-read user-top-read playlist-modify-private', '/callback'),
    'strava': ('https://www.strava.com/oauth/authorize', 'https://www.strava.com/oauth/token',
               'activity:read_all', '/strava/callback'),
}


class ReconnectRequired(Exception):
    def __init__(self, provider):
        self.provider = provider
        super().__init__(f'Please reconnect {provider.title()} to continue.')


def store():
    return current_app.extensions['store']


def uid():
    value = session.get('uid')
    if not value or not store().user(value):
        value = store().create_user()
        session['uid'] = value
    session.permanent = True
    return value


def credentials(provider):
    return {key: current_app.config.get(f'{provider.upper()}_{key.upper()}')
            for key in ('client_id', 'client_secret')}


def spotify(token):
    # Do not automatically retry non-idempotent playlist creation.
    return spotipy.Spotify(auth=token, requests_timeout=20, retries=0, status_retries=0)


def access_token(provider):
    token = store().token(uid(), provider)
    if not token:
        raise ReconnectRequired(provider)
    if token.get('expires_at', 0) <= time.time() + 90:
        if not token.get('refresh_token'):
            store().disconnect(uid(), provider)
            raise ReconnectRequired(provider)
        response = requests.post(PROVIDERS[provider][1], data={
            **credentials(provider), 'grant_type': 'refresh_token',
            'refresh_token': token['refresh_token']}, timeout=20)
        if response.status_code in (400, 401):
            store().disconnect(uid(), provider)
            raise ReconnectRequired(provider)
        response.raise_for_status()
        fresh = response.json()
        token.update(fresh)
        token['expires_at'] = fresh.get('expires_at', time.time() + fresh.get('expires_in', 3600))
        store().save_token(uid(), provider, token)
    return token['access_token']


@bp.get('/connect/<provider>')
def connect(provider):
    if provider not in PROVIDERS:
        abort(404)
    if provider == 'strava' and not store().user(uid()).get('spotify_id'):
        flash('Connect Spotify first so your runs stay with your account.', 'notice')
        return redirect(url_for('home'))
    creds = credentials(provider)
    if not all(creds.values()):
        flash(f'{provider.title()} is not configured on this installation. You can still try the demo.', 'error')
        return redirect(url_for('home'))
    nonce = secrets.token_urlsafe(32)
    session[f'oauth_{provider}'] = {'state': nonce, 'created': time.time()}
    endpoint, _, scope, callback = PROVIDERS[provider]
    params = {'client_id': creds['client_id'], 'response_type': 'code', 'state': nonce,
              'redirect_uri': current_app.config['PUBLIC_URL'] + callback, 'scope': scope}
    if provider == 'strava':
        params['approval_prompt'] = 'auto'
        if current_app.config['BASE_URL']:
            # Strava returns a raw JSON error before login for an unregistered
            # domain. Check without browser cookies or the user's OAuth state.
            try:
                probe = requests.get(endpoint, params={**params, 'state': 'callback-check'},
                                     allow_redirects=False, timeout=4)
                if probe.status_code == 400 and 'redirect_uri' in probe.text:
                    session.pop('oauth_strava', None)
                    flash('Strava has not approved this site’s callback domain yet. '
                          'You can still plan with Spotify and log runs manually.', 'notice')
                    return redirect(url_for('home'))
            except requests.RequestException:
                pass  # A failed probe should not block the browser's own request.
    return redirect(endpoint + '?' + urlencode(params))


def finish(provider):
    pending = session.pop(f'oauth_{provider}', None)
    received = request.args.get('state', '')
    if (not pending or not received or not secrets.compare_digest(received, pending['state'])
            or not 0 <= time.time() - pending['created'] <= 600):
        abort(400, description='This connection request expired or belongs to another browser. Please connect again.')
    if request.args.get('error') or not request.args.get('code'):
        flash('Connection cancelled. Your existing plans are still here.', 'notice')
        return redirect(url_for('home'))
    response = requests.post(PROVIDERS[provider][1], data={
        **credentials(provider), 'grant_type': 'authorization_code',
        'code': request.args['code'],
        'redirect_uri': current_app.config['PUBLIC_URL'] + PROVIDERS[provider][3]}, timeout=20)
    response.raise_for_status()
    token = response.json()
    token['expires_at'] = token.get('expires_at', time.time() + token.get('expires_in', 3600))
    if provider == 'spotify':
        profile = spotify(token['access_token']).me()
        account = store().spotify_user(profile['id'], profile.get('display_name') or 'Runner')
        session.clear()  # rotate browser identity; no anonymous/provider state crosses accounts
        session['uid'] = account
        session.permanent = True
    else:
        if not store().user(uid()).get('spotify_id'):
            abort(400, description='Connect Spotify before connecting Strava.')
        granted = request.args.get('scope', '').split(',')
        if 'activity:read_all' not in granted:
            flash('Allow access to activity data when connecting Strava, then try again.', 'error')
            return redirect(url_for('home'))
    store().save_token(uid(), provider, token)
    flash(f'{provider.title()} connected.', 'success')
    return redirect(url_for('home'))


@bp.get('/callback')
def spotify_callback():
    return finish('spotify')


@bp.get('/strava/callback')
def strava_callback():
    return finish('strava')
