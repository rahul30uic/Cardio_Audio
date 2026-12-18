"""Cardio Audio web application. Run: python -m webapp.app"""
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import time
from urllib.parse import urlsplit

import requests
import spotipy
from cryptography.fernet import Fernet
from dotenv import load_dotenv
from flask import Flask, abort, flash, redirect, render_template, request, session, url_for
from werkzeug.exceptions import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cardio_audio import spotify_client, strava
from webapp import auth, planning
from webapp.storage import Store


def create_app(config=None):
    load_dotenv(ROOT / '.env')
    app = Flask(__name__)
    app.config.from_mapping(
        DATABASE=os.environ.get('DATABASE_PATH') or str(ROOT / 'instance' / 'cardio.sqlite3'),
        BASE_URL=os.environ.get('BASE_URL', '').strip() or os.environ.get('RENDER_EXTERNAL_URL', ''),
        TEMPORARY_STORAGE=os.environ.get('RENDER') == 'true' and not os.environ.get('DATABASE_PATH'),
        SECRET_KEY=os.environ.get('SECRET_KEY'),
        TOKEN_ENCRYPTION_KEY=os.environ.get('TOKEN_ENCRYPTION_KEY'),
        CONTACT_EMAIL=os.environ.get('CONTACT_EMAIL', ''),
        PERMANENT_SESSION_LIFETIME=timedelta(days=30),
        SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax',
        MAX_CONTENT_LENGTH=32_768,
    )
    for provider in auth.PROVIDERS:
        for key in ('CLIENT_ID', 'CLIENT_SECRET'):
            name = f'{provider.upper()}_{key}'
            app.config[name] = os.environ.get(name)
    if config:
        app.config.update(config)
    # Never derive OAuth destinations from a request's Host or proxy headers.
    public = app.config['BASE_URL'].strip().rstrip('/')
    if os.environ.get('RENDER') == 'true' and not public:
        raise ValueError('Render requires RENDER_EXTERNAL_URL or BASE_URL')
    if public:
        origin = urlsplit(public)
        if (origin.scheme != 'https' or not origin.hostname or origin.username is not None
                or origin.path or origin.query or origin.fragment):
            raise ValueError('BASE_URL must be an HTTPS origin without a path')
    if not app.config['SECRET_KEY'] or not app.config['TOKEN_ENCRYPTION_KEY']:
        if public and not app.config['TEMPORARY_STORAGE']:
            raise ValueError('Hosted installations require SECRET_KEY and TOKEN_ENCRYPTION_KEY')
        # On Render Free, generated keys last only as long as the temporary DB.
        # Never commit or print them. Persistent hosts supply keys separately.
        keyfile = Path(app.config['DATABASE']).parent / 'local-keys.json'
        keyfile.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, 'w') as out:
                json.dump({'SECRET_KEY': secrets.token_hex(32),
                           'TOKEN_ENCRYPTION_KEY': Fernet.generate_key().decode()}, out)
        keys = json.loads(keyfile.read_text())
        for name, value in keys.items():
            if not app.config[name]:
                app.config[name] = value
    app.config['BASE_URL'] = public
    app.config['PUBLIC_URL'] = public or f"http://127.0.0.1:{os.environ.get('PORT', '8080')}"
    app.config['SESSION_COOKIE_SECURE'] = bool(public)
    app.extensions['store'] = Store(app.config['DATABASE'], app.config['TOKEN_ENCRYPTION_KEY'])
    app.register_blueprint(auth.bp)

    def csrf_token():
        if 'csrf' not in session:
            session['csrf'] = secrets.token_urlsafe(32)
        return session['csrf']

    @app.before_request
    def protect_forms():
        if request.method == 'POST':
            submitted = request.form.get('csrf_token', '')
            if not submitted or not secrets.compare_digest(submitted, session.get('csrf', '')):
                abort(400, description='This form expired. Reload the page and try again.')

    @app.after_request
    def response_headers(response):
        if request.endpoint != 'static':
            response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        response.headers['Content-Security-Policy'] = "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; frame-ancestors 'none'; form-action 'self'; base-uri 'self'"
        return response

    @app.context_processor
    def context():
        return {'csrf_token': csrf_token, 'today': date.today().isoformat(),
                'contact': app.config['CONTACT_EMAIL']}

    @app.template_filter('clock')
    def clock(value):
        minutes, seconds = divmod(int(value), 60)
        return f'{minutes}:{seconds:02d}'

    @app.template_filter('day')
    def day(value):
        return datetime.fromtimestamp(value, timezone.utc).strftime('%b %d, %Y')

    def get_plan(pid):
        record = auth.store().plan(auth.uid(), pid)
        if not record:
            abort(404)
        return record

    @app.get('/health')
    def health():
        with auth.store().connect() as db:
            db.execute('SELECT 1')
        return {'ok': True, 'revision': os.environ.get('RENDER_GIT_COMMIT', '')[:12]}

    @app.get('/')
    def home():
        uid = auth.uid()
        connections = {p: bool(auth.store().token(uid, p)) for p in auth.PROVIDERS}
        history = auth.store().history(uid)
        cutoff = (date.today() - timedelta(days=27)).isoformat()
        completed = [p for p in history if not p['demo'] and p['completed_on'] and p['completed_on'] >= cutoff]
        stats = {'runs': len(completed), 'miles': sum(p['distance_miles'] for p in completed),
                 'enjoyment': sum(p['enjoyment'] for p in completed) / len(completed) if completed else None}
        return render_template('home.html', connections=connections, user=auth.store().user(uid),
                               history=history[:5], stats=stats, request_key=secrets.token_urlsafe(24))

    @app.get('/demo')
    def demo():
        return render_template('demo.html', request_key=secrets.token_urlsafe(24))

    @app.post('/generate')
    def generate():
        try:
            duration = float(request.form.get('duration', '30'))
        except ValueError:
            abort(400, description='Choose a run length between 15 and 120 minutes.')
        intent = request.form.get('intent', 'easy')
        if not math.isfinite(duration) or not 15 <= duration <= 120 or intent not in ('easy', 'rhythm'):
            abort(400, description='Choose a valid run length and running style.')
        demo = request.form.get('demo') == '1'
        progression = intent == 'rhythm' and request.form.get('progression') == '1'
        key = request.form.get('request_key', '')
        if not 16 <= len(key) <= 100:
            abort(400, description='Reload the form and try again.')
        sp, st_token = None, None
        if not demo:
            sp = auth.spotify(auth.access_token('spotify'))
            st_token = auth.access_token('strava')
        pid, created = auth.store().new_plan(auth.uid(), key, demo)
        if not created:
            return redirect(url_for('plan', pid=pid))
        try:
            payload = planning.build_plan(duration, intent, progression, demo, sp, st_token)
            auth.store().update_plan(auth.uid(), pid, payload=payload, status='preview')
        except ValueError as exc:
            auth.store().update_plan(auth.uid(), pid, status='failed', error=str(exc))
        except (requests.RequestException, spotipy.SpotifyException):
            auth.store().update_plan(auth.uid(), pid, status='failed',
                                     error='A music or running service could not be reached. Check your connections and try a new plan.')
        except Exception as exc:
            app.logger.error('Plan generation failed (%s)', type(exc).__name__)
            auth.store().update_plan(auth.uid(), pid, status='failed', error='We could not finish this plan. Please try a new plan.')
        return redirect(url_for('plan', pid=pid))

    @app.get('/plans/<pid>')
    def plan(pid):
        record = get_plan(pid)
        return render_template('plan.html', plan=record, p=record['payload'],
                               feedback=auth.store().feedback(auth.uid(), pid),
                               activities=auth.store().activities(auth.uid()),
                               strava_connected=bool(auth.store().token(auth.uid(), 'strava')),
                               spotify_connected=bool(auth.store().token(auth.uid(), 'spotify')))

    @app.post('/plans/<pid>/publish')
    def publish(pid):
        record = get_plan(pid)
        if record['demo'] or not record['payload'].get('covered') or not record['payload'].get('history_runs'):
            abort(400, description='Build a complete playlist using your Strava runs before saving to Spotify.')
        sp = auth.spotify(auth.access_token('spotify'))
        auth.access_token('strava')
        if not auth.store().claim_publish(auth.uid(), pid):
            return redirect(url_for('plan', pid=pid))
        playlist_id = record['playlist_id']
        try:
            if not playlist_id:
                result = spotify_client.create_empty_playlist(
                    sp, f"Cardio Audio · {date.today():%b %d} · {record['payload']['duration_min']:g} min",
                    'Music for your run. Play in order with shuffle off. Made with Cardio Audio.')
                playlist_id = result['id']
                auth.store().update_plan(auth.uid(), pid, playlist_id=playlist_id)
            uris = ['spotify:track:' + selection['track']['id'] for selection in record['payload']['selections']]
            spotify_client.replace_playlist(sp, playlist_id, uris)
            auth.store().update_plan(auth.uid(), pid, status='published', error=None)
            flash('Your playlist is ready. Open Spotify and turn shuffle off.', 'success')
        except Exception as exc:
            # A timeout after POST can mean the remote creation succeeded. Never
            # blindly repeat it. Once the ID is known, replacing items is safe.
            status = 'publish_failed' if playlist_id else 'publish_uncertain'
            message = ('The playlist exists, but saving its songs failed. You can retry safely.' if playlist_id else
                       'Spotify did not confirm playlist creation. Check your Spotify library before creating a new plan; this request will not be repeated automatically.')
            auth.store().update_plan(auth.uid(), pid, status=status, error=message)
            app.logger.warning('Playlist publish failed (%s)', type(exc).__name__)
        return redirect(url_for('plan', pid=pid))

    @app.post('/plans/<pid>/feedback')
    def feedback(pid):
        record = get_plan(pid)
        if record['status'] not in ('preview', 'published', 'publish_failed', 'publish_uncertain'):
            abort(400, description='Finish building a plan before recording a run.')
        try:
            enjoyment = int(request.form.get('enjoyment', ''))
            fit = int(request.form.get('music_fit', ''))
            notes = request.form.get('notes', '').strip()
            activity_id = request.form.get('activity_id') or None
            if activity_id:
                if record['demo']:
                    raise ValueError()
                activity = next(a for a in auth.store().activities(auth.uid()) if str(a['id']) == activity_id)
                completed_on = activity['start_date'][:10]
                duration = activity['moving_time'] / 60
                miles = activity['distance'] / 1609.344
            else:
                completed_on = request.form.get('completed_on', '')
                duration = float(request.form.get('duration_min', ''))
                miles = float(request.form.get('distance_miles', ''))
            completed = date.fromisoformat(completed_on)
            if (not 1 <= enjoyment <= 5 or not 1 <= fit <= 5 or len(notes) > 1000
                    or not math.isfinite(duration) or not math.isfinite(miles)
                    or not 0 < duration <= 1440 or not 0 <= miles <= 200
                    or completed > date.today() or completed < date(2000, 1, 1)):
                raise ValueError()
        except (ValueError, StopIteration, KeyError, TypeError):
            abort(400, description='Enter valid run details and both ratings. A linked activity must belong to your account.')
        try:
            auth.store().save_feedback(auth.uid(), pid, {
                'completed_on': completed_on, 'duration_min': duration, 'distance_miles': miles,
                'enjoyment': enjoyment, 'music_fit': fit, 'notes': notes, 'activity_id': activity_id})
        except sqlite3.IntegrityError:
            abort(400, description='That Strava activity is already linked to another plan.')
        flash('Feedback saved. Thanks for helping make your next run better.', 'success')
        return redirect(url_for('plan', pid=pid) + '#feedback')

    @app.post('/plans/<pid>/sync')
    def sync(pid):
        record = get_plan(pid)
        if record['demo']:
            abort(400)
        activities = strava.fetch_activities(auth.access_token('strava'))
        # Store only the fields used in the UI, not routes or full provider payloads.
        keys = ('id', 'name', 'start_date', 'moving_time', 'distance')
        auth.store().save_activities(auth.uid(), [{k: a[k] for k in keys} for a in activities])
        flash('Recent Strava runs loaded. Choose the run that used this playlist.', 'success')
        return redirect(url_for('plan', pid=pid) + '#feedback')

    @app.get('/history')
    def history():
        return render_template('history.html', history=auth.store().history(auth.uid()))

    @app.post('/disconnect/<provider>')
    def disconnect(provider):
        if provider not in auth.PROVIDERS:
            abort(404)
        auth.store().disconnect(auth.uid(), provider)
        flash(f'{provider.title()} disconnected from Cardio Audio.', 'success')
        return redirect(url_for('home'))

    @app.post('/logout')
    def logout():
        session.clear()
        return redirect(url_for('home'))

    @app.post('/delete-account')
    def delete_account():
        if request.form.get('confirm') != 'DELETE':
            abort(400, description='Type DELETE to remove your account data.')
        auth.store().delete_user(auth.uid())
        session.clear()
        flash('Your Cardio Audio data was deleted. Playlists already saved in Spotify remain there.', 'success')
        return redirect(url_for('home'))

    @app.get('/privacy')
    def privacy():
        return render_template('privacy.html')

    @app.errorhandler(auth.ReconnectRequired)
    def reconnect(exc):
        flash(str(exc), 'error')
        return redirect(url_for('home'))

    @app.errorhandler(requests.RequestException)
    @app.errorhandler(spotipy.SpotifyException)
    def service_error(exc):
        app.logger.warning('Provider request failed (%s)', type(exc).__name__)
        return render_template('error.html', message='A connected service is unavailable or access was denied. Try again, or reconnect your account from the home page.'), 502

    @app.errorhandler(HTTPException)
    def http_error(exc):
        return render_template('error.html', message=exc.description), exc.code

    @app.errorhandler(Exception)
    def unexpected(exc):
        app.logger.error('Unhandled request error (%s)', type(exc).__name__)
        return render_template('error.html', message='Something went wrong. Your saved plans are still available from your history.'), 500

    return app


if __name__ == '__main__':
    create_app().run(host='127.0.0.1', port=int(os.environ.get('PORT', 8080)), debug=False)
