# Run Cardio Audio

Python 3.13 is the tested runtime. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m webapp.app
```

Visit **http://127.0.0.1:8080**. The demo works without credentials. Use the same
hostname throughout; do not switch to `localhost` during authentication.

## Use your own music

If `.env` already exists, keep it and add any missing settings from `.env.example`.
On a fresh checkout, copy `.env.example` to `.env` and fill in the provider keys.
Never commit `.env`, tokens, the database, or `instance/`.

1. In the Spotify developer dashboard, register
   `http://127.0.0.1:8080/callback` as a redirect URI.
2. Connect Spotify in the app. Existing CLI token caches are deliberately not
   imported into web visitors' accounts. Your Spotify identity recovers your
   saved plans when you connect again in another browser.
3. Configure Strava with callback domain `127.0.0.1`. The web
   callback is `http://127.0.0.1:8080/strava/callback`.
4. Choose 15–120 minutes and an easy run or your usual rhythm. Added progression
   is off by default. Personalization requires both connections and at least
   one recent Strava run with usable heart-rate data. Only the public demo
   uses simulated runs and sample songs.
5. Preview the songs, then press **Save to Spotify**. Start the first song with
   your run, turn shuffle off, and disable crossfade if you want cue times to
   align as closely as possible. Whole songs can cross phase boundaries.
6. Afterward, open the plan from your journal, optionally load and select your
   Strava activity, and record enjoyment and music fit. Manual entry also works.

The app does not control playback or automatically detect completion. Ratings
are stored but do not yet train a ranking model. Live DJ remains a separate CLI.

## Provider access

Spotify's February 2026 migration changed playlist creation to `POST
/me/playlists` and track writes to `/playlists/{id}/items`; the client now uses
these paths. New development apps are limited to **5 users**, and the app owner
needs Premium. Some existing apps retain higher grandfathered allowances.
Check your dashboard before inviting people. Strava also has an app-specific
athlete limit. A public website does not remove these provider restrictions.

Sources: [Spotify migration guide](https://developer.spotify.com/documentation/web-api/tutorials/february-2026-migration-guide),
[Strava authentication](https://developers.strava.com/docs/authentication/).

## Storage and hosting

Local keys are generated once in `instance/local-keys.json` with restrictive
file permissions. SQLite lives in `instance/cardio.sqlite3`. Restarting the
app preserves accounts, connections, plans, and feedback. OAuth tokens use
Fernet authenticated encryption. Keep the encryption key with your backup
process, separate from database backups; losing it requires reconnecting accounts.

### Free Render pilot

The blueprint uses a single free web service, without a purchased disk or database.
Use the existing service and deploy from `main`. Leave `DATABASE_PATH` unset.
The app uses [Render's HTTPS origin](https://render.com/docs/environment-variables)
when `BASE_URL` is empty. Supply the Spotify and Strava client IDs and secrets
as environment variables. A custom domain requires an explicit HTTPS `BASE_URL`.

- In [Spotify](https://developer.spotify.com/dashboard), add the exact redirect
  URI `https://cardio-audio.onrender.com/callback`. Keep any local redirect you use.
- In [Strava](https://www.strava.com/settings/api), set Authorization Callback
  Domain to `cardio-audio.onrender.com` without the scheme or path.
- Open the app on the registered domain. Connect Spotify first, then Strava.

Missing keys are generated with the temporary SQLite file. [Render Free](https://render.com/docs/free)
clears both on sleep, restart or redeploy. Users must reconnect and cannot recover
old journals after a reset. Playlists already published to Spotify remain there.
Check Render's included usage limits before deploying and avoid paid upgrades.

### Persistent installation

For a host with persistent storage, set:

- `BASE_URL`: the public HTTPS origin.
- `SECRET_KEY`: a stable random secret for signed browser sessions.
- `TOKEN_ENCRYPTION_KEY`: a stable Fernet key for stored OAuth tokens.
- `DATABASE_PATH`: a path on a persistent volume.
- Provider credentials and optionally `CONTACT_EMAIL`.

Generate deployment keys yourself and store them in the host's secret manager:

```sh
.venv/bin/python -c 'import secrets; print(secrets.token_hex(32))'
.venv/bin/python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'
```

Register `{BASE_URL}/callback` in Spotify and the public hostname in Strava.
Run with:

```sh
.venv/bin/gunicorn --workers 1 --threads 4 --timeout 300 'webapp.app:create_app()'
```

Keep this SQLite deployment on one host. Multiple hosts need a shared database
and a coordinated job queue. Plan generation is synchronous in this pilot;
provider outages and rate limits can delay it. Browser forms show a waiting
state, and other visitors can continue using the threaded server.

Back up a live database using SQLite's backup API rather than copying only the
main file while WAL writes are active. Account deletion removes active records;
operators must also set and disclose a retention policy for their own backups.

## Checks

```sh
.venv/bin/python -m pytest
.venv/bin/python -m playwright install chromium
.venv/bin/python scripts/browser_smoke.py
```

The browser check creates a temporary database, exercises desktop and mobile
demo flows, and saves screenshots under ignored `artifacts/`. Automated tests
mock provider responses and never create real Spotify playlists. Real consent,
provider quota eligibility, and live playlist writes need an account-holder
smoke test after dashboard redirects are configured.
