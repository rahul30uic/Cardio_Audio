"""Cardio Audio web app — a running coach that speaks in music.

Anyone can try the DEMO (synthetic runner, no sign-in). Real playlist
generation needs the visitor's Spotify + Strava consent — and, in Spotify
dev mode, their email allowlisted in the developer dashboard (25-user cap).

Local dev:
    .venv/bin/python webapp/app.py           # http://127.0.0.1:8080

Production (Docker/gunicorn, single worker — tokens are in-memory):
    BASE_URL=https://your.app SECRET_KEY=... gunicorn -w 1 webapp.app:app
    Register {BASE_URL}/callback (Spotify) and {BASE_URL}/strava/callback
    (Strava) in the respective developer dashboards.
"""

from __future__ import annotations

import os
import secrets
import sys
import time
import urllib.parse

import requests
import spotipy
from dotenv import load_dotenv
from flask import Flask, redirect, render_template_string, request, session

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cardio_audio import model, pool, spotify_client, strava
from cardio_audio.music import segment_run
from cardio_audio.runs import synthetic_history
from cardio_audio.sequencer import describe, sequence

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(HERE, ".env"))

PORT = int(os.environ.get("PORT", 8080))
BASE_URL = os.environ.get("BASE_URL", "").rstrip("/")  # empty = local dev
SPOTIFY_REDIRECT = (f"{BASE_URL}/callback" if BASE_URL
                    else os.environ.get("SPOTIFY_REDIRECT_URI",
                                        f"http://127.0.0.1:{PORT}/callback"))
STRAVA_REDIRECT = (f"{BASE_URL}/strava/callback" if BASE_URL
                   else f"http://localhost:{PORT}/strava/callback")
CONTACT = os.environ.get("CONTACT_EMAIL", "")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(16)

# Per-visitor server-side token store (single process, in-memory: fine at
# demo scale, resets on restart). Locally the Spotify and Strava callbacks
# land on different hostnames (127.0.0.1 vs localhost) so cookies can't
# span them — a shared "local" id preserves the single-user dev flow.
TOKENS: dict[str, dict] = {}


def uid() -> str:
    if not BASE_URL:
        return "local"
    if "uid" not in session:
        session["uid"] = secrets.token_urlsafe(16)
    return session["uid"]


def store() -> dict:
    return TOKENS.setdefault(uid(), {})


# ---------------------------------------------------------------- OAuth: Spotify

@app.route("/connect/spotify")
def connect_spotify():
    q = urllib.parse.urlencode({
        "client_id": os.environ["SPOTIFY_CLIENT_ID"],
        "response_type": "code",
        "redirect_uri": SPOTIFY_REDIRECT,
        "scope": spotify_client.SCOPE,
        "state": uid(),
    })
    return redirect("https://accounts.spotify.com/authorize?" + q)


@app.route("/callback")
def spotify_callback():
    code = request.args.get("code")
    if not code or request.args.get("state") != uid():
        return redirect("/")
    r = requests.post("https://accounts.spotify.com/api/token", data={
        "grant_type": "authorization_code", "code": code,
        "redirect_uri": SPOTIFY_REDIRECT,
        "client_id": os.environ["SPOTIFY_CLIENT_ID"],
        "client_secret": os.environ["SPOTIFY_CLIENT_SECRET"],
    }, timeout=20)
    r.raise_for_status()
    tok = r.json()
    tok["expires_at"] = time.time() + tok.get("expires_in", 3600)
    store()["spotify"] = tok
    return redirect("/")


def spotify_token() -> str | None:
    tok = store().get("spotify")
    if not tok:
        return None
    if tok["expires_at"] < time.time() + 60 and tok.get("refresh_token"):
        r = requests.post("https://accounts.spotify.com/api/token", data={
            "grant_type": "refresh_token",
            "refresh_token": tok["refresh_token"],
            "client_id": os.environ["SPOTIFY_CLIENT_ID"],
            "client_secret": os.environ["SPOTIFY_CLIENT_SECRET"],
        }, timeout=20)
        if r.ok:
            fresh = r.json()
            tok.update(fresh)
            tok["expires_at"] = time.time() + fresh.get("expires_in", 3600)
    return tok["access_token"]


# ----------------------------------------------------------------- OAuth: Strava

@app.route("/connect/strava")
def connect_strava():
    q = urllib.parse.urlencode({
        "client_id": os.environ["STRAVA_CLIENT_ID"],
        "response_type": "code",
        "redirect_uri": STRAVA_REDIRECT,
        "scope": "activity:read_all",
        "approval_prompt": "auto",
        "state": uid(),
    })
    return redirect("https://www.strava.com/oauth/authorize?" + q)


@app.route("/strava/callback")
def strava_callback():
    code = request.args.get("code")
    if not code:
        return redirect("/")
    r = requests.post("https://www.strava.com/oauth/token", data={
        "client_id": os.environ["STRAVA_CLIENT_ID"],
        "client_secret": os.environ["STRAVA_CLIENT_SECRET"],
        "code": code, "grant_type": "authorization_code",
    }, timeout=20)
    r.raise_for_status()
    # locally this callback lands on a different hostname with no cookie;
    # the shared "local" id makes the store line up anyway
    sid = request.args.get("state") or uid()
    TOKENS.setdefault(sid, {})["strava"] = r.json()
    return redirect(f"{BASE_URL}/" if BASE_URL else f"http://127.0.0.1:{PORT}/")


def strava_token() -> str | None:
    tok = store().get("strava")
    if not tok:
        return None
    if tok.get("expires_at", 0) < time.time() + 300:
        r = requests.post("https://www.strava.com/oauth/token", data={
            "client_id": os.environ["STRAVA_CLIENT_ID"],
            "client_secret": os.environ["STRAVA_CLIENT_SECRET"],
            "refresh_token": tok["refresh_token"],
            "grant_type": "refresh_token",
        }, timeout=20)
        if r.ok:
            store()["strava"] = tok = r.json()
    return tok["access_token"]


@app.route("/dev/seed")
def dev_seed():
    """Local-only shortcut: reuse the CLI's cached logins."""
    if BASE_URL:
        return {"error": "disabled in production"}, 404
    import json
    seeded = []
    for name, path in [("spotify", ".spotify_cache"), ("strava", ".strava_cache")]:
        p = os.path.join(HERE, path)
        if os.path.exists(p):
            TOKENS.setdefault("local", {})[name] = json.load(open(p))
            seeded.append(name)
    return {"seeded": seeded}


# ----------------------------------------------------------------------- pages

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cardio Audio</title><style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, sans-serif; max-width: 680px; margin: 40px auto;
         padding: 0 20px; line-height: 1.55; }
  h1 { font-size: 27px; margin-bottom: 4px; }
  .sub { opacity: .65; margin-top: 0; }
  .card { border: 1px solid rgba(127,127,127,.35); border-radius: 10px;
          padding: 18px 20px; margin: 14px 0; }
  .ok { color: #0a9a0a; font-weight: 600; }
  .btn { display: inline-block; background: #111; color: #fff; padding: 10px 18px;
         border-radius: 8px; text-decoration: none; font-size: 15px; border: 0;
         cursor: pointer; }
  .btn.demo { background: #4a3aa7; }
  .btn.alt { background: #fc4c02; }
  .btn.spot { background: #1db954; }
  label { font-size: 14px; opacity: .8; }
  input[type=number] { width: 70px; padding: 6px; }
  pre { background: rgba(127,127,127,.12); border-radius: 8px; padding: 14px;
        overflow-x: auto; font-size: 12.5px; }
  .note { font-size: 13px; opacity: .6; }
  a { color: #2a78d6; }
</style></head><body>
<h1>Cardio Audio 🏃🎵</h1>
<p class="sub">A running coach that speaks in music — it learns how you run
and builds a Spotify playlist whose tempo locks to your footsteps.</p>
{{ body }}
<p class="note">How it works: your run history → a personal effort model
(interval detection, progressive overload) → per-phase tempo/energy targets →
songs from your own library, placed by an ML risk model of where you tend to
surge or fade.</p>
</body></html>"""


def page(body):
    return render_template_string(PAGE, body=body)


@app.route("/health")
def health():
    return {"ok": True}


@app.route("/")
def home():
    from markupsafe import Markup
    st = store()
    sp_ok, stv_ok = "spotify" in st, "strava" in st
    b = ('<div class="card"><b>Try it now — no sign-in</b>'
         '<p>Watch the full pipeline coach a synthetic runner and build their '
         'playlist, exactly as it would for you.</p>'
         '<a class="btn demo" href="/demo">Run the demo</a></div>')
    b += '<div class="card"><b>1 · Spotify</b><br>'
    b += ('<span class="ok">connected</span> — liked songs + heavy rotation'
          if sp_ok else
          '<p>Your liked songs and current favourites become the playlist pool.</p>'
          '<a class="btn spot" href="/connect/spotify">Connect Spotify</a>')
    b += '</div><div class="card"><b>2 · Strava</b><br>'
    b += ('<span class="ok">connected</span> — recent runs feed the effort model'
          if stv_ok else
          '<p>Your recent runs teach the coach how you actually run.</p>'
          '<a class="btn alt" href="/connect/strava">Connect Strava</a>')
    b += '</div>'
    if sp_ok and stv_ok:
        b += ('<div class="card"><b>3 · Generate</b>'
              '<form method="post" action="/generate">'
              '<p><label>Run length (minutes): '
              '<input type="number" name="duration" value="45" min="15" max="120">'
              '</label> &nbsp; <label><input type="checkbox" name="dry" value="1"> '
              'preview only</label></p>'
              '<button class="btn" type="submit">Build my playlist</button>'
              '<p class="note">Takes ~a minute: fetching runs, fitting your '
              'effort model, matching songs.</p></form></div>')
    elif CONTACT:
        b += (f'<p class="note">Full access is invite-only while the app is in '
              f'Spotify\'s developer mode (25-user cap) — email '
              f'<a href="mailto:{CONTACT}">{CONTACT}</a> to be allowlisted.</p>')
    return page(Markup(b))


@app.route("/demo")
def demo():
    from markupsafe import Markup, escape
    runs = synthetic_history(weeks=8, seed=7)
    profile = model.fit(runs)
    effort, cadence, dur = model.coach_target(profile)
    segs = segment_run(effort, cadence, dur)
    tracks = pool.build_demo_pool()
    playlist = sequence(segs, tracks)

    b = ('<div class="card"><b>Demo — a synthetic recreational runner</b>'
         f'<p>8 weeks of simulated history → the model learned: HR '
         f'{profile.hr_rest:.0f}–{profile.hr_max:.0f}, typical run '
         f'{profile.typical_duration_min:.0f} min, fitness trend '
         f'{profile.trend_per_week:+.3f} effort/week.</p>'
         f'<p>Habitual effort → coached target for next run:</p>'
         f'<pre>{escape(model.sparkline(profile.effort_curve))}\n'
         f'{escape(model.sparkline(effort))}</pre></div>')
    b += (f'<div class="card"><b>The playlist plan '
          f'({playlist.duration_s / 60:.0f} min)</b>'
          f'<pre>{escape(describe(playlist))}</pre>'
          '<p class="note">Demo uses an offline song pool. With accounts '
          'connected, these become real songs from the runner\'s own library, '
          'and an ML risk model places favourites where they tend to surge and '
          'calm tracks where they tend to fade.</p></div>')
    b += '<p><a href="/">&larr; back</a></p>'
    return page(Markup(b))


@app.route("/generate", methods=["POST"])
def generate():
    from markupsafe import Markup, escape
    sp_tok, st_tok = spotify_token(), strava_token()
    if not (sp_tok and st_tok):
        return redirect("/")
    duration = float(request.form.get("duration", 45))
    dry = bool(request.form.get("dry"))

    runs = strava.fetch_runs(access_token=st_tok)
    note = f"{len(runs)} Strava runs"
    if len(runs) < 6:
        runs = runs + synthetic_history(weeks=8, seed=7)
        note += " (+ synthetic prior while history is thin)"
    profile = model.fit(runs)
    effort, cadence, dur = model.coach_target(profile, duration_min=duration)
    segs = segment_run(effort, cadence, dur)

    try:
        from cardio_audio import risk
        risk.annotate_segments(segs, [r for r in runs if r.source != "synthetic"],
                               verbose=False)
    except Exception:
        pass  # risk model optional — placement falls back to plan only

    sp = spotipy.Spotify(auth=sp_tok)
    taste = spotify_client.taste_tracks(sp)
    tracks = pool.build_real_pool(taste, segs, verbose=False)
    playlist = sequence(segs, tracks)

    lines = []
    for p in playlist.placed:
        m, s = divmod(int(p.cue_s), 60)
        lines.append(f"{m:3d}:{s:02d}  [{p.segment.label:<14}] "
                     f"{p.track.name} — {p.track.artist}")
    cue = "\n".join(str(escape(ln)) for ln in lines)

    body = (f"<div class='card'><b>Your plan</b><br>{escape(note)} · "
            f"{len(segs)} segments · {dur:.0f} min")
    iv = profile.intervals
    if iv and iv.is_interval_style:
        body += (f" · interval style: ~{iv.reps:.0f} × ({iv.work_min:.1f} min hard"
                 f" / {iv.rest_min:.1f} min easy)")
    body += f"</div><pre>{cue}</pre>"

    if dry:
        body += "<p>Preview only — nothing was written to Spotify.</p>"
    else:
        from datetime import date
        name = f"Run Coach · {date.today():%b %d} · {dur:.0f} min"
        url = spotify_client.create_playlist(
            sp, name, playlist.uris,
            "Auto-generated by cardio-audio: tuned to your predicted effort curve.")
        body += (f"<p><a class='btn spot' href='{escape(url)}'>"
                 f"Open in Spotify</a></p>")
    body += "<p><a href='/'>&larr; back</a></p>"
    return page(Markup(body))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=PORT, debug=False)
