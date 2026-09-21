"""Strava ingestion: pull your recent runs (heart rate, speed, cadence streams).

One-time setup:
  1. Create an API app at https://www.strava.com/settings/api
     (category: Training; Authorization Callback Domain: localhost)
  2. Put STRAVA_CLIENT_ID / STRAVA_CLIENT_SECRET in .env
  3. Run `python -m cardio_audio.strava` once — it opens the browser to
     authorize and caches the refresh token in .strava_cache.

After that, cli.py can call fetch_runs() any time.
"""

from __future__ import annotations

import http.server
import json
import os
import threading
import urllib.parse
import webbrowser
from datetime import datetime

import numpy as np
import requests
from dotenv import load_dotenv

from .runs import Run, DT

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(_HERE, ".strava_cache")
API = "https://www.strava.com/api/v3"


def _creds() -> tuple[str, str]:
    load_dotenv(os.path.join(_HERE, ".env"))
    cid, sec = os.environ.get("STRAVA_CLIENT_ID"), os.environ.get("STRAVA_CLIENT_SECRET")
    if not cid or not sec:
        raise SystemExit("Set STRAVA_CLIENT_ID and STRAVA_CLIENT_SECRET in .env "
                         "(create an app at strava.com/settings/api)")
    return cid, sec


def _authorize() -> dict:
    """Browser OAuth flow; captures the code on a local HTTP server."""
    cid, sec = _creds()
    code_holder: dict = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            code_holder["code"] = q.get("code", [None])[0]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Authorized - you can close this tab.")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 8723), Handler)
    done = threading.Thread(target=srv.handle_request, daemon=True)
    done.start()
    url = ("https://www.strava.com/oauth/authorize?" + urllib.parse.urlencode({
        "client_id": cid, "response_type": "code",
        "redirect_uri": "http://localhost:8723/callback",
        "scope": "activity:read_all", "approval_prompt": "auto"}))
    print("Opening browser for Strava authorization…")
    webbrowser.open(url)
    done.join(timeout=300)
    if not code_holder.get("code"):
        raise SystemExit("Authorization timed out or was denied.")
    tok = requests.post("https://www.strava.com/oauth/token", data={
        "client_id": cid, "client_secret": sec,
        "code": code_holder["code"], "grant_type": "authorization_code"},
        timeout=20).json()
    with open(CACHE, "w") as f:
        json.dump(tok, f)
    return tok


def _token() -> str:
    cid, sec = _creds()
    if not os.path.exists(CACHE):
        return _authorize()["access_token"]
    tok = json.load(open(CACHE))
    if tok.get("expires_at", 0) < datetime.now().timestamp() + 300:
        tok = requests.post("https://www.strava.com/oauth/token", data={
            "client_id": cid, "client_secret": sec,
            "refresh_token": tok["refresh_token"],
            "grant_type": "refresh_token"}, timeout=20).json()
        with open(CACHE, "w") as f:
            json.dump(tok, f)
    return tok["access_token"]


def fetch_runs(limit: int = 30, access_token: str | None = None) -> list[Run]:
    """Recent runs as Run objects with hr/speed/cadence resampled to DT.
    Pass access_token to fetch for another athlete (web app); defaults to
    the locally cached login."""
    hdrs = {"Authorization": f"Bearer {access_token or _token()}"}
    acts = fetch_activities(hdrs["Authorization"].removeprefix("Bearer "), limit)
    runs = []
    for a in acts:
        if a.get("type") != "Run":
            continue
        r = requests.get(
            f"{API}/activities/{a['id']}/streams",
            params={"keys": "time,heartrate,velocity_smooth,cadence",
                    "key_by_type": "true"},
            headers=hdrs, timeout=20)
        if r.status_code != 200:
            continue
        s = r.json()
        if "time" not in s:
            continue
        t = np.array(s["time"]["data"], float)
        if len(t) < 2 or t[-1] <= t[0]:
            continue
        grid = np.arange(t[0], t[-1], DT)

        def stream(key, scale=1.0):
            if key not in s:
                return np.full(len(grid), np.nan)
            return np.interp(grid, t, np.array(s[key]["data"], float)) * scale

        runs.append(Run(
            start=datetime.fromisoformat(a["start_date"].replace("Z", "+00:00")),
            dt=DT,
            hr=stream("heartrate"),
            speed=stream("velocity_smooth"),
            cadence=stream("cadence", scale=2.0),  # Strava cadence is per-foot
            source=f"strava:{a['id']}",
            meta={"name": a.get("name"), "distance": a.get("distance"), "id": a["id"]},
        ))
    return sorted(runs, key=lambda r: r.start)


def fetch_activities(access_token: str, limit: int = 30) -> list[dict]:
    response = requests.get(f"{API}/athlete/activities", params={"per_page": limit},
                            headers={"Authorization": f"Bearer {access_token}"}, timeout=20)
    response.raise_for_status()
    return [a for a in response.json() if a.get("type") == "Run"]


if __name__ == "__main__":
    got = fetch_runs()
    print(f"Fetched {len(got)} runs:")
    for r in got:
        print(f"  {r.start:%Y-%m-%d}  {r.duration_min:.0f} min  "
              f"avg HR {np.nanmean(r.hr):.0f}  ({r.meta.get('name')})")
