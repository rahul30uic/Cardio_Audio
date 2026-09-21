"""Spotify connection: user library in, generated playlist out.

Credentials come from .env; the OAuth token is cached in .spotify_cache
(seeded from your earlier project, so no re-login needed).
"""

from __future__ import annotations

import csv
import os
import re

import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyOAuth

SCOPE = ("user-library-read user-top-read playlist-modify-public "
         "playlist-modify-private user-read-private "
         "user-read-playback-state user-modify-playback-state")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def client() -> spotipy.Spotify:
    load_dotenv(os.path.join(_HERE, ".env"))
    return spotipy.Spotify(auth_manager=SpotifyOAuth(
        client_id=os.environ["SPOTIFY_CLIENT_ID"],
        client_secret=os.environ["SPOTIFY_CLIENT_SECRET"],
        redirect_uri=os.environ.get("SPOTIFY_REDIRECT_URI",
                                    "http://127.0.0.1:8080/callback"),
        scope=SCOPE,
        cache_path=os.path.join(_HERE, ".spotify_cache"),
        open_browser=True,
    ))


def saved_tracks(sp: spotipy.Spotify, limit: int = 200) -> list[dict]:
    """The user's liked songs: [{spotify_id, name, artist, duration_ms}]."""
    out, offset = [], 0
    while len(out) < limit:
        page = sp.current_user_saved_tracks(limit=50, offset=offset)
        items = page.get("items", [])
        if not items:
            break
        for it in items:
            t = it.get("track") or {}
            if t.get("id"):
                out.append({
                    "spotify_id": t["id"],
                    "name": t["name"],
                    "artist": ", ".join(a["name"] for a in t["artists"]),
                    "duration_ms": t["duration_ms"],
                })
        offset += 50
    return out


def top_tracks(sp: spotipy.Spotify, limit: int = 50) -> list[dict]:
    """The user's current heavy rotation: top tracks of the last ~4 weeks
    (the API-accessible equivalent of the On Repeat playlist)."""
    page = sp.current_user_top_tracks(limit=min(limit, 50),
                                      time_range="short_term")
    return [{
        "spotify_id": t["id"],
        "name": t["name"],
        "artist": ", ".join(a["name"] for a in t["artists"]),
        "duration_ms": t["duration_ms"],
    } for t in page.get("items", []) if t.get("id")]


def taste_tracks(sp: spotipy.Spotify, limit: int = 200) -> list[dict]:
    """Liked songs merged with current top tracks; the tracks the user has
    on heavy rotation right now carry on_repeat=True."""
    taste = saved_tracks(sp, limit=limit)
    by_id = {t["spotify_id"]: t for t in taste}
    for t in top_tracks(sp):
        if t["spotify_id"] in by_id:
            by_id[t["spotify_id"]]["on_repeat"] = True
        else:
            t["on_repeat"] = True
            taste.append(t)
    return taste


def top_tracks_csv(path: str) -> list[dict]:
    """Fallback taste source: the my_top_tracks.csv you exported earlier."""
    out = []
    with open(path) as f:
        for row in csv.DictReader(f):
            m = re.search(r"track[:/]([A-Za-z0-9]+)", row.get("Track URI", "")
                          or row.get("Track URL", ""))
            if m:
                out.append({
                    "spotify_id": m.group(1),
                    "name": row["Track"],
                    "artist": row["Artists"],
                    "duration_ms": None,  # filled from Spotify later
                })
    return out


def track_durations(sp: spotipy.Spotify, ids: list[str]) -> dict[str, int]:
    out = {}
    for sid in ids:
        t = sp.track(sid)
        if t:
            out[t["id"]] = t["duration_ms"]
    return out


def create_playlist(sp: spotipy.Spotify, name: str, uris: list[str],
                    description: str = "") -> str:
    pl = create_empty_playlist(sp, name, description)
    for i in range(0, len(uris), 100):
        sp._post(f"playlists/{pl['id']}/items", payload={"uris": uris[i:i + 100]})
    return pl["external_urls"]["spotify"]


def create_empty_playlist(sp, name: str, description: str = "") -> dict:
    """2026 API paths; isolated here until supported by all Spotipy releases."""
    return sp._post("me/playlists", payload={
        "name": name, "public": False, "description": description[:300]})


def replace_playlist(sp, playlist_id: str, uris: list[str]) -> None:
    """An idempotent single write for the web app's bounded playlists."""
    if not 1 <= len(uris) <= 100:
        raise ValueError("Playlist must contain between 1 and 100 tracks")
    sp._put(f"playlists/{playlist_id}/items", payload={"uris": uris})
