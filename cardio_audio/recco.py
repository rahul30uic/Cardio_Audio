"""ReccoBeats client — free replacement for Spotify's deprecated Audio
Features API. Accepts Spotify track IDs directly.
"""

from __future__ import annotations

import re

import requests

BASE = "https://api.reccobeats.com/v1"
BATCH = 40


def audio_features(spotify_ids: list[str]) -> dict[str, dict]:
    """Map spotify_id -> {tempo, energy, danceability, ...}. IDs ReccoBeats
    doesn't know are simply absent from the result."""
    out: dict[str, dict] = {}
    for i in range(0, len(spotify_ids), BATCH):
        chunk = spotify_ids[i : i + BATCH]
        r = requests.get(f"{BASE}/audio-features",
                         params={"ids": ",".join(chunk)},
                         headers={"Accept": "application/json"}, timeout=20)
        r.raise_for_status()
        for item in r.json().get("content", []):
            sid = _spotify_id(item.get("href", ""))
            if sid:
                out[sid] = item
    return out


def recommend(seed_ids: list[str], size: int = 20, *,
              tempo: float | None = None, energy: float | None = None,
              danceability: float | None = None) -> list[dict]:
    """Taste-based recommendations biased toward a tempo/energy target.
    Returns [{spotify_id, name, artist, duration_ms}, ...]."""
    params: dict = {"size": min(size, 100), "seeds": ",".join(seed_ids[:5])}
    if tempo is not None:
        params["tempo"] = round(tempo, 1)
    if energy is not None:
        params["energy"] = round(energy, 2)
    if danceability is not None:
        params["danceability"] = round(danceability, 2)
    r = requests.get(f"{BASE}/track/recommendation", params=params,
                     headers={"Accept": "application/json"}, timeout=20)
    r.raise_for_status()
    out = []
    for t in r.json().get("content", []):
        sid = _spotify_id(t.get("href", ""))
        if sid:
            out.append({
                "spotify_id": sid,
                "name": t.get("trackTitle", "?"),
                "artist": ", ".join(a["name"] for a in t.get("artists", [])),
                "duration_ms": t.get("durationMs", 210000),
            })
    return out


def track_details(spotify_ids: list[str]) -> dict[str, dict]:
    """Map spotify_id -> {name, artist, duration_ms} (no Spotify auth needed)."""
    out: dict[str, dict] = {}
    for i in range(0, len(spotify_ids), BATCH):
        chunk = spotify_ids[i : i + BATCH]
        r = requests.get(f"{BASE}/track", params={"ids": ",".join(chunk)},
                         headers={"Accept": "application/json"}, timeout=20)
        r.raise_for_status()
        for t in r.json().get("content", []):
            sid = _spotify_id(t.get("href", ""))
            if sid:
                out[sid] = {
                    "name": t.get("trackTitle", "?"),
                    "artist": ", ".join(a["name"] for a in t.get("artists", [])),
                    "duration_ms": t.get("durationMs", 210000),
                }
    return out


def _spotify_id(href: str) -> str | None:
    m = re.search(r"open\.spotify\.com/track/([A-Za-z0-9]+)", href or "")
    return m.group(1) if m else None
