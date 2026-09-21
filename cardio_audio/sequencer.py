"""Pick tracks to tile the run's segments: right tempo, right energy,
durations that add up, no repeats."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .music import Segment, tempo_distance

W_TEMPO = 1.0       # cost per BPM of mismatch
W_ENERGY = 60.0     # cost per unit of energy mismatch (0..1 scale)
W_UNFAMILIAR = 12.0  # cost of a track the runner doesn't know
W_ON_REPEAT = 8.0   # bonus for songs on the runner's heavy rotation now
DANCE_FLOOR = 0.40  # below this the beat is too weak to lock a cadence to
W_WEAKBEAT = 40.0   # cost per unit of danceability below the floor
W_VALENCE = 6.0     # push/kick tiebreak: motivational (positive) music
HIGH_EFFORT = ("push", "finishing kick")

# ML risk-aware placement: music moves WITH the runner, never against them.
# Surge windows: reward energy headroom + favorites (ride the wave).
# Fade windows: punish energy above target (don't rattle a tired runner),
# reward familiar comfort. Risks come from the trained pace model (risk.py).
W_SURGE_RIDE = 25.0   # per energy-unit of headroom, scaled by surge risk
W_SURGE_FAV = 6.0     # extra pull for on-repeat tracks in surge windows
W_FADE_CALM = 40.0    # per energy-unit above target, scaled by fade risk
W_FADE_COMFORT = 4.0  # pull toward familiar tracks in fade windows


@dataclass
class Track:
    id: str            # Spotify ID
    name: str
    artist: str
    duration_ms: int
    tempo: float
    energy: float
    familiar: bool = False    # from the runner's own library, not a rec
    on_repeat: bool = False   # in the runner's current top tracks
    danceability: float = 0.6  # beat strength / rhythmic stability
    valence: float = 0.5       # musical positivity

    @property
    def uri(self) -> str:
        return f"spotify:track:{self.id}"

    @property
    def duration_s(self) -> float:
        return self.duration_ms / 1000.0


@dataclass
class PlacedTrack:
    track: Track
    segment: Segment
    cue_s: float  # when in the run this track starts


@dataclass
class Playlist:
    placed: list[PlacedTrack] = field(default_factory=list)

    @property
    def uris(self) -> list[str]:
        return [p.track.uri for p in self.placed]

    @property
    def duration_s(self) -> float:
        return sum(p.track.duration_s for p in self.placed)


def cost_components(track: Track, seg: Segment) -> dict[str, float]:
    """Versionable decision evidence; these are heuristic costs, not probabilities."""
    return {
        "tempo": W_TEMPO * tempo_distance(track.tempo, seg.bpm),
        "energy": W_ENERGY * abs(track.energy - seg.energy),
        "unfamiliar": 0.0 if track.familiar else W_UNFAMILIAR,
        "on_repeat": -W_ON_REPEAT if track.on_repeat else 0.0,
        "weak_beat": W_WEAKBEAT * max(DANCE_FLOOR - track.danceability, 0.0),
        "valence": -W_VALENCE * (track.valence - 0.5) if seg.label in HIGH_EFFORT else 0.0,
        "surge": -seg.surge_risk * (W_SURGE_RIDE * min(max(track.energy - seg.energy, 0.0), 0.2)
                                    + (W_SURGE_FAV if track.on_repeat else 0.0)),
        "fade": seg.fade_risk * (W_FADE_CALM * max(track.energy - seg.energy, 0.0)
                                  - (W_FADE_COMFORT if track.familiar else 0.0)),
    }


def _cost(track: Track, seg: Segment) -> float:
    return sum(cost_components(track, seg).values())


def sequence(segments: list[Segment], pool: list[Track]) -> Playlist:
    """Greedy tiling: walk the run start-to-finish, at each point pick the
    best-fitting unused track for the segment we're currently inside."""
    playlist = Playlist()
    if not segments:
        return playlist
    pool = [t for t in pool if t.duration_ms > 0 and t.tempo > 0
            and all(math.isfinite(v) for v in
                    (t.duration_ms, t.tempo, t.energy, t.danceability, t.valence))]
    used: set[str] = set()
    clock = 0.0
    total = segments[-1].end_s

    while clock < total:  # whole songs must cover the requested run
        seg = next((s for s in segments if s.start_s <= clock < s.end_s),
                   segments[-1])
        # prefer a track that fits inside what's left of this segment, but a
        # good musical match matters more than perfect tiling
        remaining = seg.end_s - clock
        candidates = [t for t in pool if t.id not in used]
        if not candidates:
            break
        best = min(candidates,
                   key=lambda t: _cost(t, seg)
                   + 0.02 * max(t.duration_s - remaining - 60, 0))
        playlist.placed.append(PlacedTrack(track=best, segment=seg, cue_s=clock))
        used.add(best.id)
        clock += best.duration_s
    return playlist


def describe(playlist: Playlist) -> str:
    lines = []
    last_label = None
    for p in playlist.placed:
        if p.segment.label != last_label:
            lines.append(f"\n  ── {p.segment.label.upper()}  "
                         f"(target {p.segment.bpm:.0f} steps/min, "
                         f"energy {p.segment.energy:.2f})")
            last_label = p.segment.label
        m, s = divmod(int(p.cue_s), 60)
        lines.append(f"  {m:2d}:{s:02d}  {p.track.name} — {p.track.artist}   "
                     f"[{p.track.tempo:.0f} bpm, energy {p.track.energy:.2f}]")
    return "\n".join(lines)
