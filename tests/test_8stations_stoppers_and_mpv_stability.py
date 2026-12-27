"""Regression tests for 8-station EDM/UKG split, seed-bias stoppers, amateur cover filter, unified stop button, and mpv 4G/freeze stability."""

from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.adapters.audio_stream import AudioStreamResolver, CachedAudioStream
from src.adapters.mpv_player import TERMUX_AO_PRIORITY, MpvLocalPlayer
from src.adapters.youtube import YouTubeMusicAdapter, is_slop_or_unofficial
from src.db import RadioDatabase
from src.digger.history_importer import (
    classify_entry_to_station,
    default_theory_stations,
    generate_stations_yaml,
)
from src.digger.pool import CandidatePoolDigger
from src.models import (
    StationConfig,
    TrackEntity,
    load_known_familiar_artists,
    normalize_artist,
    split_artist_credits,
)
from src.recommender.bandit import ContextualBanditRecommender

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_INDEX_PATH = PROJECT_ROOT / "web" / "index.html"


# ---------------------------------------------------------------------------
# 1. 8-station EDM vs UKG split & routing
# ---------------------------------------------------------------------------
def test_8_stations_split_edm_and_ukg_cleanly(tmp_path: Path) -> None:
    stations = default_theory_stations()
    assert len(stations) == 12
    by_id = {s.station_id: s for s in stations}
    assert "edm_dance_party" in by_id
    assert "ukg_bass_bounce" in by_id
    assert "old_school_hiphop" in by_id
    assert "lofi_jazz_sampling" in by_id
    assert "fast_furious_drive" in by_id
    assert "modern_country_crossover" in by_id

    edm = by_id["edm_dance_party"]
    ukg = by_id["ukg_bass_bounce"]

    # EDM station must be pure 4-on-the-floor festival EDM with zero UKG contamination
    assert edm.name == "ブチ上げ 4つ打ち"
    assert edm.region_policy == "western_only"
    edm_artists_low = {a.lower() for a in edm.seed_artists}
    assert not (edm_artists_low & {"notion", "chrystal", "sammy virji", "interplanetary criminal", "oppidan", "conducta", "mph"})
    assert not any("uk garage" in t or "2-step" in t or "ukg" in t for t in edm.seed_tags)

    # UKG station must have diverse seeds and high syncopation/bounce T2
    assert ukg.name == "跳ねUKG ＆ ベース"
    assert ukg.region_policy == "western_only"
    assert len(ukg.seed_artists) >= 8
    assert ukg.target_theory_vector["T2"] > edm.target_theory_vector["T2"]

    # Routing checks
    assert classify_entry_to_station("Chrystal & NOTION", "The Days (NOTION Remix)") == "ukg_bass_bounce"
    assert classify_entry_to_station("Sammy Virji", "If U Need It") == "ukg_bass_bounce"
    assert classify_entry_to_station("Interplanetary Criminal", "B.O.T.A.") == "ukg_bass_bounce"
    assert classify_entry_to_station("Oppidan", "Mr. Sandman") == "ukg_bass_bounce"
    assert classify_entry_to_station("Conducta", "Whippet") == "ukg_bass_bounce"
    assert classify_entry_to_station("MPH", "Run It") == "ukg_bass_bounce"
    assert classify_entry_to_station("Unknown Producer", "Midnight Speed Garage 2-Step") == "ukg_bass_bounce"

    assert classify_entry_to_station("Avicii", "Levels") == "edm_dance_party"
    assert classify_entry_to_station("Avicii", "Wake Me Up") == "modern_country_crossover"
    assert classify_entry_to_station("Calvin Harris", "Feel So Close") == "edm_dance_party"
    assert classify_entry_to_station("Tiesto", "Red Lights") == "edm_dance_party"

    # Default generate_stations_yaml produces 12 stations
    out_yaml = tmp_path / "stations.yaml"
    summary = generate_stations_yaml(output_path=out_yaml, offline=True)
    assert summary["station_count"] == 12
    assert "ukg_bass_bounce" in summary["station_ids"]
    assert "edm_dance_party" in summary["station_ids"]
    assert "old_school_hiphop" in summary["station_ids"]
    assert "lofi_jazz_sampling" in summary["station_ids"]
    assert "modern_country_crossover" in summary["station_ids"]
    assert "fast_furious_drive" in summary["station_ids"]


# ---------------------------------------------------------------------------
# 2. Combined-credit splitting & self-exclusion
# ---------------------------------------------------------------------------
def test_combined_credit_splitting_and_seed_self_exclusion(tmp_path: Path) -> None:
    assert split_artist_credits("Chrystal & NOTION") == ["chrystal", "notion"]
    assert split_artist_credits("Artist A feat. Artist B") == ["artist a", "artist b"]
    assert split_artist_credits("Artist A x Artist B") == ["artist a", "artist b"]
    assert split_artist_credits("Artist A × Artist B") == ["artist a", "artist b"]
    assert split_artist_credits("Artist A, Artist B ft. Artist C") == ["artist a", "artist b", "artist c"]

    # load_known_familiar_artists expands combined credits
    st_yaml = tmp_path / "stations.yaml"
    st_yaml.write_text(
        "history_index:\n  known_familiar_artists:\n    - 'Chrystal & NOTION'\nstations: []\n",
        encoding="utf-8",
    )
    familiar = load_known_familiar_artists(st_yaml)
    assert "chrystal" in familiar
    assert "notion" in familiar

    # dig_station excludes standalone NOTION when "Chrystal & NOTION" is a seed or familiar artist
    class FakeYT:
        def search(self, query: str, filter: str = "songs", limit: int = 8):
            _ = (filter, limit)
            if "chrystal" in query.lower():
                return [
                    {
                        "videoId": "SEED_UKG_01",
                        "title": "The Days (NOTION Remix)",
                        "artists": [{"name": "Chrystal & NOTION", "id": "UC_CN"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "resultType": "song",
                        "duration": "3:10",
                        "views": "5M",
                    }
                ]
            return []

        def get_watch_playlist(self, videoId: str, radio: bool = True, limit: int = 25):
            _ = (videoId, radio, limit)
            return {
                "tracks": [
                    {
                        "videoId": "VID_NOTION_SOLO",
                        "title": "Solo Track",
                        "artists": [{"name": "NOTION", "id": "UC_NOTION"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "3:05",
                        "views": "200K",
                    },
                    {
                        "videoId": "VID_FRESH_UKG",
                        "title": "Fresh Garage Cut",
                        "artists": [{"name": "Higgo", "id": "UC_HIGGO"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "3:15",
                        "views": "150K",
                    },
                ]
            }

        def get_artist(self, browseId: str):
            _ = browseId
            return {}

    db = RadioDatabase(tmp_path / "radio.db")
    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter(client=FakeYT()))
    st = StationConfig(
        station_id="ukg_bass_bounce",
        name="跳ねUKG ＆ ベース",
        seed_tags=["uk garage"],
        seed_artists=["Chrystal & NOTION"],
        spotify_anchor_seeds=["Chrystal & NOTION - The Days (NOTION Remix)"],
        region_policy="western_only",
    )
    res = digger.dig_station(st, target_pool_size=10)
    eligible = db.get_eligible_candidates("ukg_bass_bounce", 500_000_000)
    vids = {t.video_id for t in eligible}
    assert "VID_NOTION_SOLO" not in vids
    assert "VID_FRESH_UKG" in vids
    assert res["skipped_familiar_artist"] >= 1


# ---------------------------------------------------------------------------
# 3. Single-seed 25% pool cap & round-robin distribution
# ---------------------------------------------------------------------------
def test_per_seed_25pct_pool_cap_and_round_robin_collection(tmp_path: Path) -> None:
    seed_names = ["SeedAlpha", "SeedBeta", "SeedGamma", "SeedDelta"]

    class FakeYTMultiSeed:
        def search(self, query: str, filter: str = "songs", limit: int = 8):
            _ = (filter, limit)
            for idx, name in enumerate(seed_names):
                if name.lower() in query.lower():
                    return [
                        {
                            "videoId": f"SEED_V{idx}",
                            "title": f"Anchor {idx}",
                            "artists": [{"name": name, "id": f"UC_S{idx}"}],
                            "videoType": "MUSIC_VIDEO_TYPE_ATV",
                            "resultType": "song",
                            "duration": "3:00",
                            "views": "1M",
                        }
                    ]
            return []

        def get_watch_playlist(self, videoId: str, radio: bool = True, limit: int = 25):
            _ = (radio, limit)
            if videoId == "SEED_V0":
                # SeedAlpha floods with 16 high-view tracks
                return {
                    "tracks": [
                        {
                            "videoId": f"V_ALPHA_{i:02d}",
                            "title": f"Alpha Gem {i}",
                            "artists": [{"name": f"AlphaArtist {i}", "id": f"UC_A{i}"}],
                            "videoType": "MUSIC_VIDEO_TYPE_ATV",
                            "length": "3:00",
                            "views": f"{20 - i}M",
                        }
                        for i in range(16)
                    ]
                }
            idx = int(videoId[-1])
            return {
                "tracks": [
                    {
                        "videoId": f"V_S{idx}_{i:02d}",
                        "title": f"Seed{idx} Gem {i}",
                        "artists": [{"name": f"S{idx}Artist {i}", "id": f"UC_S{idx}_{i}"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "3:00",
                        "views": "500K",
                    }
                    for i in range(2)
                ]
            }

        def get_artist(self, browseId: str):
            _ = browseId
            return {}

    db = RadioDatabase(tmp_path / "radio.db")
    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter(client=FakeYTMultiSeed()))
    st = StationConfig(
        station_id="ukg_bass_bounce",
        name="跳ねUKG ＆ ベース",
        seed_tags=["uk garage"],
        seed_artists=seed_names,
        spotify_anchor_seeds=[f"{name} - Anchor" for name in seed_names],
        region_policy="western_only",
    )
    res = digger.dig_station(st, target_pool_size=20)
    # SeedAlpha capped at 25% of 20 = 5 tracks (11 excess skipped); other 3 seeds contribute 2 each -> 11 total
    assert res["added"] == 11
    assert res["skipped_seed_cap"] == 11

    eligible = db.get_eligible_candidates("ukg_bass_bounce", 500_000_000)
    per_seed: dict[str, int] = {}
    for tr in eligible:
        s = normalize_artist(tr.seed_artist or "")
        per_seed[s] = per_seed.get(s, 0) + 1

    # Max 25% of target_pool_size=20 -> 5 tracks per seed, and all 4 seeds represented
    assert len(per_seed) == 4
    assert per_seed["seedalpha"] == 5
    assert all(cnt <= 5 for cnt in per_seed.values())


# ---------------------------------------------------------------------------
# 4. Stage 3 consecutive-seed penalty & 30-40% forced Explore slots
# ---------------------------------------------------------------------------
def test_stage3_consecutive_seed_penalty_and_forced_explore_ratio(tmp_path: Path) -> None:
    st = StationConfig(
        station_id="ukg_bass_bounce",
        name="跳ねUKG ＆ ベース",
        seed_tags=["uk garage", "2-step"],
        seed_artists=["NOTION", "Sammy Virji", "Conducta", "Oppidan"],
    )
    bandit = ContextualBanditRecommender(
        station_id="ukg_bass_bounce",
        seed_tags=st.seed_tags,
        model_path=tmp_path / "bandit_ukg.pkl",
        station_config=st,
    )
    # Train once so exploit vs explore mode distinction is active
    train_tr = TrackEntity.build(
        artist="Warmup Artist",
        title="Warmup",
        tags=["uk garage", "2-step"],
        view_count=500_000,
        video_id="VID_WARMUP",
        seed_artist="Conducta",
    )
    bandit.update(train_tr, event_type="GOOD")

    # Build 12 candidates across 4 seeds (3 from NOTION, 3 from Sammy Virji, 3 from Conducta, 3 from Oppidan)
    candidates: list[TrackEntity] = []
    for seed_idx, seed_name in enumerate(["NOTION", "Sammy Virji", "Conducta", "Oppidan"]):
        for j in range(3):
            candidates.append(
                TrackEntity.build(
                    artist=f"UKG Artist {seed_idx}_{j}",
                    title=f"Track {seed_idx}_{j}",
                    tags=["uk garage", "2-step"],
                    view_count=1_000_000,
                    video_id=f"VID_CAND_{seed_idx}_{j}",
                    seed_artist=seed_name,
                    cooccurrence_count=2 if seed_name != "NOTION" and j == 0 else 1,
                )
            )

    # Recent 3 played tracks were all from NOTION -> NOTION-seeded candidates must be penalized
    ranked = bandit.rank_candidates(
        candidates,
        seen_artists=set(),
        limit=10,
        recent_seed_artists=["NOTION", "NOTION", "NOTION"],
    )
    assert len(ranked) == 10
    assert normalize_artist(ranked[0].track.seed_artist or "") != "notion"
    assert normalize_artist(ranked[1].track.seed_artist or "") != "notion"

    # At least 30% of batch slots are forced "探索"
    explore_slots = sum(1 for item in ranked if item.mode == "探索")
    assert explore_slots >= 3  # 30-40% of 10

    # Batch of 3 has at least 1 forced Explore slot (33.3%)
    ranked_3 = bandit.rank_candidates(
        candidates,
        seen_artists=set(),
        limit=3,
        recent_seed_artists=["NOTION", "NOTION"],
    )
    assert sum(1 for item in ranked_3 if item.mode == "探索") >= 1


# ---------------------------------------------------------------------------
# 5. Strengthened amateur cover / 歌ってみた filter & [公式MV代替] verification
# ---------------------------------------------------------------------------
def test_amateur_cover_nfkc_filter_and_strict_omv_fallback() -> None:
    base_song = {
        "videoType": "MUSIC_VIDEO_TYPE_ATV",
        "artists": [{"name": "Sammy Virji", "id": "UC_SV"}],
        "album": {"name": "Album"},
    }
    # NFKC full-width and JP/EN amateur cover/piano/acoustic/karaoke/live/instrumental variants rejected
    rejected_titles = [
        "The Days (歌ってみた)",
        "The Days 弾いてみた",
        "The Days (ＣＯＶＥＲ)",
        "The Days (ＰＩＡＮＯ Ver.)",
        "The Days (Acoustic Session)",
        "The Days (Karaoke / カラオケ)",
        "The Days (Live at Club)",
        "The Days (Instrumental)",
        "The Days (ピアノアレンジ)",
        "The Days (インスト)",
    ]
    for title in rejected_titles:
        assert is_slop_or_unofficial({**base_song, "title": title}) is True, f"Should reject: {title}"

    # UGC amateur remix rejected
    ugc_remix = {
        "videoType": "MUSIC_VIDEO_TYPE_UGC",
        "title": "The Days (Bedroom Remix)",
        "artists": [{"name": "RandomDJ", "id": "UC_RND"}],
    }
    assert is_slop_or_unofficial(ugc_remix, allow_verified_watch_ugc=True) is True

    # Legitimate official ATV remix passes
    official_remix = {
        **base_song,
        "title": "The Days (NOTION Remix)",
    }
    assert is_slop_or_unofficial(official_remix) is False

    # [公式MV代替] find_embeddable_alternative rejects amateur personal channel & low-view uploads,
    # and accepts verified official artist/VEVO/Topic channel
    class FakeYTAlt:
        def search(self, query: str, filter: str = "videos", limit: int = 8):
            _ = (query, filter, limit)
            return [
                # Amateur personal uploader with artist name in title -> MUST REJECT
                {
                    "videoId": "VID_AMATEUR_1",
                    "title": "Avicii - Levels (Official Video)",
                    "artists": [{"name": "Taro Guitar Room"}],
                    "videoType": "MUSIC_VIDEO_TYPE_OMV",
                    "duration": "3:18",
                    "views": "850",
                },
                # Amateur piano cover on OMV -> MUST REJECT
                {
                    "videoId": "VID_AMATEUR_2",
                    "title": "Avicii - Levels (ＰＩＡＮＯ Cover)",
                    "artists": [{"name": "Avicii"}],
                    "videoType": "MUSIC_VIDEO_TYPE_OMV",
                    "duration": "3:18",
                    "views": "50K",
                },
                # Genuine official VEVO channel -> MUST ACCEPT
                {
                    "videoId": "VID_OFFICIAL_OK",
                    "title": "Avicii - Levels",
                    "artists": [{"name": "AviciiOfficialVEVO"}],
                    "videoType": "MUSIC_VIDEO_TYPE_OMV",
                    "duration": "3:18",
                    "views": "500M",
                },
            ]

    def ok_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(200, json={"title": "OK"})

    http_client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    adapter = YouTubeMusicAdapter(client=FakeYTAlt(), http_client=http_client, check_embeddable=True)
    try:
        alt = adapter.find_embeddable_alternative("Avicii", "Levels")
        assert alt is not None
        alt_track, alt_kind = alt
        assert alt_kind == "omv"
        assert alt_track.video_id == "VID_OFFICIAL_OK"
    finally:
        adapter.close()


# ---------------------------------------------------------------------------
# 6. mpv 4G auto-reconnect flags & 12s silence-freeze recovery
# ---------------------------------------------------------------------------
class _MiniMockMpvIpc:
    def __init__(self) -> None:
        self.client_sock, self.server_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        self.client_sock.settimeout(0.2)
        self.server_sock.settimeout(0.2)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.commands: list[list[Any]] = []
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = self.server_sock.recv(4096)
            except TimeoutError:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                msg = json.loads(line.decode("utf-8"))
                cmd = msg.get("command") or []
                with self._lock:
                    self.commands.append(cmd)
                req_id = msg.get("request_id")
                if req_id is not None:
                    reply = (json.dumps({"request_id": req_id, "error": "success", "data": None}) + "\n").encode("utf-8")
                    try:
                        self.server_sock.sendall(reply)
                    except OSError:
                        return

    def wait_for_loadfiles(self, count: int, timeout: float = 3.0) -> list[list[Any]]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                loads = [c for c in self.commands if c and c[0] == "loadfile"]
            if len(loads) >= count:
                return loads
            time.sleep(0.02)
        with self._lock:
            return [c for c in self.commands if c and c[0] == "loadfile"]

    def close(self) -> None:
        self._stop.set()
        for s in (self.client_sock, self.server_sock):
            try:
                s.close()
            except OSError:
                pass


def test_mpv_4g_reconnect_flags_and_silence_freeze_recovery(tmp_path: Path) -> None:
    assert TERMUX_AO_PRIORITY == "audiotrack,opensles,aaudio,pulse"

    mock_ipc = _MiniMockMpvIpc()
    resolve_counts: dict[str, int] = {}

    def fake_extract(vid: str) -> CachedAudioStream:
        resolve_counts[vid] = resolve_counts.get(vid, 0) + 1
        return CachedAudioStream(
            video_id=vid,
            url=f"https://audio.example.test/{vid}_try{resolve_counts[vid]}.m4a",
            mime_type="audio/mp4",
        )

    tracks = [
        {"track_id": "t1", "video_id": "FREEZE_VID_1", "artist": "Artist 1", "title": "Song 1", "duration_seconds": 180},
        {"track_id": "t2", "video_id": "FREEZE_VID_2", "artist": "Artist 2", "title": "Song 2", "duration_seconds": 180},
    ]

    def next_provider(station_id: str, count: int, exclude: set[str]) -> list[dict[str, Any]]:
        _ = (station_id, count)
        return [t for t in tracks if t["video_id"] not in exclude and t["track_id"] not in exclude]

    resolver = AudioStreamResolver(extractor=fake_extract)
    mpv = MpvLocalPlayer(
        audio_resolver=resolver,
        next_tracks_provider=next_provider,
        socket_path=tmp_path / "mpv_freeze.sock",
        ipc_connector=lambda _p: mock_ipc.client_sock,
        spawn_process=False,
        stall_timeout_sec=0.12,
        stall_poll_interval_sec=0.03,
    )

    try:
        cmd = mpv._build_mpv_spawn_cmd()
        assert "--ao=audiotrack,opensles,aaudio,pulse" in cmd
        assert "--cache=yes" in cmd
        assert "--demuxer-max-bytes=32MiB" in cmd
        assert "--demuxer-max-back-bytes=16MiB" in cmd
        assert "--demuxer-readahead-secs=300" in cmd
        assert "--stream-lavf-o=reconnect=1,reconnect_streamed=1,reconnect_delay_max=5" in cmd
        assert "--audio-stream-silence=no" in cmd

        # Start playing FREEZE_VID_1 with NO time-pos updates -> simulates silent freeze
        mpv.play("ukg_bass_bounce", track=tracks[0])

        # 1st freeze -> 1x invalidate + force_refresh reload of FREEZE_VID_1 (_try2)
        loads2 = mock_ipc.wait_for_loadfiles(2, timeout=2.0)
        assert len(loads2) >= 2
        assert "FREEZE_VID_1_try1.m4a" in loads2[0][1]
        assert "FREEZE_VID_1_try2.m4a" in loads2[1][1]

        # 2nd freeze on same track -> automatically skips to FREEZE_VID_2
        loads3 = mock_ipc.wait_for_loadfiles(3, timeout=2.0)
        assert len(loads3) >= 3
        assert "FREEZE_VID_2_try1.m4a" in loads3[2][1]
    finally:
        mpv.shutdown()
        mock_ipc.close()


# ---------------------------------------------------------------------------
# 7. Single unified Play/Stop toggle button in web/index.html (HTML/CSS + Node vm)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(shutil.which("node") is None, reason="node is required for JS vm tests")
def test_web_ui_single_unified_play_stop_button_no_wrap_node() -> None:
    html = WEB_INDEX_PATH.read_text(encoding="utf-8")
    assert 'id="btnPlayMute"' in html
    assert 'id="btnStop"' not in html
    assert "white-space: nowrap" in html

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    inline_js = "\n".join(scripts)

    harness = r"""
const vm = require("vm");

function makeElement(id) {
  const listeners = {};
  return {
    id,
    textContent: "",
    innerHTML: "",
    value: "0",
    src: "",
    paused: false,
    currentTime: 0,
    duration: 180,
    style: {},
    className: "",
    classList: {
      _set: new Set(),
      add(c) { this._set.add(c); },
      remove(c) { this._set.delete(c); },
      contains(c) { return this._set.has(c); },
      toggle(c, force) {
        if (force === undefined) {
          if (this._set.has(c)) this._set.delete(c);
          else this._set.add(c);
        } else if (force) this._set.add(c);
        else this._set.delete(c);
      },
    },
    children: [],
    appendChild(child) { this.children.push(child); return child; },
    addEventListener(evt, fn) {
      listeners[evt] = listeners[evt] || [];
      listeners[evt].push(fn);
    },
    async trigger(evt) {
      for (const fn of (listeners[evt] || [])) {
        await fn({ target: this, type: evt });
      }
    },
    play() { this.paused = false; return Promise.resolve(); },
    pause() { this.paused = true; },
  };
}

async function runAll() {
  const elements = {};
  const getEl = (id) => {
    if (!elements[id]) elements[id] = makeElement(id);
    return elements[id];
  };

  let stopCalls = 0;
  let playCalls = 0;
  let serverState = {
    mpv_available: true,
    active: true,
    stopped: false,
    paused: false,
    station_id: "ukg_bass_bounce",
    position_sec: 12.0,
    duration_sec: 180.0,
    track: { track_id: "t1", video_id: "VID_U1", artist: "Sammy Virji", title: "If U Need It", duration_seconds: 180 },
    queue_preview: [],
  };

  const sandbox = {
    console, Date, Math, Number, String, Boolean, Array, Object, Set, Map, Promise, Error,
    encodeURIComponent, setTimeout, clearTimeout,
    setInterval: () => 1,
    clearInterval: () => {},
    AbortController: typeof AbortController !== "undefined" ? AbortController : undefined,
    document: { hidden: false, getElementById: getEl, createElement: (t) => makeElement(t), addEventListener: () => {} },
    window: { location: { origin: "http://127.0.0.1:8000" }, addEventListener: () => {} },
    navigator: {},
    MediaMetadata: function (o) { return o; },
    YT: { PlayerState: { UNSTARTED: -1, ENDED: 0, PLAYING: 1, PAUSED: 2, BUFFERING: 3, CUED: 5 } },
    fetch: async (url) => {
      if (url === "/health") {
        return { ok: true, status: 200, json: async () => ({ status: "ok", mpv_available: true, audio_stream_available: true }) };
      }
      if (url === "/stations") {
        return { ok: true, status: 200, json: async () => ({ stations: [{ station_id: "ukg_bass_bounce", name: "跳ねUKG ＆ ベース", vibe: "2ステップ", candidate_count: 10 }] }) };
      }
      if (url === "/api/local-player/state") {
        return { ok: true, status: 200, json: async () => ({ ...serverState }) };
      }
      if (url === "/api/local-player/stop") {
        stopCalls += 1;
        serverState = { ...serverState, active: false, stopped: true, paused: false };
        return { ok: true, status: 200, json: async () => ({ ...serverState }) };
      }
      if (url === "/api/local-player/play") {
        playCalls += 1;
        serverState = { ...serverState, active: true, stopped: false, paused: false };
        return { ok: true, status: 200, json: async () => ({ ...serverState }) };
      }
      return { ok: true, status: 200, json: async () => ({ playlists: [], updates: 0, layers: [], axes: [] }) };
    },
  };
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(INLINE_JS + "\n;globalThis.__exports = { state, el };", sandbox);
  await new Promise((r) => setTimeout(r, 30));

  const { state, el } = sandbox.__exports;
  if (el.btnStop !== undefined) {
    throw new Error("Expected no separate el.btnStop element");
  }
  if (el.btnPlayMute.textContent !== "⏹ 停止") {
    throw new Error(`Expected '⏹ 停止' while playing, got '${el.btnPlayMute.textContent}'`);
  }

  // Click unified button while playing -> calls /api/local-player/stop -> '▶ 再生'
  await el.btnPlayMute.trigger("click");
  if (stopCalls !== 1 || state.userStopped !== true || el.btnPlayMute.textContent !== "▶ 再生") {
    throw new Error(`Stop toggle failed: stopCalls=${stopCalls}, userStopped=${state.userStopped}, label='${el.btnPlayMute.textContent}'`);
  }

  // Click unified button while stopped -> calls /api/local-player/play -> '⏹ 停止'
  await el.btnPlayMute.trigger("click");
  if (playCalls !== 1 || state.userStopped !== false || el.btnPlayMute.textContent !== "⏹ 停止") {
    throw new Error(`Play toggle failed: playCalls=${playCalls}, userStopped=${state.userStopped}, label='${el.btnPlayMute.textContent}'`);
  }

  console.log(JSON.stringify({ ok: true }));
  process.exit(0);
}

runAll().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    script = f"const INLINE_JS = {json.dumps(inline_js)};\n{harness}"
    proc = subprocess.run(["node", "-e", script], check=False, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Unified play/stop UI test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert '"ok":true' in proc.stdout.replace(" ", "")


# ---------------------------------------------------------------------------
# 8. Audit P0/P1/P2 Regression Tests
# ---------------------------------------------------------------------------
def test_p0_split_artist_credits_respects_word_boundaries() -> None:
    assert split_artist_credits("Daft Punk") == ["daft punk"]
    assert split_artist_credits("Jabberloop x Soft Lipa") == ["jabberloop", "soft lipa"]
    assert split_artist_credits("Taylor Swift") == ["taylor swift"]
    assert split_artist_credits("Leftfield") == ["leftfield"]
    assert split_artist_credits("Chrystal ft. NOTION") == ["chrystal", "notion"]
    assert split_artist_credits("Disclosure feat. Sam Smith") == ["disclosure", "sam smith"]


def test_p0_official_atv_titles_do_not_false_positive_on_live_or_piano() -> None:
    base_atv = {
        "videoType": "MUSIC_VIDEO_TYPE_ATV",
        "artists": [{"name": "Oasis", "id": "UC_OASIS"}],
        "album": {"name": "Definitely Maybe"},
    }
    assert is_slop_or_unofficial({**base_atv, "title": "Live Forever"}) is False
    assert is_slop_or_unofficial({**base_atv, "title": "Live Your Life"}) is False
    assert is_slop_or_unofficial({**base_atv, "title": "Piano Man"}) is False

    # Actual live recordings / amateur covers still rejected
    assert is_slop_or_unofficial({**base_atv, "title": "Song (Live at Budokan)"}) is True
    assert is_slop_or_unofficial({**base_atv, "title": "Song - Live"}) is True
    assert is_slop_or_unofficial({**base_atv, "title": "Song (Piano Ver.)"}) is True
    assert is_slop_or_unofficial({**base_atv, "title": "歌ってみた"}) is True


def test_p1_mpv_backward_seek_no_false_stall_and_stop_resumes_same_track(tmp_path: Path) -> None:
    mock_ipc = _MiniMockMpvIpc()

    def fake_extract(vid: str) -> CachedAudioStream:
        return CachedAudioStream(
            video_id=vid,
            url=f"https://audio.example.test/{vid}.m4a",
            mime_type="audio/mp4",
        )

    tracks = [
        {"track_id": "t1", "video_id": "SEEK_VID_1", "artist": "Artist 1", "title": "Song 1", "duration_seconds": 180},
        {"track_id": "t2", "video_id": "SEEK_VID_2", "artist": "Artist 2", "title": "Song 2", "duration_seconds": 180},
    ]

    def next_provider(station_id: str, count: int, exclude: set[str]) -> list[dict[str, Any]]:
        _ = (station_id, count)
        return [t for t in tracks if t["video_id"] not in exclude and t["track_id"] not in exclude]

    resolver = AudioStreamResolver(extractor=fake_extract)
    mpv = MpvLocalPlayer(
        audio_resolver=resolver,
        next_tracks_provider=next_provider,
        socket_path=tmp_path / "mpv_seek.sock",
        ipc_connector=lambda _p: mock_ipc.client_sock,
        spawn_process=False,
        stall_timeout_sec=0.20,
        stall_poll_interval_sec=0.04,
    )

    try:
        mpv.play("ukg_bass_bounce", track=tracks[0])
        assert len(mock_ipc.wait_for_loadfiles(1, timeout=1.5)) == 1

        # Simulate playing at 60s, then backward seek to 10s, then advancing 10s -> 25s
        mpv._handle_ipc_message({"event": "property-change", "name": "time-pos", "data": 60.0})
        mpv.seek(10.0)
        for pos in (12.0, 15.0, 19.0, 22.0, 25.0):
            time.sleep(0.06)
            mpv._handle_ipc_message({"event": "property-change", "name": "time-pos", "data": pos})

        # Total elapsed > 0.30s (> stall_timeout_sec=0.20s), yet NO false reload/skip occurred!
        loads_after_seek = mock_ipc.wait_for_loadfiles(1, timeout=0.2)
        assert len(loads_after_seek) == 1

        # stop() -> play(same_station) must resume the SAME track (SEEK_VID_1), not skip to SEEK_VID_2
        mpv.stop()
        st_resumed = mpv.play("ukg_bass_bounce")
        loads_after_resume = mock_ipc.wait_for_loadfiles(2, timeout=1.5)
        assert len(loads_after_resume) == 2
        assert "SEEK_VID_1.m4a" in loads_after_resume[1][1]
        assert st_resumed["track"]["video_id"] == "SEEK_VID_1"
    finally:
        mpv.shutdown()
        mock_ipc.close()


def test_p1_cumulative_db_seed_cap_prevents_overfill_across_repeated_digs(tmp_path: Path) -> None:
    db = RadioDatabase(tmp_path / "radio.db")
    # Pre-populate DB with 5 unheard tracks from SeedAlpha (already at 25% cap of target_pool_size=20)
    for i in range(5):
        db.upsert_track(
            "ukg_bass_bounce",
            TrackEntity.build(
                artist=f"PreAlpha Artist {i}",
                title=f"PreAlpha Song {i}",
                video_id=f"PRE_ALPHA_{i}",
                view_count=100_000,
                seed_artist="SeedAlpha",
            ),
        )
    # Also 1 unheard track from SeedBeta so pool is multi-seed
    db.upsert_track(
        "ukg_bass_bounce",
        TrackEntity.build(
            artist="PreBeta Artist 0",
            title="PreBeta Song 0",
            video_id="PRE_BETA_0",
            view_count=100_000,
            seed_artist="SeedBeta",
        ),
    )

    counts = db.count_unheard_by_seed("ukg_bass_bounce", 500_000_000)
    assert counts["artist:seedalpha"] == 5
    assert counts["artist:seedbeta"] == 1

    class FakeYTRedig:
        def search(self, query: str, filter: str = "songs", limit: int = 8):
            _ = (filter, limit)
            if "seedalpha" in query.lower():
                return [
                    {
                        "videoId": "SEED_A_VID",
                        "title": "Anchor A",
                        "artists": [{"name": "SeedAlpha", "id": "UC_SA"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "resultType": "song",
                        "duration": "3:00",
                        "views": "1M",
                    }
                ]
            if "seedbeta" in query.lower():
                return [
                    {
                        "videoId": "SEED_B_VID",
                        "title": "Anchor B",
                        "artists": [{"name": "SeedBeta", "id": "UC_SB"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "resultType": "song",
                        "duration": "3:00",
                        "views": "1M",
                    }
                ]
            return []

        def get_watch_playlist(self, videoId: str, radio: bool = True, limit: int = 25):
            _ = (radio, limit)
            if videoId == "SEED_A_VID":
                return {
                    "tracks": [
                        {
                            "videoId": f"NEW_ALPHA_{i}",
                            "title": f"New Alpha {i}",
                            "artists": [{"name": f"NewAlphaArtist {i}", "id": f"UC_NA{i}"}],
                            "videoType": "MUSIC_VIDEO_TYPE_ATV",
                            "length": "3:00",
                            "views": "200K",
                        }
                        for i in range(4)
                    ]
                }
            return {
                "tracks": [
                    {
                        "videoId": "NEW_BETA_1",
                        "title": "New Beta 1",
                        "artists": [{"name": "NewBetaArtist 1", "id": "UC_NB1"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "3:00",
                        "views": "200K",
                    }
                ]
            }

        def get_artist(self, browseId: str):
            _ = browseId
            return {}

    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter(client=FakeYTRedig()))
    st = StationConfig(
        station_id="ukg_bass_bounce",
        name="跳ねUKG ＆ ベース",
        seed_tags=["uk garage"],
        seed_artists=["SeedAlpha", "SeedBeta"],
        spotify_anchor_seeds=["SeedAlpha - Anchor A", "SeedBeta - Anchor B"],
        region_policy="western_only",
    )
    res = digger.dig_station(st, target_pool_size=20)
    assert res["skipped_seed_cap"] == 4
    assert res["added"] == 1

    final_counts = db.count_unheard_by_seed("ukg_bass_bounce", 500_000_000)
    assert final_counts["artist:seedalpha"] == 5
    assert final_counts["artist:seedbeta"] == 2


# ---------------------------------------------------------------------------
# 9. Western-Only Drift, Seed Diversification, Low-View & Unverified-MIR Guards
# ---------------------------------------------------------------------------
def test_us_hiphop_seed_plan_diversifies_primary_artists(tmp_path: Path) -> None:
    stations = {s.station_id: s for s in default_theory_stations()}
    us_station = stations["us_hiphop_bouncy"]
    db = RadioDatabase(tmp_path / "radio.db")
    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter(client=object()))  # type: ignore[arg-type]

    plan = digger._build_station_seed_plan(us_station, max_seeds=6)
    assert len(plan) == 6
    primaries = [split_artist_credits(row[0])[0] for row in plan]
    # Must NOT be monopolized by bbno$ — all 6 primary artists should be distinct
    assert len(set(primaries)) >= 5
    assert "bbno" in primaries
    assert "kyle" in primaries
    assert "macklemore" in primaries


def test_reject_japanese_context_blocks_romanized_jp_idol_and_low_view_ugc() -> None:
    class FakeYTJpContext:
        def get_watch_playlist(self, videoId: str, radio: bool = True, limit: int = 25):
            _ = (videoId, radio, limit)
            return {
                "tracks": [
                    {
                        "videoId": "VID_UGC_LOW",
                        "title": "ANKI WITH ME",
                        "artists": [{"name": "MORE STAR", "id": "UC_MORE_STAR"}],
                        "videoType": "MUSIC_VIDEO_TYPE_UGC",
                        "length": "3:10",
                        "views": "22K",
                    },
                    {
                        "videoId": "VID_JP_ALBUM",
                        "title": "ENGLISH TITLE",
                        "artists": [{"name": "IDOL GROUP", "id": "UC_IDOL"}],
                        "album": {"name": "ファーストアルバム"},
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "3:15",
                        "views": "500K",
                    },
                    {
                        "videoId": "VID_WEST_OK",
                        "title": "Real Bounce Cut",
                        "artists": [{"name": "Yung Gravy", "id": "UC_YG"}],
                        "album": {"name": "Marvelous"},
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "2:55",
                        "views": "800K",
                    },
                ]
            }

        def get_artist(self, browseId: str):
            if browseId == "UC_SEED_US":
                return {
                    "related": {
                        "results": [
                            {"browseId": "UC_MORE_STAR", "title": "MORE STAR"},
                            {"browseId": "UC_REAL_US", "title": "Duckwrth"},
                        ]
                    }
                }
            if browseId == "UC_MORE_STAR":
                return {
                    "name": "MORE STAR",
                    "description": "東京を拠点に活動する日本のアイドルグループ",
                    "songs": {
                        "results": [
                            {
                                "videoId": "VID_IDOL_ENG",
                                "title": "ANKI WITH ME",
                                "artists": [{"name": "MORE STAR", "id": "UC_MORE_STAR"}],
                                "videoType": "MUSIC_VIDEO_TYPE_ATV",
                                "duration": "3:05",
                                "views": "22K",
                            },
                            {
                                "videoId": "VID_IDOL_JP",
                                "title": "キラメキ☆スター",
                                "artists": [{"name": "MORE STAR", "id": "UC_MORE_STAR"}],
                                "videoType": "MUSIC_VIDEO_TYPE_ATV",
                                "duration": "3:20",
                                "views": "15K",
                            },
                        ]
                    },
                }
            if browseId == "UC_REAL_US":
                return {
                    "name": "Duckwrth",
                    "description": "Los Angeles rapper and singer.",
                    "songs": {
                        "results": [
                            {
                                "videoId": "VID_DUCK_1",
                                "title": "Michuul",
                                "artists": [{"name": "Duckwrth", "id": "UC_REAL_US"}],
                                "videoType": "MUSIC_VIDEO_TYPE_ATV",
                                "duration": "3:12",
                                "views": "2.1M",
                            }
                        ]
                    },
                }
            return {}

    adapter = YouTubeMusicAdapter(client=FakeYTJpContext())
    related = adapter.get_related_tracks("SEED_1", limit=12, reject_japanese_context=True)
    rel_vids = {t.video_id for t in related}
    assert "VID_UGC_LOW" not in rel_vids
    assert "VID_JP_ALBUM" not in rel_vids
    assert "VID_WEST_OK" in rel_vids

    deep = adapter.get_artist_related_deep_cuts("UC_SEED_US", reject_japanese_context=True)
    deep_vids = {t.video_id for t in deep}
    assert "VID_IDOL_ENG" not in deep_vids
    assert "VID_IDOL_JP" not in deep_vids
    assert "VID_DUCK_1" in deep_vids


def test_western_only_dig_station_cuts_single_seed_low_views_but_keeps_cooc_and_high_views(tmp_path: Path) -> None:
    class FakeYTLowViews:
        def search(self, query: str, filter: str = "songs", limit: int = 8):
            _ = (filter, limit)
            if "bbno" in query.lower():
                return [
                    {
                        "videoId": "SEED_BBNO",
                        "title": "edamame",
                        "artists": [{"name": "bbno$", "id": "UC_BBNO"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "resultType": "song",
                        "duration": "2:15",
                        "views": "50M",
                    }
                ]
            if "kyle" in query.lower():
                return [
                    {
                        "videoId": "SEED_KYLE",
                        "title": "iSpy",
                        "artists": [{"name": "KYLE", "id": "UC_KYLE"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "resultType": "song",
                        "duration": "4:12",
                        "views": "100M",
                    }
                ]
            return []

        def get_watch_playlist(self, videoId: str, radio: bool = True, limit: int = 25):
            _ = (radio, limit)
            cooc_gem = {
                "videoId": "VID_COOC_LOWV",
                "title": "True Cult Gem",
                "artists": [{"name": "Cult Artist", "id": "UC_CULT"}],
                "videoType": "MUSIC_VIDEO_TYPE_ATV",
                "length": "3:00",
                "views": "25K",
            }
            if videoId == "SEED_BBNO":
                return {
                    "tracks": [
                        cooc_gem,
                        {
                            "videoId": "VID_SINGLE_22K",
                            "title": "Minor Single Track",
                            "artists": [{"name": "Unknown Garage Act", "id": "UC_UGA"}],
                            "videoType": "MUSIC_VIDEO_TYPE_ATV",
                            "length": "3:00",
                            "views": "22K",
                        },
                        {
                            "videoId": "VID_SINGLE_200K",
                            "title": "Legit Single Cut",
                            "artists": [{"name": "Amine", "id": "UC_AMINE"}],
                            "videoType": "MUSIC_VIDEO_TYPE_ATV",
                            "length": "3:10",
                            "views": "200K",
                        },
                    ]
                }
            return {"tracks": [cooc_gem]}

        def get_artist(self, browseId: str):
            _ = browseId
            return {}

    db = RadioDatabase(tmp_path / "radio.db")
    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter(client=FakeYTLowViews()))
    st = StationConfig(
        station_id="us_hiphop_bouncy",
        name="US バウンス",
        seed_tags=["hip hop"],
        seed_artists=["bbno$", "KYLE"],
        spotify_anchor_seeds=["bbno$ - edamame", "KYLE - iSpy"],
        region_policy="western_only",
        max_popularity_views=500_000_000,
    )
    res = digger.dig_station(st, target_pool_size=20)
    assert res["skipped_low_views"] == 1

    eligible = db.get_eligible_candidates("us_hiphop_bouncy", 500_000_000)
    vids = {t.video_id for t in eligible}
    assert "VID_SINGLE_22K" not in vids
    assert "VID_COOC_LOWV" in vids
    assert "VID_SINGLE_200K" in vids


def test_bandit_penalizes_unverified_mir_low_view_candidate_below_measured_track(tmp_path: Path) -> None:
    st = StationConfig(
        station_id="us_hiphop_bouncy",
        name="US バウンス",
        seed_tags=["hip hop", "bouncy rap"],
        seed_artists=["bbno$", "KYLE"],
        region_policy="western_only",
    )
    bandit = ContextualBanditRecommender(
        station_id="us_hiphop_bouncy",
        seed_tags=st.seed_tags,
        model_path=tmp_path / "bandit_unverified.pkl",
        station_config=st,
    )

    measured_track = TrackEntity.build(
        artist="Verified Rapper",
        title="Measured Groove",
        tags=["hip hop"],
        view_count=1_200_000,
        video_id="VID_MEASURED",
        seed_artist="KYLE",
        deezer_id=123456,
        deezer_bpm=112.0,
        mir_vector=[0.52, 0.78, 0.76, 0.78, 0.44, 0.48, 0.46, 0.46, 0.44, 0.28, 0.78, 0.62, 0.65, 0.80, 0.90, 0.55],
    )
    unverified_minor = TrackEntity.build(
        artist="MORE STAR",
        title="ANKI WITH ME",
        tags=["hip hop"],
        view_count=22_000,
        video_id="VID_UNVERIFIED_22K",
        seed_artist="bbno$",
        cooccurrence_count=1,
    )

    ranked = bandit.rank_candidates(
        [unverified_minor, measured_track],
        seen_artists=set(),
        limit=2,
    )
    assert ranked[0].track.video_id == "VID_MEASURED"
    assert ranked[0].score > ranked[1].score + 0.25


def test_western_only_excludes_romanized_jp_chotokkyu_via_channel_description_and_db_purge(tmp_path: Path) -> None:
    """Romanized JP tracks (e.g. Chotokkyu - The End For Beginning) with JP channel/description are blocked & purged."""
    from src.adapters.youtube import has_japanese_metadata

    assert (
        has_japanese_metadata(
            title="The End For Beginning (Re-ver.)",
            artist="Chotokkyu",
            channel="超特急 Official",
        )
        is True
    )
    assert (
        has_japanese_metadata(
            title="The End For Beginning (Re-ver.)",
            artist="Chotokkyu",
            description="超特急 ニューシングル配信中",
        )
        is True
    )
    assert (
        has_japanese_metadata(
            title="Feel So Close",
            artist="Calvin Harris",
            channel="CalvinHarrisVEVO",
            description="Official Music Video by Calvin Harris.",
        )
        is False
    )

    class FakeYTChotokkyu:
        def get_watch_playlist(self, videoId: str, radio: bool = True, limit: int = 25):
            _ = (videoId, radio, limit)
            return {
                "tracks": [
                    {
                        "videoId": "VID_CHOTOKKYU_CH",
                        "title": "The End For Beginning (Re-ver.)",
                        "artists": [{"name": "Chotokkyu", "id": "UC_CTK"}],
                        "channel": "超特急 Official",
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "3:45",
                        "views": "500K",
                    },
                    {
                        "videoId": "VID_CHOTOKKYU_DESC",
                        "title": "My Buddy",
                        "artists": [{"name": "RomanizedGroup", "id": "UC_RG"}],
                        "description": "メインダンサー＆バックボーカルグループ超特急",
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "3:30",
                        "views": "400K",
                    },
                    {
                        "videoId": "VID_PURE_WEST",
                        "title": "Feel So Close",
                        "artists": [{"name": "Calvin Harris", "id": "UC_CH"}],
                        "channel": "CalvinHarrisVEVO",
                        "description": "Official audio.",
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "3:26",
                        "views": "5M",
                    },
                ]
            }

    adapter = YouTubeMusicAdapter(client=FakeYTChotokkyu())
    tracks = adapter.get_related_tracks("SEED_EDM", limit=12, reject_japanese_context=True)
    vids = {t.video_id for t in tracks}
    assert "VID_CHOTOKKYU_CH" not in vids
    assert "VID_CHOTOKKYU_DESC" not in vids
    assert "VID_PURE_WEST" in vids

    # Existing DB cleanup purges unheard Chotokkyu / Japanese-tagged tracks from western_only station
    db = RadioDatabase(tmp_path / "radio.db")
    db.upsert_track(
        "edm_dance_party",
        TrackEntity.build(
            artist="Chotokkyu",
            title="The End For Beginning (Re-ver.)",
            video_id="DB_CTK_1",
            view_count=300_000,
        ),
    )
    db.upsert_track(
        "edm_dance_party",
        TrackEntity.build(
            artist="UnknownRomanized",
            title="English Title",
            tags=["超特急"],
            video_id="DB_JP_TAG_1",
            view_count=300_000,
        ),
    )
    db.upsert_track(
        "edm_dance_party",
        TrackEntity.build(
            artist="Alesso",
            title="Heroes",
            video_id="DB_WEST_1",
            view_count=5_000_000,
        ),
    )
    purged = db.purge_japanese_unheard_for_station("edm_dance_party")
    assert purged == 2
    remaining_vids = {t.video_id for t in db.get_eligible_candidates("edm_dance_party", 500_000_000)}
    assert remaining_vids == {"DB_WEST_1"}


# ---------------------------------------------------------------------------
# 10. 10-Station Expansion: old_school_hiphop & lofi_jazz_sampling
# ---------------------------------------------------------------------------
def test_10_stations_routing_and_history_import_for_old_school_and_lofi(tmp_path: Path) -> None:
    # 1. Classification routing
    assert classify_entry_to_station("The Pharcyde", "Oh Shit") == "old_school_hiphop"
    assert classify_entry_to_station("The Pharcyde", "Drop") == "old_school_hiphop"
    assert classify_entry_to_station("Mobb Deep", "Shook Ones, Pt. II") == "old_school_hiphop"
    assert classify_entry_to_station("2Pac", "Changes") == "old_school_hiphop"
    assert classify_entry_to_station("A Tribe Called Quest", "Electric Relaxation") == "old_school_hiphop"
    assert classify_entry_to_station("Gang Starr", "Mass Appeal") == "old_school_hiphop"
    assert classify_entry_to_station("Pete Rock & CL Smooth", "T.R.O.Y.") == "old_school_hiphop"

    assert classify_entry_to_station("Nujabes", "Feather") == "lofi_jazz_sampling"
    assert classify_entry_to_station("Nujabes", "Luv(sic) pt.2") == "lofi_jazz_sampling"
    assert classify_entry_to_station("Uyama Hiroto", "Vision Eyes") == "lofi_jazz_sampling"
    assert classify_entry_to_station("J Dilla", "So Far to Go") == "lofi_jazz_sampling"
    assert classify_entry_to_station("Haruka Nakamura", "Lamp") == "lofi_jazz_sampling"
    assert classify_entry_to_station("GREEN ASSASSIN DOLLAR", "Be Alright") == "lofi_jazz_sampling"
    assert classify_entry_to_station("Elisa", "Eppure Sentire") == "lofi_jazz_sampling"
    assert classify_entry_to_station("Mac Ayres", "Easy") == "lofi_jazz_sampling"
    assert classify_entry_to_station("PinkPantheress", "Mosquito") == "lofi_jazz_sampling"
    assert classify_entry_to_station("Unknown Artist", "舐達麻 サンプリング元 メロウソウル") == "lofi_jazz_sampling"

    # Existing stations remain intact
    assert classify_entry_to_station("bbno$", "edamame") == "us_hiphop_bouncy"
    assert classify_entry_to_station("BAD HOP", "Hood Gospel") == "japan_hiphop_street"
    assert classify_entry_to_station("Avicii", "Levels") == "edm_dance_party"
    assert classify_entry_to_station("Chrystal & NOTION", "The Days") == "ukg_bass_bounce"

    # 2. Takeout watch history populates weighted_seeds for both new stations
    takeout_file = tmp_path / "watch-history.json"
    takeout_file.write_text(
        json.dumps(
            [
                {
                    "header": "YouTube Music",
                    "title": "Watched Oh Shit",
                    "titleUrl": "https://music.youtube.com/watch?v=PHARCYDE_1",
                    "subtitles": [{"name": "The Pharcyde - Topic"}],
                    "time": "2026-11-25T10:00:00Z",
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Shook Ones, Pt. II",
                    "titleUrl": "https://music.youtube.com/watch?v=MOBB_1",
                    "subtitles": [{"name": "Mobb Deep - Topic"}],
                    "time": "2026-11-25T11:00:00Z",
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Feather",
                    "titleUrl": "https://music.youtube.com/watch?v=NUJABES_1",
                    "subtitles": [{"name": "Nujabes - Topic"}],
                    "time": "2026-11-26T10:00:00Z",
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Easy",
                    "titleUrl": "https://music.youtube.com/watch?v=MACAYRES_1",
                    "subtitles": [{"name": "Mac Ayres - Topic"}],
                    "time": "2026-11-26T11:00:00Z",
                },
            ]
        ),
        encoding="utf-8",
    )
    out_yaml = tmp_path / "stations_10.yaml"
    summary = generate_stations_yaml(
        output_path=out_yaml,
        takeout_path=takeout_file,
        num_stations=10,
        offline=True,
    )
    assert summary["station_count"] == 10
    from src.models import load_stations_yaml

    loaded = {s.station_id: s for s in load_stations_yaml(out_yaml)}
    old_school_ws = {item["artist"] for item in loaded["old_school_hiphop"].weighted_seeds}
    lofi_ws = {item["artist"] for item in loaded["lofi_jazz_sampling"].weighted_seeds}
    assert "The Pharcyde" in old_school_ws
    assert "Mobb Deep" in old_school_ws
    assert "Nujabes" in lofi_ws
    assert "Mac Ayres" in lofi_ws


def test_new_2_stations_have_differentiated_theory_vectors_and_mir_priors() -> None:
    import numpy as np

    from src.recommender.calibrate_profile import default_station_profile_vectors

    by_id = {s.station_id: s for s in default_theory_stations()}
    us = by_id["us_hiphop_bouncy"]
    jp = by_id["japan_hiphop_street"]
    old_s = by_id["old_school_hiphop"]
    lofi = by_id["lofi_jazz_sampling"]

    # Theory vector differentiation
    assert old_s.target_theory_vector["T2"] > us.target_theory_vector["T2"]
    assert old_s.target_theory_vector["T1"] > us.target_theory_vector["T1"]
    assert old_s.target_theory_vector["T2"] > jp.target_theory_vector["T2"]
    assert old_s.bpm_zones == ["86-98"]
    assert old_s.region_policy == "western_only"

    assert lofi.target_theory_vector["T1"] >= 0.95
    assert lofi.target_theory_vector["T3"] > us.target_theory_vector["T3"]
    assert lofi.target_theory_vector["T5"] < old_s.target_theory_vector["T5"]
    assert lofi.bpm_zones == ["72-94"]
    assert lofi.region_policy == "mixed"

    # 16-dim MIR offline priors genuinely differ across all 4 hip-hop/beats stations
    c_us, _ = default_station_profile_vectors("us_hiphop_bouncy")
    c_jp, _ = default_station_profile_vectors("japan_hiphop_street")
    c_old, _ = default_station_profile_vectors("old_school_hiphop")
    c_lofi, _ = default_station_profile_vectors("lofi_jazz_sampling")
    assert not np.allclose(c_old, c_us)
    assert not np.allclose(c_old, c_jp)
    assert not np.allclose(c_lofi, c_old)
    assert not np.allclose(c_lofi, c_us)
    assert c_lofi[5] > c_us[5]  # richer harmony on lofi_jazz_sampling


def test_lofi_jazz_sampling_allows_pure_instrumentals_while_blocking_covers_karaoke_and_1h_mix(
    tmp_path: Path,
) -> None:
    inst_track = {
        "videoType": "MUSIC_VIDEO_TYPE_ATV",
        "title": "Aruarian Dance (Instrumental)",
        "artists": [{"name": "Nujabes", "id": "UC_NUJ"}],
        "album": {"name": "Samurai Champloo"},
    }
    # Standard station rejects (Instrumental), but lofi_jazz_sampling (allow_instrumental=True) allows it
    assert is_slop_or_unofficial(inst_track, allow_instrumental=False) is True
    assert is_slop_or_unofficial(inst_track, allow_instrumental=True) is False

    # Covers, karaoke, type beats, and 1-hour mixes remain strictly rejected even when allow_instrumental=True
    for bad_title in (
        "Feather (歌ってみた)",
        "Feather (弾いてみた)",
        "Feather (Karaoke)",
        "Feather (Cover)",
        "Nujabes Type Beat",
        "1 Hour Lo-Fi Study Mix",
    ):
        bad_item = {
            "videoType": "MUSIC_VIDEO_TYPE_ATV",
            "title": bad_title,
            "artists": [{"name": "Random Uploader", "id": "UC_RND"}],
            "album": {"name": "Single"},
        }
        assert is_slop_or_unofficial(bad_item, allow_instrumental=True) is True, f"Should reject: {bad_title}"

    # End-to-end dig_station for lofi_jazz_sampling keeps pure instrumental & rejects 1h mix / karaoke
    class FakeYTLofi:
        def search(self, query: str, filter: str = "songs", limit: int = 8):
            _ = (filter, limit)
            if "nujabes" in query.lower():
                return [
                    {
                        "videoId": "SEED_NUJ_1",
                        "title": "Feather",
                        "artists": [{"name": "Nujabes", "id": "UC_NUJ"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "resultType": "song",
                        "duration": "2:55",
                        "views": "20M",
                    }
                ]
            return []

        def get_watch_playlist(self, videoId: str, radio: bool = True, limit: int = 25):
            _ = (videoId, radio, limit)
            return {
                "tracks": [
                    {
                        "videoId": "VID_LOFI_INST_OK",
                        "title": "Vision Eyes (Instrumental)",
                        "artists": [{"name": "Uyama Hiroto", "id": "UC_UH"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "4:02",
                        "views": "800K",
                    },
                    {
                        "videoId": "VID_LOFI_KARAOKE",
                        "title": "Feather (Karaoke)",
                        "artists": [{"name": "Karaoke Lab", "id": "UC_KL"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "3:00",
                        "views": "100K",
                    },
                    {
                        "videoId": "VID_LOFI_1H",
                        "title": "Chill Beats Mix",
                        "artists": [{"name": "Study Radio", "id": "UC_SR"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "60:00",
                        "views": "2M",
                    },
                ]
            }

        def get_artist(self, browseId: str):
            _ = browseId
            return {}

    db = RadioDatabase(tmp_path / "radio.db")
    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter(client=FakeYTLofi()))
    st = StationConfig(
        station_id="lofi_jazz_sampling",
        name="チル・Lo-Fi ＆ 元ネタ",
        region_policy="mixed",
        seed_tags=["lo-fi hip hop", "instrumental hip hop"],
        seed_artists=["Nujabes"],
        spotify_anchor_seeds=["Nujabes - Feather"],
    )
    digger.dig_station(st, target_pool_size=10)
    vids = {t.video_id for t in db.get_eligible_candidates("lofi_jazz_sampling", 500_000_000)}
    assert "VID_LOFI_INST_OK" in vids
    assert "VID_LOFI_KARAOKE" not in vids
    assert "VID_LOFI_1H" not in vids


def test_p1_allow_instrumental_syncs_strengthened_slop_filter_and_propagates_to_alt_finder(
    tmp_path: Path,
) -> None:
    # 1. Pure instrumental allowed, while orgel/lullaby/music box/弾き語り/fingerstyle are rejected
    inst_ok = {
        "videoType": "MUSIC_VIDEO_TYPE_ATV",
        "title": "Aruarian Dance (Instrumental)",
        "artists": [{"name": "Nujabes", "id": "UC_NUJ"}],
        "album": {"name": "Samurai Champloo"},
    }
    assert is_slop_or_unofficial(inst_ok, allow_instrumental=True) is False

    for bad_title in (
        "Nujabes オルゴール",
        "Lofi Lullaby",
        "Music Box Ver",
        "Feather 弾き語り",
        "Aruarian Dance Fingerstyle",
        "Nujabes Speed-Up",
    ):
        bad_item = {
            "videoType": "MUSIC_VIDEO_TYPE_ATV",
            "title": bad_title,
            "artists": [{"name": "Cover Channel", "id": "UC_COV"}],
            "album": {"name": "Single"},
        }
        assert is_slop_or_unofficial(bad_item, allow_instrumental=True) is True, f"Should reject: {bad_title}"

    # 2. dig_station for lofi_jazz_sampling propagates allow_instrumental=True into find_embeddable_alternative
    alt_calls: list[dict[str, Any]] = []

    class FakeYTLofiUnembeddable:
        def search(self, query: str, filter: str = "songs", limit: int = 8):
            _ = (filter, limit)
            if "nujabes" in query.lower():
                return [
                    {
                        "videoId": "SEED_NUJ_EMB",
                        "title": "Feather",
                        "artists": [{"name": "Nujabes", "id": "UC_NUJ"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "resultType": "song",
                        "duration": "2:55",
                        "views": "20M",
                    }
                ]
            return []

        def get_watch_playlist(self, videoId: str, radio: bool = True, limit: int = 25):
            _ = (videoId, radio, limit)
            return {
                "tracks": [
                    {
                        "videoId": "VID_UNEMB_INST",
                        "title": "Vision Eyes (Instrumental)",
                        "artists": [{"name": "Uyama Hiroto", "id": "UC_UH"}],
                        "videoType": "MUSIC_VIDEO_TYPE_ATV",
                        "length": "4:02",
                        "views": "800K",
                    }
                ]
            }

        def get_artist(self, browseId: str):
            _ = browseId
            return {}

    def oembed_reject(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(403, text="Forbidden")

    http_client = httpx.Client(transport=httpx.MockTransport(oembed_reject))
    yt_adapter = YouTubeMusicAdapter(
        client=FakeYTLofiUnembeddable(),
        http_client=http_client,
        check_embeddable=True,
    )

    def spy_alt_finder(
        artist: str,
        title: str,
        *,
        exclude_video_ids: set[str] | None = None,
        allow_instrumental: bool = False,
    ) -> tuple[TrackEntity, str] | None:
        alt_calls.append(
            {
                "artist": artist,
                "title": title,
                "exclude_video_ids": exclude_video_ids,
                "allow_instrumental": allow_instrumental,
            }
        )
        return (
            TrackEntity.build(
                artist=artist,
                title=title,
                video_id="VID_ALT_INST_OK",
                view_count=500_000,
                duration_seconds=242,
                source="youtube_music_omv",
            ),
            "omv",
        )

    yt_adapter.find_embeddable_alternative = spy_alt_finder  # type: ignore[method-assign]
    db = RadioDatabase(tmp_path / "radio.db")
    digger = CandidatePoolDigger(db=db, yt_adapter=yt_adapter)
    st = StationConfig(
        station_id="lofi_jazz_sampling",
        name="チル・Lo-Fi ＆ 元ネタ",
        region_policy="mixed",
        seed_tags=["lo-fi hip hop", "instrumental hip hop"],
        seed_artists=["Nujabes"],
        spotify_anchor_seeds=["Nujabes - Feather"],
    )
    try:
        res = digger.dig_station(st, target_pool_size=10)
        assert res["replaced_omv"] == 1
        assert len(alt_calls) == 1
        assert alt_calls[0]["allow_instrumental"] is True
    finally:
        yt_adapter.close()


# ---------------------------------------------------------------------------
# 11. 11-Station Expansion: fast_furious_drive
# ---------------------------------------------------------------------------
def test_11_stations_fast_furious_drive_routing_and_priority_weighting(tmp_path: Path) -> None:
    from src.digger.history_importer import (
        fast_furious_priority_multiplier,
        is_fast_furious_priority_entry,
    )
    from src.models import load_stations_yaml

    # 1. All 6 priority tracks + Hey Ma route cleanly to fast_furious_drive
    priority_cases = [
        ("G-Eazy & Kehlani", "Good Life"),
        ("Teriyaki Boyz", "Tokyo Drift"),
        ("Black Eyed Peas, Ozuna & J. Rey Soul", "Mamacita"),
        ("J Balvin", "Ay Vamos"),
        ("Pitbull", "Oye"),
        ("Pitbull & J Balvin", "Hey Ma"),
        ("Grits", "My Life Be Like (Ooh Aah)"),
    ]
    for art, ttl in priority_cases:
        assert is_fast_furious_priority_entry(art, ttl) is True, f"Expected priority: {art} - {ttl}"
        assert fast_furious_priority_multiplier(art, ttl) == 2.5
        assert classify_entry_to_station(art, ttl) == "fast_furious_drive"

    # 2. Complementary F&F / reggaeton / Latin hip-hop artists route to fast_furious_drive
    for art, ttl in (
        ("Don Omar", "Bandoleros"),
        ("Don Omar", "Danza Kuduro"),
        ("Daddy Yankee", "Con Calma"),
        ("Ozuna", "Baila Baila Baila"),
        ("Maluma", "Felices los 4"),
        ("Bad Bunny", "Dakiti"),
        ("Wiz Khalifa & 2 Chainz", "We Own It"),
        ("Ludacris", "Act a Fool"),
        ("Nicky Jam", "El Perdon"),
        ("Sean Paul", "Temperature"),
        ("Unknown Artist", "ワイスピ 夜の高速ドライブ レゲトン"),
    ):
        assert classify_entry_to_station(art, ttl) == "fast_furious_drive", f"Misrouted: {art} - {ttl}"

    # 3. Existing stations remain cleanly separated
    assert classify_entry_to_station("Black Eyed Peas", "I Gotta Feeling") == "edm_dance_party"
    assert classify_entry_to_station("bbno$", "edamame") == "us_hiphop_bouncy"
    assert classify_entry_to_station("Avicii", "Levels") == "edm_dance_party"

    # 4. Equal play count/recency in Takeout history: priority 6 tracks get higher weighted_seeds weight
    takeout_file = tmp_path / "watch-history.json"
    ts = "2026-12-20T10:00:00Z"
    takeout_file.write_text(
        json.dumps(
            [
                {
                    "header": "YouTube Music",
                    "title": "Watched Bandoleros",
                    "titleUrl": "https://music.youtube.com/watch?v=DON_OMAR_1",
                    "subtitles": [{"name": "Don Omar - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Good Life",
                    "titleUrl": "https://music.youtube.com/watch?v=GEAZY_1",
                    "subtitles": [{"name": "G-Eazy & Kehlani - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Tokyo Drift",
                    "titleUrl": "https://music.youtube.com/watch?v=TERIYAKI_1",
                    "subtitles": [{"name": "Teriyaki Boyz - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Mamacita",
                    "titleUrl": "https://music.youtube.com/watch?v=BEP_MAMACITA_1",
                    "subtitles": [{"name": "Black Eyed Peas, Ozuna & J. Rey Soul - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Ay Vamos",
                    "titleUrl": "https://music.youtube.com/watch?v=JBALVIN_1",
                    "subtitles": [{"name": "J Balvin - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Oye",
                    "titleUrl": "https://music.youtube.com/watch?v=PITBULL_1",
                    "subtitles": [{"name": "Pitbull - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched My Life Be Like (Ooh Aah)",
                    "titleUrl": "https://music.youtube.com/watch?v=GRITS_1",
                    "subtitles": [{"name": "Grits - Topic"}],
                    "time": ts,
                },
            ]
        ),
        encoding="utf-8",
    )
    out_yaml = tmp_path / "stations_11.yaml"
    summary = generate_stations_yaml(
        output_path=out_yaml,
        takeout_path=takeout_file,
        num_stations=11,
        offline=True,
    )
    assert summary["station_count"] == 11
    assert "fast_furious_drive" in summary["station_ids"]
    loaded = {s.station_id: s for s in load_stations_yaml(out_yaml)}
    ff_ws = {item["artist"]: item["weight"] for item in loaded["fast_furious_drive"].weighted_seeds}
    assert "Don Omar" in ff_ws
    for prio_art in (
        "G-Eazy & Kehlani",
        "Teriyaki Boyz",
        "Black Eyed Peas, Ozuna & J. Rey Soul",
        "J Balvin",
        "Pitbull",
        "Grits",
    ):
        assert prio_art in ff_ws
        assert ff_ws[prio_art] > ff_ws["Don Omar"]
        assert ff_ws[prio_art] == 1.0


def test_fast_furious_drive_dna_mir_calibration_and_stoppers(tmp_path: Path) -> None:
    import numpy as np

    from src.recommender.audio_mir import AudioMIRExtractor
    from src.recommender.calibrate_profile import (
        calibrate_all_stations,
        default_station_profile_vectors,
    )

    by_id = {s.station_id: s for s in default_theory_stations()}
    ff = by_id["fast_furious_drive"]
    us = by_id["us_hiphop_bouncy"]
    edm = by_id["edm_dance_party"]

    # 1. Theory DNA vector emphasizes T2 (tresillo/dembow bounce) and T5 (pulse & hook), suppresses T1
    assert ff.name == "ワイスピ・ドライブ"
    assert ff.region_policy == "mixed"
    assert ff.bpm_zones == ["90-108"]
    assert ff.target_theory_vector == {
        "T1": 0.64,
        "T2": 0.97,
        "T3": 0.78,
        "T4": 0.88,
        "T5": 0.96,
    }
    assert ff.target_theory_vector["T2"] > us.target_theory_vector["T2"]
    assert ff.target_theory_vector["T2"] > edm.target_theory_vector["T2"]
    assert ff.target_theory_vector["T5"] > us.target_theory_vector["T5"]

    # 2. 16-dim MIR offline prior & 4-layer axis weights (Rhythm 1.4x > Timbre 1.25x > Harmony 0.95x > Cult 0.9x)
    c_ff, w_ff = default_station_profile_vectors("fast_furious_drive")
    c_us, _ = default_station_profile_vectors("us_hiphop_bouncy")
    assert not np.allclose(c_ff, c_us)
    assert c_ff[1] >= 0.85  # a2_beat_clarity
    assert c_ff[2] >= 0.90  # a3_syncopation_index
    assert c_ff[3] >= 0.85  # a4_sub_bass_drive
    assert c_ff[10] >= 0.85  # c3_loudness_dynamic_punch
    assert w_ff[2] > w_ff[0]  # syncopation emphasized over raw BPM
    assert abs(float(np.mean(w_ff)) - 1.0) < 1e-6
    mean_a = float(np.mean(w_ff[0:4]))
    mean_b = float(np.mean(w_ff[4:8]))
    mean_c = float(np.mean(w_ff[8:12]))
    mean_d = float(np.mean(w_ff[12:16]))
    assert mean_a > mean_c > mean_b > mean_d

    # 3. Calibration gives priority 6 tracks higher weight than non-priority anchors
    db = RadioDatabase(tmp_path / "radio.db")

    class StubFFMIR(AudioMIRExtractor):
        def extract_16d_vector(self, track, **kwargs):
            low = f"{track.artist} {track.title}".lower()
            is_prio = any(
                k in low for k in ("good life", "tokyo drift", "mamacita", "ay vamos", "oye", "my life be like")
            )
            vec = np.full(16, 0.9 if is_prio else 0.2, dtype=np.float64)
            return vec, 100.0, "mir_pcm"

    calibrate_all_stations(
        db,
        stations=[ff],
        takeout_records=[],
        mir_extractor=StubFFMIR(db=db),
        allow_network=False,
    )
    prof = db.get_station_profile("fast_furious_drive")
    assert prof is not None
    # With 6 priority tracks weighted 2.5x each (15.0) vs 11 others (<=1.35x), centroid > 0.55
    assert float(prof["centroid"][0]) > 0.55

    # 4. Combined-credit splitting, 2-pass seed diversification, and strict cover filter
    assert split_artist_credits("Black Eyed Peas, Ozuna & J. Rey Soul") == [
        "black eyed peas",
        "ozuna",
        "j rey soul",
    ]
    assert split_artist_credits("G-Eazy & Kehlani") == ["g eazy", "kehlani"]
    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter())
    plan = digger._build_station_seed_plan(ff, max_seeds=6)
    primary_artists = [split_artist_credits(row[0])[0] for row in plan]
    assert len(set(primary_artists)) == 6
    assert "teriyaki boyz" in primary_artists

    karaoke_item = {
        "videoType": "MUSIC_VIDEO_TYPE_ATV",
        "title": "Tokyo Drift (Karaoke)",
        "artists": [{"name": "Teriyaki Boyz", "id": "UC_TB"}],
        "album": {"name": "Fast & Furious"},
    }
    cover_item = {
        "videoType": "MUSIC_VIDEO_TYPE_ATV",
        "title": "Good Life (歌ってみた)",
        "artists": [{"name": "Unknown Cover", "id": "UC_COV"}],
        "album": {"name": "Cover"},
    }
    assert is_slop_or_unofficial(karaoke_item) is True
    assert is_slop_or_unofficial(cover_item) is True

    # 5. Config YAML and FastAPI /stations & /api/stations return all 11 stations
    from fastapi.testclient import TestClient

    from src.models import load_stations_yaml
    from src.radio_server import create_app

    yaml_stations = load_stations_yaml(PROJECT_ROOT / "config" / "stations.yaml")
    assert len(yaml_stations) == 12
    assert any(s.station_id == "fast_furious_drive" for s in yaml_stations)
    assert any(s.station_id == "modern_country_crossover" for s in yaml_stations)

    app = create_app(
        db_path=tmp_path / "api.db",
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models",
        auto_dig=False,
    )
    client = TestClient(app)
    for ep in ("/stations", "/api/stations"):
        resp = client.get(ep)
        assert resp.status_code == 200
        ids = [s["station_id"] for s in resp.json()["stations"]]
        assert len(ids) == 12
        assert "fast_furious_drive" in ids
        assert "modern_country_crossover" in ids


def test_fast_furious_drive_bpm_sweetspot_negative_styles_and_50_50_balance(tmp_path: Path) -> None:
    from src.recommender.bandit import (
        FAST_FURIOUS_NEGATIVE_STYLE_RE,
        classify_fast_furious_style,
        score_fast_furious_bpm,
    )

    # 1. BPM sweet spot (90-108 peak, <=116 tolerance, >120 & <82 penalized)
    assert score_fast_furious_bpm(98.0) > score_fast_furious_bpm(112.0) > 0
    assert score_fast_furious_bpm(125.0) < 0
    assert score_fast_furious_bpm(75.0) < 0

    by_id = {s.station_id: s for s in default_theory_stations()}
    ff = by_id["fast_furious_drive"]
    db = RadioDatabase(tmp_path / "ff_tune.db")
    bandit = ContextualBanditRecommender(
        station_id="fast_furious_drive",
        seed_tags=ff.seed_tags,
        model_path=tmp_path / "b_ff.pkl",
        station_config=ff,
        db=db,
    )

    common_mir = [0.33, 0.88, 0.93, 0.87, 0.48, 0.50, 0.52, 0.46, 0.54, 0.28, 0.88, 0.68, 0.70, 0.84, 0.90, 0.66]
    t_sweet = TrackEntity.build(
        artist="Street Driver A",
        title="Night Highway Bounce",
        tags=["street drive hip hop"],
        view_count=2_000_000,
        video_id="FF_BPM_98",
        source="watch_playlist",
        seed_artist="G-Eazy & Kehlani",
        cooccurrence_count=2,
        deezer_id=101,
        deezer_bpm=98.0,
        mir_vector=common_mir,
    )
    t_edm = TrackEntity.build(
        artist="Club Runner B",
        title="Festival Speed 125",
        tags=["street drive hip hop"],
        view_count=2_000_000,
        video_id="FF_BPM_125",
        source="watch_playlist",
        seed_artist="Teriyaki Boyz",
        cooccurrence_count=2,
        deezer_id=102,
        deezer_bpm=125.0,
        mir_vector=common_mir,
    )
    t_lofi = TrackEntity.build(
        artist="Sleepy Beat C",
        title="Slow Rain 75",
        tags=["street drive hip hop"],
        view_count=2_000_000,
        video_id="FF_BPM_75",
        source="watch_playlist",
        seed_artist="Grits",
        cooccurrence_count=2,
        deezer_id=103,
        deezer_bpm=75.0,
        mir_vector=common_mir,
    )
    t_salsa = TrackEntity.build(
        artist="Tropical Band D",
        title="Fiesta Salsa Night",
        tags=["salsa", "latin"],
        view_count=2_000_000,
        video_id="FF_NEG_SALSA",
        source="watch_playlist",
        seed_artist="Don Omar",
        cooccurrence_count=2,
        deezer_id=104,
        deezer_bpm=98.0,
        mir_vector=common_mir,
    )
    t_oldies = TrackEntity.build(
        artist="Cruiser E",
        title="Chicano Oldies Mix",
        tags=["chicano oldies"],
        view_count=2_000_000,
        video_id="FF_NEG_OLDIES",
        source="watch_playlist",
        seed_artist="Pitbull",
        cooccurrence_count=2,
        deezer_id=105,
        deezer_bpm=98.0,
        mir_vector=common_mir,
    )
    t_drill = TrackEntity.build(
        artist="Dark Drill F",
        title="Midnight Drill",
        tags=["drill"],
        view_count=2_000_000,
        video_id="FF_NEG_DRILL",
        source="watch_playlist",
        seed_artist="Wiz Khalifa",
        cooccurrence_count=2,
        deezer_id=106,
        deezer_bpm=98.0,
        mir_vector=common_mir,
    )

    for neg_kw in ("salsa", "merengue", "bachata", "cumbia", "mariachi", "oldies", "chicano oldies", "hardstyle", "drill"):
        assert FAST_FURIOUS_NEGATIVE_STYLE_RE.search(neg_kw) is not None

    ranked = bandit.rank_candidates(
        [t_salsa, t_oldies, t_drill, t_edm, t_lofi, t_sweet],
        seen_artists=set(),
        max_popularity_views=500_000_000,
        limit=6,
    )
    scores_by_vid = {r.track.video_id: r.score for r in ranked}
    assert scores_by_vid["FF_BPM_98"] > scores_by_vid["FF_BPM_125"]
    assert scores_by_vid["FF_BPM_98"] > scores_by_vid["FF_BPM_75"]
    assert scores_by_vid["FF_BPM_98"] > scores_by_vid["FF_NEG_SALSA"] + 0.30
    assert scores_by_vid["FF_BPM_98"] > scores_by_vid["FF_NEG_OLDIES"] + 0.30
    assert scores_by_vid["FF_BPM_98"] > scores_by_vid["FF_NEG_DRILL"] + 0.30

    # 2. Seed plan interleaves English street & cool Latin 5:5 even if history weighted_seeds skew Latin
    skewed_ff = StationConfig.from_dict(ff.to_dict())
    skewed_ff.weighted_seeds = [
        {"artist": "Don Omar", "top_title": "Bandoleros", "weight": 1.0},
        {"artist": "Ozuna", "top_title": "Baila Baila Baila", "weight": 0.95},
        {"artist": "Maluma", "top_title": "Felices los 4", "weight": 0.90},
        {"artist": "Daddy Yankee", "top_title": "Con Calma", "weight": 0.85},
    ]
    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter())
    plan = digger._build_station_seed_plan(skewed_ff, max_seeds=6)
    plan_styles = [classify_fast_furious_style(row[0], row[1]) for row in plan]
    assert plan_styles.count("street") == 3
    assert plan_styles.count("latin") == 3

    # 3. Bandit Stage 3 batch keeps ~5:5 balance (3 street / 3 latin) when both styles exist
    mixed_cands = [
        TrackEntity.build(
            artist=f"Latin Star {i}",
            title=f"Reggaeton Night {i}",
            tags=["reggaeton", "dembow"],
            view_count=2_000_000,
            video_id=f"FF_LAT_{i}",
            source="watch_playlist",
            seed_artist=["Ozuna", "J Balvin", "Pitbull", "Don Omar"][i],
            cooccurrence_count=3,
            deezer_id=200 + i,
            deezer_bpm=98.0,
            mir_vector=common_mir,
        )
        for i in range(4)
    ] + [
        TrackEntity.build(
            artist=f"Street MC {i}",
            title=f"Highway Drive {i}",
            tags=["street drive hip hop"],
            view_count=2_000_000,
            video_id=f"FF_STR_{i}",
            source="watch_playlist",
            seed_artist=["G-Eazy & Kehlani", "Teriyaki Boyz", "Grits", "Ludacris"][i],
            cooccurrence_count=2,
            deezer_id=300 + i,
            deezer_bpm=98.0,
            mir_vector=common_mir,
        )
        for i in range(4)
    ]
    balanced_batch = bandit.rank_candidates(
        mixed_cands,
        seen_artists=set(),
        max_popularity_views=500_000_000,
        limit=6,
    )
    batch_styles = [
        classify_fast_furious_style(r.track.artist, r.track.title, r.track.tags, r.track.seed_artist)
        for r in balanced_batch
    ]
    assert batch_styles.count("street") == 3
    assert batch_styles.count("latin") == 3


def test_all_11_stations_cross_dna_differentiation_mir_weights_and_negative_styles(tmp_path: Path) -> None:
    import numpy as np

    from src.recommender.calibrate_profile import (
        _STATION_OFFLINE_AXIS_WEIGHTS,
        default_station_profile_vectors,
    )

    stations = default_theory_stations()
    assert len(stations) == 12
    by_id = {s.station_id: s for s in stations}

    # 1. Every station has explicit non-uniform, mean-1.0 MIR axis weights & negative_style_keywords
    for st in stations:
        assert st.station_id in _STATION_OFFLINE_AXIS_WEIGHTS
        assert st.negative_style_keywords
        _c, w = default_station_profile_vectors(st.station_id)
        assert w.shape == (16,)
        assert abs(float(np.mean(w)) - 1.0) < 1e-6
        assert not np.allclose(w, np.ones(16))

    def _l1(a_id: str, b_id: str) -> float:
        va = by_id[a_id].target_theory_vector
        vb = by_id[b_id].target_theory_vector
        return sum(abs(va[k] - vb[k]) for k in ("T1", "T2", "T3", "T4", "T5"))

    # 2. Adjacent station clusters are clearly separated
    assert _l1("edm_dance_party", "ukg_bass_bounce") >= 0.45
    assert by_id["ukg_bass_bounce"].target_theory_vector["T2"] > by_id["edm_dance_party"].target_theory_vector["T2"]
    assert by_id["edm_dance_party"].target_theory_vector["T4"] > by_id["ukg_bass_bounce"].target_theory_vector["T4"]
    _, w_ukg = default_station_profile_vectors("ukg_bass_bounce")
    _, w_edm = default_station_profile_vectors("edm_dance_party")
    assert float(w_ukg[2]) > float(w_edm[2])  # syncopation emphasized more on UKG

    assert _l1("fast_furious_drive", "old_school_hiphop") >= 0.40
    assert by_id["fast_furious_drive"].target_theory_vector["T4"] > by_id["old_school_hiphop"].target_theory_vector["T4"]
    assert by_id["old_school_hiphop"].target_theory_vector["T1"] > by_id["fast_furious_drive"].target_theory_vector["T1"]

    assert _l1("fast_furious_drive", "us_hiphop_bouncy") >= 0.45
    assert by_id["fast_furious_drive"].target_theory_vector["T4"] > by_id["us_hiphop_bouncy"].target_theory_vector["T4"]

    assert _l1("old_school_hiphop", "us_hiphop_bouncy") >= 0.40
    assert by_id["old_school_hiphop"].target_theory_vector["T1"] > by_id["us_hiphop_bouncy"].target_theory_vector["T1"]

    assert _l1("japan_hiphop_street", "lofi_jazz_sampling") >= 0.55
    assert by_id["lofi_jazz_sampling"].target_theory_vector["T1"] > by_id["japan_hiphop_street"].target_theory_vector["T1"]
    _, w_lofi = default_station_profile_vectors("lofi_jazz_sampling")
    _, w_jp = default_station_profile_vectors("japan_hiphop_street")
    assert float(np.mean(w_lofi[4:8])) > float(np.mean(w_jp[4:8]))  # harmony emphasized more on Lo-Fi

    assert _l1("pes_passion_groove", "parisian_chic_disco") >= 0.35
    assert by_id["parisian_chic_disco"].target_theory_vector["T1"] > by_id["pes_passion_groove"].target_theory_vector["T1"]
    assert by_id["pes_passion_groove"].target_theory_vector["T4"] > by_id["parisian_chic_disco"].target_theory_vector["T4"]

    # 3. Generalized negative-style penalty works across multiple stations
    db = RadioDatabase(tmp_path / "neg_multi.db")
    cases = [
        ("old_school_hiphop", "Boom Bap Classic", ["boom bap"], "Hyperpop Glitch", ["hyperpop", "drill"], 92.0),
        ("lofi_jazz_sampling", "Jazz Hop Sunset", ["jazz hop"], "Hardstyle Rave", ["hardstyle", "dubstep"], 84.0),
        ("ukg_bass_bounce", "Midnight 2-Step", ["2-step", "uk garage"], "Big Room Festival", ["big room", "salsa"], 134.0),
    ]
    for sid, good_title, good_tags, bad_title, bad_tags, bpm in cases:
        st = by_id[sid]
        prior, _ = default_station_profile_vectors(sid)
        bandit = ContextualBanditRecommender(
            station_id=sid,
            seed_tags=st.seed_tags,
            model_path=tmp_path / f"b_{sid}.pkl",
            station_config=st,
            db=db,
        )
        t_good = TrackEntity.build(
            artist="Fit Artist",
            title=good_title,
            tags=good_tags,
            view_count=500_000,
            video_id=f"{sid}_GOOD",
            source="watch_playlist",
            seed_artist="Seed A",
            cooccurrence_count=2,
            deezer_id=901,
            deezer_bpm=bpm,
            mir_vector=prior.tolist(),
        )
        t_bad = TrackEntity.build(
            artist="Fit Artist B",
            title=bad_title,
            tags=bad_tags,
            view_count=500_000,
            video_id=f"{sid}_BAD",
            source="watch_playlist",
            seed_artist="Seed B",
            cooccurrence_count=2,
            deezer_id=902,
            deezer_bpm=bpm,
            mir_vector=prior.tolist(),
        )
        ranked = bandit.rank_candidates([t_bad, t_good], seen_artists=set(), max_popularity_views=500_000_000, limit=2)
        scores = {r.track.video_id: r.score for r in ranked}
        assert scores[f"{sid}_GOOD"] >= scores[f"{sid}_BAD"] + 0.30, (
            f"Expected negative-style penalty >=0.30 on {sid}, got {scores}"
        )

    # 4. Analysis report exists and documents all 11 station IDs
    report_path = PROJECT_ROOT / "docs" / "music_dna_analysis_11stations.md"
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    for st in stations:
        assert st.station_id in report_text


def test_real_device_bad_hard_noise_filters_reject_fitness_vocaloid_vtuber_lyrics_and_idols(tmp_path: Path) -> None:
    from src.models import is_blocked_noise_metadata

    bad_samples = [
        ("Fitness Channel", "CARDIO DANCE FITNESS"),
        ("Creator", "Vocaloid Dubstep"),
        ("Hatsune Miku", "Melt"),
        ("GUMI", "Echo"),
        ("HIMEHINA", "Lia"),
        ("Hatsuboshi Gakuen", "Fighting My Way"),
        ("初星学園", "Campus Mode"),
        ("Some Artist", "《歌詞付き》 夜に駆ける"),
        ("ILLIT", "Magnetic"),
        ("BOYNEXTDOOR", "Earth, Wind & Fire"),
        ("SixTONES", "Imitation Rain"),
        ("Chotokkyu", "The End For Beginning"),
        ("MORE STAR", "ANKI WITH ME"),
        ("Channel", "Amazing Gaming Music Mix"),
        ("Artist", "Breakcore Mix"),
        ("Hololive", "Original Song"),
        ("Nijisanji", "Original Track"),
    ]
    for artist, title in bad_samples:
        assert is_blocked_noise_metadata(artist=artist, title=title) is True, (artist, title)
        item = {
            "videoType": "MUSIC_VIDEO_TYPE_ATV",
            "title": title,
            "artists": [{"name": artist, "id": "UC_TEST"}],
            "album": {"name": "Test Album"},
        }
        assert is_slop_or_unofficial(item, allow_instrumental=False) is True, (artist, title)
        assert is_slop_or_unofficial(item, allow_instrumental=True) is True, (artist, title)

    good_samples = [
        ("Connor Price", "Spinnin"),
        ("Chris Lake", "Turn Off The Lights"),
        ("Vaundy", "踊り子"),
        ("Nujabes", "Feather"),
        ("Fugees", "Ready or Not"),
    ]
    for artist, title in good_samples:
        assert is_blocked_noise_metadata(artist=artist, title=title) is False, (artist, title)
        item = {
            "videoType": "MUSIC_VIDEO_TYPE_ATV",
            "title": title,
            "artists": [{"name": artist, "id": "UC_GOOD"}],
            "album": {"name": "Official Album"},
        }
        assert is_slop_or_unofficial(item, allow_instrumental=False) is False, (artist, title)

    # CandidatePoolDigger._ingest also drops noise tracks even on mixed/japanese_only stations
    class NoiseStubYT(YouTubeMusicAdapter):
        def resolve_track(self, artist: str, title: str, *, isrc: str | None = None):
            from src.models import PlaybackResolution

            return PlaybackResolution(
                platform="youtube_music",
                platform_track_id="SEED_MIXED_1",
                title=title,
                artist=artist,
                artist_browse_id=None,
            )

        def get_related_tracks(self, platform_track_id: str, **kwargs):
            return [
                TrackEntity.build(artist="ILLIT", title="Magnetic", view_count=500_000, video_id="N1", source="watch_playlist"),
                TrackEntity.build(artist="HIMEHINA", title="Song", view_count=500_000, video_id="N2", source="watch_playlist"),
                TrackEntity.build(artist="DJ", title="CARDIO DANCE FITNESS", view_count=500_000, video_id="N3", source="watch_playlist"),
                TrackEntity.build(artist="Uploader", title="《歌詞付き》Track", view_count=500_000, video_id="N4", source="watch_playlist"),
                TrackEntity.build(artist="Kiefer", title="Memories", view_count=500_000, video_id="OK1", source="watch_playlist"),
            ]

        def is_video_embeddable(self, video_id: str) -> bool:
            return True

    db = RadioDatabase(tmp_path / "noise_pool.db")
    st = {s.station_id: s for s in default_theory_stations()}["lofi_jazz_sampling"]
    digger = CandidatePoolDigger(db=db, yt_adapter=NoiseStubYT())
    summary = digger.dig_station(st, target_pool_size=10)
    assert summary["added"] == 1
    assert summary["skipped_blocked_30d"] >= 4
    unheard = db.get_eligible_candidates("lofi_jazz_sampling", max_popularity_views=st.max_popularity_views)
    assert [t.video_id for t in unheard] == ["OK1"]


def test_real_device_good_bad_scoring_penalizes_ballads_and_pop_edm_and_favors_groove_hooks(tmp_path: Path) -> None:
    from src.recommender.calibrate_profile import default_station_profile_vectors

    by_id = {s.station_id: s for s in default_theory_stations()}
    db = RadioDatabase(tmp_path / "gb_cal.db")

    groove_mir = [0.55, 0.85, 0.82, 0.78, 0.50, 0.55, 0.52, 0.45, 0.55, 0.25, 0.80, 0.65, 0.70, 0.82, 0.88, 0.65]
    beatless_mir = [0.35, 0.25, 0.20, 0.18, 0.60, 0.65, 0.55, 0.86, 0.40, 0.20, 0.45, 0.78, 0.70, 0.82, 0.88, 0.65]

    checks = [
        (
            "edm_dance_party",
            TrackEntity.build(artist="Chris Lake", title="Turn Off The Lights", tags=["house"], view_count=1_000_000, video_id="EDM_G", source="watch_playlist", seed_artist="Justice", cooccurrence_count=2, deezer_id=1, deezer_bpm=126.0, mir_vector=groove_mir),
            TrackEntity.build(artist="Steve Aoki", title="Tropical House Pop", tags=["tropical house"], view_count=1_000_000, video_id="EDM_B", source="watch_playlist", seed_artist="Sam Feldt", cooccurrence_count=2, deezer_id=2, deezer_bpm=126.0, mir_vector=groove_mir),
        ),
        (
            "jpop_citypop_groove",
            TrackEntity.build(artist="Vaundy", title="踊り子", tags=["city pop", "funk"], view_count=1_000_000, video_id="JP_G", source="watch_playlist", seed_artist="SIRUP", cooccurrence_count=2, deezer_id=3, deezer_bpm=112.0, mir_vector=groove_mir),
            TrackEntity.build(artist="GLAY", title="HOWEVER (バラード)", tags=["ballad"], view_count=1_000_000, video_id="JP_B", source="watch_playlist", seed_artist="Ballad", cooccurrence_count=2, deezer_id=4, deezer_bpm=112.0, mir_vector=beatless_mir),
        ),
        (
            "lofi_jazz_sampling",
            TrackEntity.build(artist="Nujabes", title="Feather", tags=["jazz hop"], view_count=1_000_000, video_id="LF_G", source="watch_playlist", seed_artist="saib.", cooccurrence_count=2, deezer_id=5, deezer_bpm=86.0, mir_vector=groove_mir),
            TrackEntity.build(artist="Singer", title="Sono solo parole", tags=["ballad"], view_count=1_000_000, video_id="LF_B", source="watch_playlist", seed_artist="Ballad", cooccurrence_count=2, deezer_id=6, deezer_bpm=86.0, mir_vector=beatless_mir),
        ),
        (
            "old_school_hiphop",
            TrackEntity.build(artist="Fugees", title="Ready or Not", tags=["boom bap"], view_count=1_000_000, video_id="OS_G", source="watch_playlist", seed_artist="Pharoahe Monch", cooccurrence_count=2, deezer_id=7, deezer_bpm=92.0, mir_vector=groove_mir),
            TrackEntity.build(artist="Artist", title="Butter", tags=["ambient"], view_count=1_000_000, video_id="OS_B", source="watch_playlist", seed_artist="Slow", cooccurrence_count=2, deezer_id=8, deezer_bpm=92.0, mir_vector=beatless_mir),
        ),
        (
            "us_hiphop_bouncy",
            TrackEntity.build(artist="Connor Price", title="Spinnin", tags=["bouncy rap"], view_count=1_000_000, video_id="US_G", source="watch_playlist", seed_artist="Nic D", cooccurrence_count=2, deezer_id=9, deezer_bpm=104.0, mir_vector=groove_mir),
            TrackEntity.build(artist="Cruiser", title="Chicano Oldies Drill", tags=["chicano oldies", "drill"], view_count=1_000_000, video_id="US_B", source="watch_playlist", seed_artist="Other", cooccurrence_count=2, deezer_id=10, deezer_bpm=104.0, mir_vector=groove_mir),
        ),
    ]
    for sid, good_tr, bad_tr in checks:
        st = by_id[sid]
        _c, _w = default_station_profile_vectors(sid)
        bandit = ContextualBanditRecommender(
            station_id=sid,
            seed_tags=st.seed_tags,
            model_path=tmp_path / f"gb_{sid}.pkl",
            station_config=st,
            db=db,
        )
        ranked = bandit.rank_candidates([bad_tr, good_tr], seen_artists=set(), max_popularity_views=500_000_000, limit=2)
        assert ranked[0].track.video_id == good_tr.video_id, (sid, [(r.track.video_id, r.score) for r in ranked])
        assert ranked[0].score > ranked[1].score + 0.35, (sid, [(r.track.video_id, r.score) for r in ranked])


# ---------------------------------------------------------------------------
# 12. 12-Station Expansion: modern_country_crossover
# ---------------------------------------------------------------------------
def test_12_stations_modern_country_crossover_routing_and_priority_weighting(tmp_path: Path) -> None:
    from src.digger.history_importer import (
        is_modern_country_priority_entry,
        modern_country_priority_multiplier,
    )
    from src.models import load_stations_yaml

    # 1. All 6 core priority tracks route cleanly to modern_country_crossover with 2.5x multiplier
    priority_cases = [
        ("Pitbull feat. Ke$ha", "Timber"),
        ("Avicii", "Wake Me Up"),
        ("Avicii", "Hey Brother"),
        ("Vigiland", "Friday Night"),
        ("Lil Nas X feat. Billy Ray Cyrus", "Old Town Road"),
        ("Blanco Brown", "The Git Up"),
    ]
    for art, ttl in priority_cases:
        assert is_modern_country_priority_entry(art, ttl) is True, f"Expected priority: {art} - {ttl}"
        assert modern_country_priority_multiplier(art, ttl) == 2.5
        assert classify_entry_to_station(art, ttl) == "modern_country_crossover", f"Misrouted: {art} - {ttl}"

    # 2. Crossover & trend tracks/artists get 1.35x and route to modern_country_crossover
    crossover_cases = [
        ("Shaboozey", "A Bar Song (Tipsy)"),
        ("Post Malone & Morgan Wallen", "I Had Some Help"),
        ("Marshmello & Kane Brown", "Miles On It"),
        ("Dasha", "Austin"),
        ("Bebe Rexha & Florida Georgia Line", "Meant to Be"),
        ("Diplo & Morgan Wallen", "Heartless"),
        ("Nelly & Florida Georgia Line", "Cruise"),
        ("Breland", "My Truck"),
        ("Kane Brown", "Heaven"),
    ]
    for art, ttl in crossover_cases:
        assert modern_country_priority_multiplier(art, ttl) == 1.35, f"Expected 1.35x: {art} - {ttl}"
        assert classify_entry_to_station(art, ttl) == "modern_country_crossover", f"Misrouted: {art} - {ttl}"

    # Keyword fallback routes country edm / country trap / folktronica cleanly
    assert classify_entry_to_station("Unknown Duo", "Sunset Banjo Trap Beat") == "modern_country_crossover"
    assert classify_entry_to_station("Indie Producer", "Acoustic Stomp & Clap Country EDM") == "modern_country_crossover"

    # 3. Existing stations remain strictly separated (western_only JP gate preserved!)
    assert classify_entry_to_station("Pitbull", "Oye") == "fast_furious_drive"
    assert classify_entry_to_station("Pitbull & J Balvin", "Hey Ma") == "fast_furious_drive"
    assert classify_entry_to_station("Avicii", "Levels") == "edm_dance_party"
    assert classify_entry_to_station("Post Malone & Swae Lee", "Sunflower") == "melodic_rap_alt"
    assert classify_entry_to_station("Marshmello", "Alone") == "edm_dance_party"
    assert classify_entry_to_station("サザンオールスターズ", "栞のテーマ") == "jpop_citypop_groove"

    # 4. Takeout history equal-play test: core 6 tracks outrank non-priority crossover artists
    takeout_file = tmp_path / "watch-history.json"
    ts = "2026-12-20T10:00:00Z"
    takeout_file.write_text(
        json.dumps(
            [
                {
                    "header": "YouTube Music",
                    "title": "Watched Timber",
                    "titleUrl": "https://music.youtube.com/watch?v=MC_TIMBER",
                    "subtitles": [{"name": "Pitbull feat. Ke$ha - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Wake Me Up",
                    "titleUrl": "https://music.youtube.com/watch?v=MC_WAKE",
                    "subtitles": [{"name": "Avicii - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Old Town Road",
                    "titleUrl": "https://music.youtube.com/watch?v=MC_OTR",
                    "subtitles": [{"name": "Lil Nas X feat. Billy Ray Cyrus - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched The Git Up",
                    "titleUrl": "https://music.youtube.com/watch?v=MC_GITUP",
                    "subtitles": [{"name": "Blanco Brown - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Friday Night",
                    "titleUrl": "https://music.youtube.com/watch?v=MC_FRI",
                    "subtitles": [{"name": "Vigiland - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched A Bar Song (Tipsy)",
                    "titleUrl": "https://music.youtube.com/watch?v=MC_SHAB",
                    "subtitles": [{"name": "Shaboozey - Topic"}],
                    "time": ts,
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Highway Night",
                    "titleUrl": "https://music.youtube.com/watch?v=MC_LUKE",
                    "subtitles": [{"name": "Luke Combs - Topic"}],
                    "time": ts,
                },
            ]
        ),
        encoding="utf-8",
    )
    out_yaml = tmp_path / "stations_12.yaml"
    summary = generate_stations_yaml(
        output_path=out_yaml,
        takeout_path=takeout_file,
        num_stations=12,
        offline=True,
    )
    assert summary["station_count"] == 12
    assert "modern_country_crossover" in summary["station_ids"]
    loaded = {s.station_id: s for s in load_stations_yaml(out_yaml)}
    mc_ws = {item["artist"]: item["weight"] for item in loaded["modern_country_crossover"].weighted_seeds}
    assert mc_ws["Shaboozey"] > mc_ws["Luke Combs"]
    for prio_art in (
        "Pitbull feat. Ke$ha",
        "Avicii",
        "Lil Nas X feat. Billy Ray Cyrus",
        "Blanco Brown",
        "Vigiland",
    ):
        assert mc_ws[prio_art] == 1.0
        assert mc_ws[prio_art] > mc_ws["Shaboozey"]


def test_modern_country_crossover_dna_dual_bpm_negative_styles_and_edm_trap_balance(tmp_path: Path) -> None:
    import numpy as np

    from src.recommender.audio_mir import AudioMIRExtractor
    from src.recommender.bandit import (
        MODERN_COUNTRY_NEGATIVE_STYLE_RE,
        classify_modern_country_style,
        score_modern_country_bpm,
    )
    from src.recommender.calibrate_profile import (
        calibrate_all_stations,
        default_station_profile_vectors,
    )
    from src.recommender.theory_features import TheoryFeatureExtractor

    by_id = {s.station_id: s for s in default_theory_stations()}
    mc = by_id["modern_country_crossover"]
    edm = by_id["edm_dance_party"]

    # 1. Theory DNA vector & station metadata
    assert mc.name == "モダン・カントリー融合"
    assert mc.region_policy == "western_only"
    assert mc.bpm_zones == ["94-106", "122-136"]
    assert mc.target_theory_vector == {
        "T1": 0.58,
        "T2": 0.93,
        "T3": 0.86,
        "T4": 0.95,
        "T5": 0.97,
    }
    assert mc.target_theory_vector["T5"] > mc.target_theory_vector["T1"]
    assert mc.target_theory_vector["T4"] > mc.target_theory_vector["T1"]
    assert mc.target_theory_vector["T2"] > edm.target_theory_vector["T2"]

    # 2. 4-layer MIR weights: Layer A (1.35x) > Layer C (1.30x) > Layer B (1.10x) > Layer D (0.90x)
    c_mc, w_mc = default_station_profile_vectors("modern_country_crossover")
    assert c_mc.shape == (16,)
    assert abs(float(np.mean(w_mc)) - 1.0) < 1e-6
    mean_a = float(np.mean(w_mc[0:4]))
    mean_b = float(np.mean(w_mc[4:8]))
    mean_c = float(np.mean(w_mc[8:12]))
    mean_d = float(np.mean(w_mc[12:16]))
    assert mean_a > mean_c > mean_b > mean_d

    # 3. Dual BPM sweet spot (94-106 trap, 122-136 EDM, 68 half-time trap -> peak; 75 ballad -> penalized)
    assert score_modern_country_bpm(98.0) == 0.22
    assert score_modern_country_bpm(125.0) == 0.22
    assert score_modern_country_bpm(68.0) == 0.22
    assert score_modern_country_bpm(90.0) == 0.06
    assert score_modern_country_bpm(75.0) < -0.20
    assert score_modern_country_bpm(150.0) < -0.15

    # 4. TheoryFeatureExtractor detects folktronica / country edm / country trap / banjo / stomp clap
    extractor = TheoryFeatureExtractor()
    mc_track = TrackEntity.build(
        artist="Modern Crossover Act",
        title="Midnight Banjo Stomp Clap (Country EDM)",
        tags=["folktronica", "country trap"],
        view_count=500_000,
        video_id="MC_SIG_1",
        source="watch_playlist",
    )
    vec = extractor.extract_vector(mc_track, station=mc, hour=20)
    assert vec[4] >= 0.85  # T5 hook/immediacy
    assert vec[3] >= 0.80  # T4 contrast lift
    assert vec[1] >= 0.80  # T2 stomp & clap groove
    assert vec[0] < vec[4]  # T1 intentionally lower than T5

    # 5. Negative style penalty & dual BPM ranking via bandit
    db = RadioDatabase(tmp_path / "mc_bandit.db")
    bandit = ContextualBanditRecommender(
        station_id="modern_country_crossover",
        seed_tags=mc.seed_tags,
        model_path=tmp_path / "b_mc.pkl",
        station_config=mc,
        db=db,
    )
    for kw in (
        "classic country", "traditional country", "honky tonk", "bluegrass",
        "country ballad", "oldies", "gospel", "acoustic lullaby", "slow country", "unplugged ballad",
    ):
        assert MODERN_COUNTRY_NEGATIVE_STYLE_RE.search(kw) is not None, kw

    t_edm_ok = TrackEntity.build(
        artist="Avicii", title="Wake Me Up", tags=["country edm"], view_count=2_000_000,
        video_id="MC_EDM_124", source="watch_playlist", seed_artist="Avicii", cooccurrence_count=2,
        deezer_id=401, deezer_bpm=124.0, mir_vector=c_mc.tolist(),
    )
    t_half_ok = TrackEntity.build(
        artist="Lil Nas X", title="Old Town Road", tags=["country trap"], view_count=2_000_000,
        video_id="MC_TRAP_68", source="watch_playlist", seed_artist="Lil Nas X feat. Billy Ray Cyrus", cooccurrence_count=2,
        deezer_id=402, deezer_bpm=68.0, mir_vector=c_mc.tolist(),
    )
    t_slow_bad = TrackEntity.build(
        artist="Slow Singer", title="Sad Porch Night", tags=["modern country"], view_count=2_000_000,
        video_id="MC_SLOW_75", source="watch_playlist", seed_artist="Dasha", cooccurrence_count=2,
        deezer_id=403, deezer_bpm=75.0, mir_vector=c_mc.tolist(),
    )
    t_neg_bg = TrackEntity.build(
        artist="Old Band", title="Mountain Bluegrass Honky Tonk", tags=["classic country", "bluegrass"],
        view_count=2_000_000, video_id="MC_NEG_BG", source="watch_playlist", seed_artist="Kane Brown",
        cooccurrence_count=2, deezer_id=404, deezer_bpm=124.0, mir_vector=c_mc.tolist(),
    )
    ranked = bandit.rank_candidates([t_neg_bg, t_slow_bad, t_half_ok, t_edm_ok], seen_artists=set(), max_popularity_views=500_000_000, limit=4)
    scores = {r.track.video_id: r.score for r in ranked}
    assert scores["MC_EDM_124"] > scores["MC_SLOW_75"] + 0.35
    assert scores["MC_TRAP_68"] > scores["MC_SLOW_75"] + 0.35
    assert scores["MC_EDM_124"] > scores["MC_NEG_BG"] + 0.35

    # 6. EDM vs Trap balancing in seed plan & Stage 3 batch
    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter())
    plan = digger._build_station_seed_plan(mc, max_seeds=6)
    plan_styles = [classify_modern_country_style(row[0], row[1]) for row in plan]
    assert plan_styles.count("edm") >= 2
    assert plan_styles.count("trap") >= 2

    mixed_cands = [
        TrackEntity.build(
            artist=f"EDM Folk {i}", title=f"Drop {i}", tags=["country edm", "folktronica"],
            view_count=2_000_000, video_id=f"MC_BE_{i}", source="watch_playlist",
            seed_artist=["Avicii", "Vigiland", "Pitbull feat. Ke$ha", "Dasha"][i],
            cooccurrence_count=3, deezer_id=500 + i, deezer_bpm=126.0, mir_vector=c_mc.tolist(),
        )
        for i in range(4)
    ] + [
        TrackEntity.build(
            artist=f"Trap Cowboy {i}", title=f"Stomp {i}", tags=["country trap", "808"],
            view_count=2_000_000, video_id=f"MC_BT_{i}", source="watch_playlist",
            seed_artist=["Blanco Brown", "Shaboozey", "Lil Nas X feat. Billy Ray Cyrus", "Breland"][i],
            cooccurrence_count=2, deezer_id=600 + i, deezer_bpm=98.0, mir_vector=c_mc.tolist(),
        )
        for i in range(4)
    ]
    balanced_batch = bandit.rank_candidates(mixed_cands, seen_artists=set(), max_popularity_views=500_000_000, limit=6)
    batch_styles = [
        classify_modern_country_style(
            r.track.artist, r.track.title, r.track.tags, r.track.seed_artist, bpm=r.track.deezer_bpm
        )
        for r in balanced_batch
    ]
    assert batch_styles.count("edm") == 3
    assert batch_styles.count("trap") == 3

    # 7. Calibration prioritizes core 6 tracks (2.5x)
    class StubMCMIR(AudioMIRExtractor):
        def extract_16d_vector(self, track, **kwargs):
            low = f"{track.artist} {track.title}".lower()
            is_prio = any(
                k in low for k in ("timber", "wake me up", "hey brother", "friday night", "old town road", "the git up")
            )
            return np.full(16, 0.9 if is_prio else 0.2, dtype=np.float64), 124.0, "mir_pcm"

    calibrate_all_stations(db, stations=[mc], takeout_records=[], mir_extractor=StubMCMIR(db=db), allow_network=False)
    prof = db.get_station_profile("modern_country_crossover")
    assert prof is not None
    # 6 core priority tracks (2.5x each) among 18 Spotify anchors pull centroid clearly above unweighted 0.433 (~0.548)
    assert float(prof["centroid"][0]) > 0.52

    # 8. FastAPI /stations & /api/stations return 12 stations including modern_country_crossover
    from fastapi.testclient import TestClient

    from src.radio_server import create_app

    app = create_app(
        db_path=tmp_path / "api12.db",
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models12",
        auto_dig=False,
    )
    client = TestClient(app)
    for ep in ("/stations", "/api/stations"):
        resp = client.get(ep)
        assert resp.status_code == 200
        ids = [s["station_id"] for s in resp.json()["stations"]]
        assert len(ids) == 12
        assert "modern_country_crossover" in ids


def test_modern_country_pure_edm_drift_gate_scoring_dig_and_db_purge(tmp_path: Path) -> None:
    from src.models import (
        PlaybackResolution,
        has_modern_country_anchor,
        is_pure_edm_drift,
    )
    from src.radio_server import create_app
    from src.recommender.calibrate_profile import default_station_profile_vectors

    # 1. Strict whitelist: ANY non-country track (EDM, pop, rap, non-country collab) fails has_modern_country_anchor
    non_country_cases = [
        ("Avicii", "Levels", []),
        ("Martin Garrix", "Animals", ["big room"]),
        ("Alan Walker", "Faded", ["electro house"]),
        ("Marshmello", "Alone", ["future house"]),
        ("Pitbull", "Give Me Everything", ["club mix"]),
        ("Vigiland", "Shots & Squats", ["festival edm"]),
        ("Dua Lipa", "Levitating", ["pop"]),
        ("Katy Perry", "Last Friday Night", ["pop"]),
        ("Post Malone", "Sunflower", ["hip hop"]),
        ("Lil Nas X", "MONTERO", ["pop rap"]),
        ("Diplo", "Lean On", ["electronic"]),
        ("Unknown Artist", "Random Indie Song", ["indie rock"]),
    ]
    for art, ttl, tags in non_country_cases:
        assert has_modern_country_anchor(artist=art, title=ttl, tags=tags) is False, (art, ttl)

    # Pure EDM drift subset also returns True from is_pure_edm_drift
    for art, ttl, tags in non_country_cases[:6]:
        assert is_pure_edm_drift(artist=art, title=ttl, tags=tags) is True, (art, ttl)

    country_keep_cases = [
        ("Blanco Brown", "The Git Up", []),
        ("Shaboozey", "A Bar Song (Tipsy)", []),
        ("Dasha", "Austin", []),
        ("Morgan Wallen", "Last Night", []),
        ("Kane Brown", "Heaven", []),
        ("Luke Combs", "Fast Car", []),
        ("Walker Hayes", "Fancy Like", []),
        ("Jelly Roll", "Need A Favor", []),
        ("Lainey Wilson", "Heart Like A Truck", []),
        ("Avicii", "Wake Me Up", []),
        ("Avicii", "Hey Brother", []),
        ("Pitbull feat. Ke$ha", "Timber", []),
        ("Lil Nas X feat. Billy Ray Cyrus", "Old Town Road", []),
        ("Vigiland", "Friday Night", []),
        ("Marshmello & Kane Brown", "Miles On It", []),
        ("Diplo", "Heartless", []),
        ("Diplo & Morgan Wallen", "Heartless (Thomas Wesley)", []),
        ("Post Malone & Morgan Wallen", "I Had Some Help", []),
        ("Post Malone", "Pour Me A Drink", []),
    ]
    for art, ttl, tags in country_keep_cases:
        assert has_modern_country_anchor(artist=art, title=ttl, tags=tags) is True, (art, ttl)
        assert is_pure_edm_drift(artist=art, title=ttl, tags=tags) is False, (art, ttl)

    # 2. Bandit rank_candidates HARD-EXCLUDES all non-country tracks (not merely penalizing)
    by_id = {s.station_id: s for s in default_theory_stations()}
    mc = by_id["modern_country_crossover"]
    c_mc, _ = default_station_profile_vectors("modern_country_crossover")
    db = RadioDatabase(tmp_path / "mc_drift_bandit.db")
    bandit = ContextualBanditRecommender(
        station_id="modern_country_crossover",
        seed_tags=mc.seed_tags,
        model_path=tmp_path / "b_mc_drift.pkl",
        station_config=mc,
        db=db,
    )
    positives = [
        TrackEntity.build(artist="Blanco Brown", title="The Git Up", video_id="POS_GIT", view_count=2_000_000, source="watch_playlist", seed_artist="Shaboozey", cooccurrence_count=2, deezer_id=701, deezer_bpm=98.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Shaboozey", title="A Bar Song (Tipsy)", video_id="POS_BAR", view_count=2_000_000, source="watch_playlist", seed_artist="Blanco Brown", cooccurrence_count=2, deezer_id=702, deezer_bpm=98.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Dasha", title="Austin", video_id="POS_AUS", view_count=2_000_000, source="watch_playlist", seed_artist="Kane Brown", cooccurrence_count=2, deezer_id=703, deezer_bpm=124.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Avicii", title="Wake Me Up", video_id="POS_WMU", view_count=2_000_000, source="watch_playlist", seed_artist="Walker Hayes", cooccurrence_count=2, deezer_id=704, deezer_bpm=124.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Pitbull feat. Ke$ha", title="Timber", video_id="POS_TIM", view_count=2_000_000, source="watch_playlist", seed_artist="Sam Hunt", cooccurrence_count=2, deezer_id=705, deezer_bpm=130.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Lil Nas X feat. Billy Ray Cyrus", title="Old Town Road", video_id="POS_OTR", view_count=2_000_000, source="watch_playlist", seed_artist="Breland", cooccurrence_count=2, deezer_id=706, deezer_bpm=68.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Vigiland", title="Friday Night", video_id="POS_FRI", view_count=2_000_000, source="watch_playlist", seed_artist="Morgan Wallen", cooccurrence_count=2, deezer_id=707, deezer_bpm=128.0, mir_vector=c_mc.tolist()),
    ]
    non_country_tracks = [
        TrackEntity.build(artist="Avicii", title="Levels", video_id="DRIFT_LVL", view_count=2_000_000, source="watch_playlist", seed_artist="Blanco Brown", cooccurrence_count=2, deezer_id=801, deezer_bpm=126.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Martin Garrix", title="Animals", video_id="DRIFT_ANI", view_count=2_000_000, source="watch_playlist", seed_artist="Shaboozey", cooccurrence_count=2, deezer_id=802, deezer_bpm=128.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Alan Walker", title="Faded", video_id="DRIFT_FAD", view_count=2_000_000, source="watch_playlist", seed_artist="Dasha", cooccurrence_count=2, deezer_id=803, deezer_bpm=90.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Marshmello", title="Alone", video_id="DRIFT_ALO", view_count=2_000_000, source="watch_playlist", seed_artist="Kane Brown", cooccurrence_count=2, deezer_id=804, deezer_bpm=136.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Dua Lipa", title="Levitating", video_id="NON_POP", view_count=2_000_000, source="watch_playlist", seed_artist="Dasha", cooccurrence_count=2, deezer_id=805, deezer_bpm=103.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Post Malone", title="Sunflower", video_id="NON_RAP", view_count=2_000_000, source="watch_playlist", seed_artist="Morgan Wallen", cooccurrence_count=2, deezer_id=806, deezer_bpm=90.0, mir_vector=c_mc.tolist()),
        TrackEntity.build(artist="Diplo", title="Lean On", video_id="NON_DIPLO", view_count=2_000_000, source="watch_playlist", seed_artist="Kane Brown", cooccurrence_count=2, deezer_id=807, deezer_bpm=98.0, mir_vector=c_mc.tolist()),
    ]
    assert bandit.rank_candidates(non_country_tracks, seen_artists=set(), max_popularity_views=500_000_000, limit=10) == []
    ranked = bandit.rank_candidates([*non_country_tracks, *positives], seen_artists=set(), max_popularity_views=500_000_000, limit=15)
    ranked_vids = {r.track.video_id for r in ranked}
    assert ranked_vids == {t.video_id for t in positives}

    # 3. Purified native-only seed_artists & country-only seed_tags; dig_station hard-rejects all non-country tracks
    seed_artists_low = [a.lower() for a in mc.seed_artists]
    assert not any("diplo" in a or "post malone" in a for a in seed_artists_low)
    assert "folktronica" not in mc.seed_tags
    assert "stomp and clap" not in mc.seed_tags
    assert all("country" in t or "hick hop" in t for t in mc.seed_tags)

    digger = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter())
    plan = digger._build_station_seed_plan(mc, max_seeds=8)
    primaries = [split_artist_credits(r[0])[0] for r in plan]
    assert not (set(primaries) & {"avicii", "pitbull", "vigiland", "marshmello", "diplo", "post malone"})
    assert mc.discovery_queries
    assert all("country" in q.lower() for q in mc.discovery_queries)

    queried: list[str] = []

    class WhitelistStubYT(YouTubeMusicAdapter):
        def resolve_track(self, artist: str, title: str, *, isrc: str | None = None):
            return PlaybackResolution(
                platform="youtube_music",
                platform_track_id=f"SEED_{normalize_artist(artist)[:6]}",
                title=title,
                artist=artist,
                artist_browse_id=None,
            )

        def get_related_tracks(self, platform_track_id: str, **kwargs):
            return [
                TrackEntity.build(artist="Martin Garrix", title="Animals", view_count=500_000, video_id="DIG_DRIFT_1", source="watch_playlist"),
                TrackEntity.build(artist="Avicii", title="Levels", view_count=500_000, video_id="DIG_DRIFT_2", source="watch_playlist"),
                TrackEntity.build(artist="Dua Lipa", title="Levitating", view_count=500_000, video_id="DIG_NON_POP", source="watch_playlist"),
                TrackEntity.build(artist="Post Malone", title="Sunflower", view_count=500_000, video_id="DIG_NON_RAP", source="watch_playlist"),
                TrackEntity.build(artist="Diplo", title="Lean On", view_count=500_000, video_id="DIG_NON_DIPLO", source="watch_playlist"),
                TrackEntity.build(artist="Mitchell Tenpenny", title="Truth About You", view_count=500_000, video_id="DIG_OK_1", source="watch_playlist"),
            ]

        def search_tracks_by_query(self, query: str, **kwargs):
            queried.append(query)
            return [
                TrackEntity.build(artist="Alan Walker", title="Faded", view_count=500_000, video_id="DIG_DRIFT_3", source="discovery_query"),
                TrackEntity.build(artist="Jordan Davis", title="Singles You Up", view_count=500_000, video_id="DIG_OK_2", source="discovery_query"),
            ]

        def is_video_embeddable(self, video_id: str) -> bool:
            return True

    dig_db = RadioDatabase(tmp_path / "mc_dig.db")
    dig_summary = CandidatePoolDigger(db=dig_db, yt_adapter=WhitelistStubYT()).dig_station(mc, target_pool_size=10)
    assert queried
    assert dig_summary["skipped_region_mismatch"] >= 6
    kept_vids = {t.video_id for t in dig_db.get_eligible_candidates("modern_country_crossover", 500_000_000)}
    assert kept_vids == {"DIG_OK_1", "DIG_OK_2"}

    # 4. Existing DB unheard non-country tracks are filtered in next_queue and purged on reload_stations()
    app_db_path = tmp_path / "mc_purge.db"
    app = create_app(
        db_path=app_db_path,
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models_purge",
        auto_dig=False,
        auto_prefetch=False,
    )
    rt = app.state.runtime
    for t in [*non_country_tracks, positives[0], positives[1]]:
        rt.db.upsert_track("modern_country_crossover", t)

    q_before = [item["video_id"] for item in rt.next_queue("modern_country_crossover", count=10)]
    assert set(q_before) == {"POS_GIT", "POS_BAR"}

    rt.reload_stations()
    remaining_vids = {
        t.video_id for t in rt.db.get_eligible_candidates("modern_country_crossover", 500_000_000)
    }
    assert remaining_vids == {"POS_GIT", "POS_BAR"}


def test_modern_country_audit_p1_fixes(tmp_path: Path) -> None:
    from src.digger.history_importer import (
        classify_entry_to_station,
        modern_country_priority_multiplier,
    )
    from src.models import has_modern_country_anchor, load_stations_yaml
    from src.radio_server import create_app

    # [P1-1] Vigiland is not a bare priority artist; Friday Night stays 2.5x priority track
    assert modern_country_priority_multiplier("Vigiland", "Friday Night") == 2.5
    assert modern_country_priority_multiplier("Vigiland", "Shots & Squats") == 1.0

    # [P1-1] folktronica / stomp & clap without country keywords do not route to modern_country_crossover
    assert classify_entry_to_station("Indie Act", "Folktronica Sunset") != "modern_country_crossover"
    assert classify_entry_to_station("Pop Act", "Stomp & Clap Anthem") != "modern_country_crossover"

    # [P1-1] Ke$ha / Kesha excluded from modern_country_crossover seed_artists and seed plan;
    # weighted_seeds scans past filtered non-native entries until 4 native seeds are accepted
    by_id = {s.station_id: s for s in default_theory_stations()}
    mc = by_id["modern_country_crossover"]
    mc.weighted_seeds = [
        {"artist": "Pitbull", "top_title": "Oye", "weight": 1.0},
        {"artist": "Avicii", "top_title": "Levels", "weight": 0.99},
        {"artist": "Vigiland", "top_title": "Shots & Squats", "weight": 0.98},
        {"artist": "Ke$ha", "top_title": "TiK ToK", "weight": 0.97},
        {"artist": "Kesha", "top_title": "Praying", "weight": 0.96},
        {"artist": "Blanco Brown", "top_title": "The Git Up", "weight": 0.95},
        {"artist": "Shaboozey", "top_title": "A Bar Song (Tipsy)", "weight": 0.94},
        {"artist": "Dasha", "top_title": "Austin", "weight": 0.93},
        {"artist": "Kane Brown", "top_title": "Heaven", "weight": 0.92},
        {"artist": "Walker Hayes", "top_title": "Fancy Like", "weight": 0.91},
    ]
    db = RadioDatabase(tmp_path / "mc_p1_plan.db")
    plan = CandidatePoolDigger(db=db, yt_adapter=YouTubeMusicAdapter())._build_station_seed_plan(
        mc,
        max_seeds=8,
    )
    first_four = [row[0] for row in plan[:4]]
    assert set(first_four) == {"Blanco Brown", "Shaboozey", "Dasha", "Kane Brown"}
    plan_primaries = {split_artist_credits(row[0])[0] for row in plan}
    assert not (plan_primaries & {"kesha", "ke$ha", "ke ha", "vigiland", "avicii", "pitbull"})

    # [P1-1] history_importer strips Kesha / Ke$ha from modern_country_crossover seed_artists
    takeout_file = tmp_path / "kesha_history.json"
    takeout_file.write_text(
        json.dumps(
            [
                {
                    "header": "YouTube Music",
                    "title": "Watched Timber",
                    "titleUrl": "https://music.youtube.com/watch?v=MC_TIMB1",
                    "subtitles": [{"name": "Ke$ha - Topic"}],
                    "time": "2026-12-20T10:00:00Z",
                },
                {
                    "header": "YouTube Music",
                    "title": "Watched Timber",
                    "titleUrl": "https://music.youtube.com/watch?v=MC_TIMB2",
                    "subtitles": [{"name": "Kesha - Topic"}],
                    "time": "2026-12-20T10:00:00Z",
                },
            ]
        ),
        encoding="utf-8",
    )
    from src.digger.history_importer import generate_stations_yaml

    out_yaml = tmp_path / "stations_p1.yaml"
    generate_stations_yaml(takeout_path=takeout_file, output_path=out_yaml, num_stations=12, offline=True)
    mc_generated = next(s for s in load_stations_yaml(out_yaml) if s.station_id == "modern_country_crossover")
    gen_primaries = {split_artist_credits(a)[0] for a in mc_generated.seed_artists if split_artist_credits(a)}
    assert not (gen_primaries & {"kesha", "ke$ha", "ke ha"})

    # [P1-2] _mpv_cached_fallback_tracks filters out cached non-country tracks for modern_country_crossover
    app = create_app(
        db_path=tmp_path / "mc_cached_fb.db",
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models_fb",
        auto_dig=False,
        auto_prefetch=False,
    )
    rt = app.state.runtime
    bad_cached = TrackEntity.build(
        artist="Blur",
        title="Country House",
        video_id="FB_BLUR_CH",
        view_count=1_000_000,
        source="watch_playlist",
    )
    ok_cached = TrackEntity.build(
        artist="Shaboozey",
        title="A Bar Song (Tipsy)",
        video_id="FB_SHAB_OK",
        view_count=1_000_000,
        source="watch_playlist",
    )
    rt.db.upsert_track("modern_country_crossover", bad_cached)
    rt.db.upsert_track("modern_country_crossover", ok_cached)
    (rt.audio_cache.cache_dir / "FB_BLUR_CH.m4a").write_bytes(b"audio")
    (rt.audio_cache.cache_dir / "FB_SHAB_OK.m4a").write_bytes(b"audio")
    fb_items = rt._mpv_cached_fallback_tracks("modern_country_crossover", set())
    assert [item[1]["video_id"] for item in fb_items] == ["FB_SHAB_OK"]

    # [P1-3] False-positive collision rejections
    false_cases = [
        ("Blur", "Country House", []),
        ("Travis Scott", "GOD'S COUNTRY", []),
        ("Jamiroquai", "Space Cowboy", []),
        ("The Rolling Stones", "Honky Tonk Women", []),
        ("Midland", "Final Credits", []),
        ("Hardy Caprio", "Unsigned", []),
        ("Ernest Ranglin", "Surfin'", []),
    ]
    for art, ttl, tags in false_cases:
        assert has_modern_country_anchor(artist=art, title=ttl, tags=tags) is False, (art, ttl, tags)

    # [P1-3] True-positive exact credits, Dan & Shay, title feat./with, curly apostrophe, tags & compounds
    true_cases = [
        ("Dan & Shay", "Tequila", []),
        ("Dan + Shay", "Speechless", []),
        ("Bebe Rexha", "Meant to Be (feat. Florida Georgia Line)", []),
        ("Post Malone", "What Don\u2019t Belong To Me", []),
        ("HARDY", "TRUCK BED", []),
        ("ERNEST", "Flower Shops", []),
        ("Midland", "Drinkin' Problem", []),
        ("Indie Artist", "Acoustic Ballad", ["country"]),
        ("Unknown Artist", "Summer Country Pop Remix", []),
        ("Unknown Artist", "Modern Country Anthem", []),
    ]
    for art, ttl, tags in true_cases:
        assert has_modern_country_anchor(artist=art, title=ttl, tags=tags) is True, (art, ttl, tags)












