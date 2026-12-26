"""Regression tests for Local-First Offline Audio Buffer (150MB LRU, Plan A prefetch, mpv failover, UI)."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.adapters.audio_cache import OfflineAudioCache
from src.adapters.audio_stream import AudioStreamResolver, CachedAudioStream
from src.adapters.mpv_player import MpvLocalPlayer
from src.db import RadioDatabase
from src.models import TrackEntity
from src.radio_server import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_INDEX_PATH = PROJECT_ROOT / "web" / "index.html"


class _FakeMpvIPCServer:
    """Minimal UNIX socket mock capturing JSON IPC commands sent by MpvLocalPlayer."""

    def __init__(self, sock_path: Path) -> None:
        self.sock_path = sock_path
        self.commands: list[list[Any]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._client_sock: socket.socket | None = None
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._server.bind(str(sock_path))
        self._server.listen(1)
        self._server.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            self._client_sock = conn
            conn.settimeout(0.2)
            buf = b""
            while not self._stop.is_set():
                try:
                    data = conn.recv(4096)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        msg = json.loads(line.decode("utf-8"))
                    except ValueError:
                        continue
                    cmd = msg.get("command")
                    if isinstance(cmd, list):
                        with self._lock:
                            self.commands.append(cmd)
                    req_id = msg.get("request_id")
                    if req_id is not None:
                        reply = json.dumps({"error": "success", "request_id": req_id}) + "\n"
                        try:
                            conn.sendall(reply.encode("utf-8"))
                        except OSError:
                            break

    def emit_event(self, payload: dict[str, Any]) -> None:
        if self._client_sock is None:
            return
        raw = (json.dumps(payload) + "\n").encode("utf-8")
        self._client_sock.sendall(raw)

    def get_commands(self, verb: str | None = None) -> list[list[Any]]:
        with self._lock:
            if verb is None:
                return list(self.commands)
            return [c for c in self.commands if c and c[0] == verb]

    def close(self) -> None:
        self._stop.set()
        if self._client_sock is not None:
            try:
                self._client_sock.close()
            except OSError:
                pass
        try:
            self._server.close()
        except OSError:
            pass
        if self.sock_path.exists():
            self.sock_path.unlink(missing_ok=True)


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


# ---------------------------------------------------------------------------
# 1. Atomic `.part` download -> `os.replace`, stale cleanup, and failure safety
# ---------------------------------------------------------------------------
def test_atomic_part_download_stale_cleanup_and_corrupt_guard(tmp_path: Path) -> None:
    cache_dir = tmp_path / "audio_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stale_part = cache_dir / "STALE12345.part"
    stale_part.write_bytes(b"half-written")

    def fake_extract(vid: str) -> CachedAudioStream | None:
        return CachedAudioStream(
            video_id=vid,
            url=f"https://cdn.example/{vid}.m4a",
            mime_type="audio/mp4",
            http_headers={"User-Agent": "TestAgent/1.0"},
            expires_at=time.time() + 1800,
        )

    resolver = AudioStreamResolver(extractor=fake_extract)
    seen_part_names: list[str] = []

    def fake_downloader(stream: CachedAudioStream, part_path: Path) -> int:
        seen_part_names.append(part_path.name)
        if stream.video_id == "FAIL_NET_1":
            part_path.write_bytes(b"partial-junk")
            raise ConnectionError("4G dropped mid-stream")
        if stream.video_id == "ZERO_BYTE1":
            part_path.write_bytes(b"")
            return 0
        payload = b"M4A-DATA-" * 128
        part_path.write_bytes(payload)
        return len(payload)

    cache = OfflineAudioCache(cache_dir=cache_dir, audio_resolver=resolver, downloader=fake_downloader)
    # Default cap is 150 MB
    assert cache.max_mb == 150.0
    # Leftover .part removed on startup
    assert not stale_part.exists()

    # Valid download commits via .part -> .m4a
    saved = cache.download_track("GOOD_VID_1", station_id="edm_dance_party")
    assert saved is not None
    assert saved.name == "GOOD_VID_1.m4a"
    assert saved.is_absolute()
    assert saved.stat().st_size > 0
    assert "GOOD_VID_1.part" in seen_part_names
    assert not (cache_dir / "GOOD_VID_1.part").exists()

    # Mid-stream failure leaves neither .part nor final file
    assert cache.download_track("FAIL_NET_1", station_id="edm_dance_party") is None
    assert not (cache_dir / "FAIL_NET_1.part").exists()
    assert cache.get_cached_path("FAIL_NET_1") is None

    # 0-byte download rejected cleanly
    assert cache.download_track("ZERO_BYTE1", station_id="edm_dance_party") is None
    assert not (cache_dir / "ZERO_BYTE1.part").exists()
    assert cache.get_cached_path("ZERO_BYTE1") is None


# ---------------------------------------------------------------------------
# 2. 150 MB cap (env override), LRU eviction, and immediate delete on COMPLETE/BAD
# ---------------------------------------------------------------------------
def test_lru_eviction_and_complete_bad_deletion(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUDIO_CACHE_MAX_MB", "150")
    resolver_default = AudioStreamResolver(
        extractor=lambda vid: CachedAudioStream(video_id=vid, url=f"https://cdn/{vid}.m4a", expires_at=time.time() + 1800)
    )
    default_cache = OfflineAudioCache(cache_dir=tmp_path / "default_cache", audio_resolver=resolver_default)
    assert default_cache.max_mb == 150.0

    # Small cap (0.01 MB ~= 10,485 bytes) to exercise LRU eviction deterministically
    cache_dir = tmp_path / "lru_cache"
    resolver = AudioStreamResolver(
        extractor=lambda vid: CachedAudioStream(video_id=vid, url=f"https://cdn/{vid}.m4a", expires_at=time.time() + 1800)
    )
    chunk_bytes = b"A" * 4500

    def write_fixed(_stream: CachedAudioStream, part_path: Path) -> int:
        part_path.write_bytes(chunk_bytes)
        return len(chunk_bytes)

    cache = OfflineAudioCache(
        cache_dir=cache_dir,
        audio_resolver=resolver,
        max_mb=0.01,
        downloader=write_fixed,
    )
    p1 = cache.download_track("OLD_TRACK1", station_id="s1")
    assert p1 is not None
    os.utime(p1, (1000, 1000))

    p2 = cache.download_track("MID_TRACK2", station_id="s1")
    assert p2 is not None
    os.utime(p2, (2000, 2000))

    # Adding 3rd file pushes total to 13,500 > 10,485 bytes -> oldest (OLD_TRACK1) evicted
    p3 = cache.download_track("NEW_TRACK3", station_id="s1")
    assert p3 is not None
    assert cache.get_cached_path("OLD_TRACK1") is None
    assert cache.get_cached_path("MID_TRACK2") is not None
    assert cache.get_cached_path("NEW_TRACK3") is not None

    # POST /feedback COMPLETE and BAD delete cached audio files immediately
    db_path = tmp_path / "radio.db"
    app = create_app(
        db_path=db_path,
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models",
        auto_dig=False,
        audio_resolver=resolver,
        audio_cache=cache,
        auto_prefetch=False,
    )
    db: RadioDatabase = app.state.runtime.db
    t_mid = TrackEntity.build(artist="Artist A", title="Mid Song", video_id="MID_TRACK2", source="watch_playlist")
    t_new = TrackEntity.build(artist="Artist B", title="New Song", video_id="NEW_TRACK3", source="watch_playlist")
    db.upsert_track("pes_passion_groove", t_mid)
    db.upsert_track("pes_passion_groove", t_new)

    client = TestClient(app)
    r_comp = client.post(
        "/feedback",
        json={
            "station_id": "pes_passion_groove",
            "track_id": t_mid.track_id,
            "video_id": "MID_TRACK2",
            "event_type": "COMPLETE",
            "listen_seconds": 180,
            "duration_seconds": 200,
        },
    )
    assert r_comp.status_code == 200
    assert cache.get_cached_path("MID_TRACK2") is None

    r_bad = client.post(
        "/feedback",
        json={
            "station_id": "pes_passion_groove",
            "track_id": t_new.track_id,
            "video_id": "NEW_TRACK3",
            "event_type": "BAD",
            "listen_seconds": 5,
            "duration_seconds": 200,
        },
    )
    assert r_bad.status_code == 200
    assert cache.get_cached_path("NEW_TRACK3") is None


# ---------------------------------------------------------------------------
# 3. MpvLocalPlayer Local-First playback & offline failover (same + cross station)
# ---------------------------------------------------------------------------
def test_mpv_local_first_skips_resolver_and_fails_over_offline(tmp_path: Path) -> None:
    cache_dir = tmp_path / "mpv_cache"
    cached_file_a = cache_dir / "CACHED_VID1.m4a"
    cached_file_b = cache_dir / "CACHED_VID2.m4a"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_file_a.write_bytes(b"local-audio-a" * 32)
    cached_file_b.write_bytes(b"local-audio-b" * 32)

    resolve_calls: list[str] = []
    offline_mode = {"enabled": False}

    def fake_extract(vid: str) -> CachedAudioStream | None:
        resolve_calls.append(vid)
        if offline_mode["enabled"]:
            return None
        return CachedAudioStream(
            video_id=vid,
            url=f"https://cdn.example/{vid}.m4a",
            expires_at=time.time() + 1800,
        )

    resolver = AudioStreamResolver(extractor=fake_extract)
    cache = OfflineAudioCache(cache_dir=cache_dir, audio_resolver=resolver)

    sock_path = tmp_path / "mpv_local.sock"
    ipc = _FakeMpvIPCServer(sock_path)

    def _connect(path: Path) -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(path))
        s.settimeout(0.2)
        return s

    fallback_calls: list[tuple[str, set[str]]] = []

    def fake_cached_provider(station_id: str, exclude_ids: set[str]) -> list[tuple[str, dict[str, Any]]]:
        fallback_calls.append((station_id, set(exclude_ids)))
        if station_id == "s1":
            return [
                (
                    "s1",
                    {
                        "track_id": "trk_cached_a",
                        "video_id": "CACHED_VID1",
                        "artist": "Cached Artist",
                        "title": "Offline Song A",
                        "duration_seconds": 180,
                    },
                )
            ]
        # Simulate s2 empty -> cross-station fallback to s1 cached track B
        return [
            (
                "s1",
                {
                    "track_id": "trk_cached_b",
                    "video_id": "CACHED_VID2",
                    "artist": "Cross Artist",
                    "title": "Offline Song B",
                    "duration_seconds": 210,
                },
            )
        ]

    mpv = MpvLocalPlayer(
        audio_resolver=resolver,
        audio_cache=cache,
        cached_tracks_provider=fake_cached_provider,
        socket_path=sock_path,
        ipc_connector=_connect,
        spawn_process=False,
    )
    try:
        # 1. Local-First: cached video passes local absolute path and NEVER calls resolver
        mpv.play(
            "s1",
            track={
                "track_id": "trk_cached_a",
                "video_id": "CACHED_VID1",
                "artist": "Cached Artist",
                "title": "Offline Song A",
                "duration_seconds": 180,
            },
        )
        assert resolve_calls == []
        assert _wait_until(lambda: len(ipc.get_commands("loadfile")) == 1)
        loads = ipc.get_commands("loadfile")
        assert loads[0][1] == str(cached_file_a.resolve())

        # 2. Offline failover on uncached track -> plays current station cached track instead
        offline_mode["enabled"] = True
        mpv.play(
            "s1",
            track={
                "track_id": "trk_uncached",
                "video_id": "UNCACHED_99",
                "artist": "Online Only",
                "title": "Needs Signal",
                "duration_seconds": 200,
            },
        )
        assert "UNCACHED_99" in resolve_calls
        assert _wait_until(lambda: len(ipc.get_commands("loadfile")) == 2)
        loads = ipc.get_commands("loadfile")
        assert loads[1][1] == str(cached_file_a.resolve())
        assert mpv.get_state()["track"]["video_id"] == "CACHED_VID1"

        # 3. Cross-station fallback MUST be rejected when current station has no cached tracks
        mpv.play(
            "s2",
            track={
                "track_id": "trk_uncached_2",
                "video_id": "UNCACHED_88",
                "artist": "Online Only 2",
                "title": "Needs Signal 2",
                "duration_seconds": 200,
            },
        )
        time.sleep(0.1)
        assert len(ipc.get_commands("loadfile")) == 2
        st_s2 = mpv.get_state()
        assert st_s2["station_id"] == "s2"
        assert st_s2["stopped"] is True
        assert st_s2["active"] is False
        assert bool(st_s2["error_message"]) is True

        # 4. EOF COMPLETE immediately deletes cached file from disk (play CACHED_VID2 explicitly on s1)
        mpv.play(
            "s1",
            track={
                "track_id": "trk_cached_b",
                "video_id": "CACHED_VID2",
                "artist": "Cross Artist",
                "title": "Offline Song B",
                "duration_seconds": 210,
            },
        )
        assert _wait_until(lambda: len(ipc.get_commands("loadfile")) == 3)
        loads = ipc.get_commands("loadfile")
        assert loads[2][1] == str(cached_file_b.resolve())
        ipc.emit_event({"event": "end-file", "reason": "eof"})
        assert _wait_until(lambda: cache.get_cached_path("CACHED_VID2") is None)
    finally:
        mpv.shutdown()
        ipc.close()


# ---------------------------------------------------------------------------
# 4. API endpoints, Plan A allocation order, Range FileResponse & worker backoff
# ---------------------------------------------------------------------------
def test_offline_cache_api_plan_a_allocation_and_worker(tmp_path: Path) -> None:
    cache_dir = tmp_path / "api_cache"
    downloaded_vids: list[str] = []
    fail_mode = {"offline": False}

    def fake_extract(vid: str) -> CachedAudioStream | None:
        if fail_mode["offline"]:
            return None
        return CachedAudioStream(
            video_id=vid,
            url=f"https://cdn.example/{vid}.m4a",
            mime_type="audio/mp4",
            expires_at=time.time() + 1800,
        )

    def fake_downloader(stream: CachedAudioStream, part_path: Path) -> int:
        if fail_mode["offline"]:
            raise OSError("network unreachable")
        data = (f"AUDIO:{stream.video_id}:" * 100).encode("utf-8")
        part_path.write_bytes(data)
        downloaded_vids.append(stream.video_id)
        return len(data)

    resolver = AudioStreamResolver(extractor=fake_extract)
    cache = OfflineAudioCache(cache_dir=cache_dir, audio_resolver=resolver, downloader=fake_downloader)

    # Verify Plan A allocation math: active=10, top 3 distinct recent=5 each
    plan = cache.compute_allocation_plan(
        "fast_furious_drive",
        ["edm_dance_party", "ukg_bass_bounce", "fast_furious_drive", "old_school_hiphop", "lofi_jazz_sampling"],
        [
            "pes_passion_groove",
            "edm_dance_party",
            "ukg_bass_bounce",
            "old_school_hiphop",
            "lofi_jazz_sampling",
            "fast_furious_drive",
        ],
    )
    assert plan == [
        ("fast_furious_drive", 10),
        ("edm_dance_party", 5),
        ("ukg_bass_bounce", 5),
        ("old_school_hiphop", 5),
    ]

    app = create_app(
        db_path=tmp_path / "radio.db",
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models",
        auto_dig=False,
        audio_resolver=resolver,
        audio_cache=cache,
        auto_prefetch=False,
    )
    rt = app.state.runtime
    db: RadioDatabase = rt.db

    # Populate unheard tracks for active station (12) and secondary station (6)
    for i in range(12):
        db.upsert_track(
            "fast_furious_drive",
            TrackEntity.build(artist=f"FF Artist {i}", title=f"FF Song {i}", video_id=f"FF_VID_{i:02d}", source="watch_playlist"),
        )
    for i in range(6):
        db.upsert_track(
            "edm_dance_party",
            TrackEntity.build(artist=f"EDM Artist {i}", title=f"EDM Song {i}", video_id=f"EDM_VID_{i:02d}", source="watch_playlist"),
        )

    # Seed feedback history so edm_dance_party ranks as top recent station
    tr_seed = TrackEntity.build(artist="Avicii Seed", title="Seed Song", video_id="SEED_EDM_1", source="watch_playlist")
    db.upsert_track("edm_dance_party", tr_seed)
    db.record_feedback("edm_dance_party", tr_seed, "GOOD", 1.0, 180.0, 200.0)
    rt._touch_station_access("fast_furious_drive")

    # Offline sweep aborts quietly after 2 consecutive failures and backs off
    fail_mode["offline"] = True
    assert rt.prefetch_worker.run_once() == 0
    assert rt.prefetch_worker._consecutive_failures >= 2

    # Online recovery resumes Plan A sweep (10 for active fast_furious_drive, 5 for edm_dance_party)
    fail_mode["offline"] = False
    added = rt.prefetch_worker.run_once()
    assert added >= 15
    assert rt.prefetch_worker._consecutive_failures == 0

    client = TestClient(app)
    status = client.get("/api/offline-cache/status").json()
    assert status["max_mb"] == 150
    assert status["total_tracks"] >= 15
    assert status["total_mb"] >= 0
    assert status["prefetching"] is False
    assert status["by_station"]["fast_furious_drive"] == 10
    assert status["by_station"]["edm_dance_party"] == 5

    # Local-First /api/audio/{video_id} serves cached file directly with Range support (206)
    sample_vid = downloaded_vids[0]
    res_range = client.get(f"/api/audio/{sample_vid}", headers={"Range": "bytes=0-15"})
    assert res_range.status_code == 206
    assert res_range.headers.get("accept-ranges") == "bytes"
    assert res_range.content == f"AUDIO:{sample_vid}:".encode()[:16]

    # Manual prefetch endpoint responds cleanly
    res_pf = client.post("/api/offline-cache/prefetch", json={"station_id": "fast_furious_drive"})
    assert res_pf.status_code == 200
    body_pf = res_pf.json()
    assert body_pf["triggered"] is True
    assert body_pf["max_mb"] == 150


# ---------------------------------------------------------------------------
# 5. Node.js vm UI test for inventory badge, station 💾N badge & manual button
# ---------------------------------------------------------------------------
def test_web_ui_offline_cache_badge_station_counts_and_prefetch_button_node() -> None:
    html = WEB_INDEX_PATH.read_text(encoding="utf-8")
    assert 'id="offlineCacheBadge"' in html
    assert 'id="btnOfflinePrefetch"' in html
    assert "grid-template-columns: repeat(4, minmax(0, 1fr));" in html

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    inline_js = "\n".join(scripts)

    node_script = r"""
const vm = require("vm");
const INLINE_JS = process.env.INLINE_JS;

function makeEl(id) {
  return {
    id,
    textContent: "",
    innerHTML: "",
    value: "",
    disabled: false,
    style: {},
    children: [],
    className: "",
    listeners: {},
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
    appendChild(child) { this.children.push(child); },
    setAttribute() {},
    async trigger(ev) {
      for (const fn of this.listeners[ev] || []) {
        await fn({ target: this, preventDefault() {} });
      }
    },
  };
}

(async () => {
  const els = {};
  const getEl = (id) => (els[id] ||= makeEl(id));
  const calls = [];

  const sandbox = {
    console,
    URL,
    JSON,
    Math,
    Date,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Set,
    Map,
    Promise,
    Error,
    AbortController,
    encodeURIComponent,
    setTimeout,
    clearTimeout,
    setInterval: () => 999,
    clearInterval: () => {},
    navigator: {},
    location: { origin: "http://127.0.0.1:8000", href: "http://127.0.0.1:8000/" },
    document: {
      hidden: false,
      visibilityState: "visible",
      getElementById: getEl,
      createElement: () => makeEl("dyn"),
      addEventListener() {},
      head: { appendChild() {} },
    },
    fetch: async (url, opts = {}) => {
      const method = opts.method || "GET";
      const body = opts.body ? JSON.parse(opts.body) : null;
      calls.push({ url, method, body });
      if (url === "/health") {
        return { ok: true, status: 200, json: async () => ({ status: "ok", mpv_available: true, audio_stream_available: true }) };
      }
      if (url === "/stations") {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            stations: [
              { station_id: "fast_furious_drive", name: "ワイスピ・ドライブ", vibe: "夜ドライブ", candidate_count: 30, offline_cached_count: 8 },
              { station_id: "edm_dance_party", name: "ブチ上げ 4つ打ち", vibe: "フェス", candidate_count: 25, offline_cached_count: 5 },
            ],
          }),
        };
      }
      if (url === "/api/offline-cache/status") {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            total_tracks: 24,
            total_mb: 86,
            max_mb: 150,
            prefetching: false,
            by_station: { fast_furious_drive: 8, edm_dance_party: 5 },
          }),
        };
      }
      if (url === "/api/offline-cache/prefetch") {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            total_tracks: 24,
            total_mb: 86,
            max_mb: 150,
            prefetching: true,
            triggered: true,
            by_station: { fast_furious_drive: 8, edm_dance_party: 5 },
          }),
        };
      }
      if (url === "/api/local-player/state") {
        return { ok: true, status: 200, json: async () => ({ mpv_available: true, active: false, stopped: true, paused: false, station_id: "fast_furious_drive", queue_preview: [] }) };
      }
      return { ok: true, status: 200, json: async () => ({ playlists: [], updates: 0, layers: [], axes: [] }) };
    },
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(INLINE_JS + "\n;globalThis.__exp = { el };", sandbox);
  await new Promise((r) => setTimeout(r, 40));

  const { el } = sandbox.__exp;
  if (el.offlineCacheBadge.textContent !== "💾 24曲 / 86MB") {
    throw new Error("Unexpected offlineCacheBadge: " + el.offlineCacheBadge.textContent);
  }
  const btnTexts = el.stationRow.children.map((c) => c.textContent);
  if (!btnTexts.some((t) => t.includes("💾8")) || !btnTexts.some((t) => t.includes("💾5"))) {
    throw new Error("Station cache badges missing: " + JSON.stringify(btnTexts));
  }

  await el.btnOfflinePrefetch.trigger("click");
  await new Promise((r) => setTimeout(r, 15));
  const pfCall = calls.find((c) => c.url === "/api/offline-cache/prefetch" && c.method === "POST");
  if (!pfCall || pfCall.body.station_id !== "fast_furious_drive") {
    throw new Error("Expected POST /api/offline-cache/prefetch, got: " + JSON.stringify(pfCall));
  }
  if (!el.offlineCacheBadge.textContent.includes("補充中")) {
    throw new Error("Expected prefetching indicator in badge: " + el.offlineCacheBadge.textContent);
  }
  console.log("OK");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    env = dict(os.environ)
    env["INLINE_JS"] = inline_js
    proc = subprocess.run(["node", "-e", node_script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Dynamic per-track preemption & active station priority synchronization
# ---------------------------------------------------------------------------
def test_prefetch_worker_preempts_immediately_when_active_station_switches_mid_sweep(tmp_path: Path) -> None:
    cache_dir = tmp_path / "preempt_cache"
    downloaded_order: list[str] = []

    def fake_extract(vid: str) -> CachedAudioStream | None:
        return CachedAudioStream(
            video_id=vid,
            url=f"https://cdn.example/{vid}.m4a",
            mime_type="audio/mp4",
            expires_at=time.time() + 1800,
        )

    resolver = AudioStreamResolver(extractor=fake_extract)
    rt_holder: dict[str, Any] = {}
    switched = {"done": False}

    def fake_downloader(stream: CachedAudioStream, part_path: Path) -> int:
        data = (f"PREEMPT:{stream.video_id}" * 32).encode("utf-8")
        part_path.write_bytes(data)
        downloaded_order.append(stream.video_id)
        # Immediately after download #1 (from pes_passion_groove), user switches to fast_furious_drive
        if len(downloaded_order) == 1 and not switched["done"]:
            switched["done"] = True
            rt_holder["rt"]._touch_station_access("fast_furious_drive")
        return len(data)

    cache = OfflineAudioCache(cache_dir=cache_dir, audio_resolver=resolver, downloader=fake_downloader)
    app = create_app(
        db_path=tmp_path / "radio.db",
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models",
        auto_dig=False,
        audio_resolver=resolver,
        audio_cache=cache,
        auto_prefetch=False,
    )
    rt = app.state.runtime
    rt_holder["rt"] = rt
    db: RadioDatabase = rt.db

    for i in range(12):
        db.upsert_track(
            "pes_passion_groove",
            TrackEntity.build(artist=f"PES Artist {i}", title=f"PES Song {i}", video_id=f"PES_VID_{i:02d}", source="watch_playlist"),
        )
        db.upsert_track(
            "fast_furious_drive",
            TrackEntity.build(artist=f"FF Artist {i}", title=f"FF Song {i}", video_id=f"FFD_VID_{i:02d}", source="watch_playlist"),
        )

    rt._touch_station_access("pes_passion_groove")
    added = rt.prefetch_worker.run_once()
    assert added >= 11
    # Track 1 came from pes_passion_groove; tracks 2..11 (10 tracks) must ALL come from fast_furious_drive
    assert downloaded_order[0].startswith("PES_VID_")
    assert len(downloaded_order) >= 11
    assert all(vid.startswith("FFD_VID_") for vid in downloaded_order[1:11]), (
        f"Expected 10 consecutive fast_furious_drive tracks right after switch, got: {downloaded_order[:12]}"
    )


def test_prefetch_endpoint_and_local_player_sync_active_station_priority(tmp_path: Path) -> None:
    cache_dir = tmp_path / "sync_cache"
    resolver = AudioStreamResolver(
        extractor=lambda vid: CachedAudioStream(
            video_id=vid,
            url=f"https://cdn.example/{vid}.m4a",
            mime_type="audio/mp4",
            expires_at=time.time() + 1800,
        )
    )
    downloaded_order: list[str] = []

    def fake_downloader(stream: CachedAudioStream, part_path: Path) -> int:
        data = (f"SYNC:{stream.video_id}" * 16).encode("utf-8")
        part_path.write_bytes(data)
        downloaded_order.append(stream.video_id)
        return len(data)

    cache = OfflineAudioCache(cache_dir=cache_dir, audio_resolver=resolver, downloader=fake_downloader)
    sock_path = tmp_path / "mpv_sync.sock"
    ipc = _FakeMpvIPCServer(sock_path)

    def _connect(path: Path) -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(path))
        s.settimeout(0.2)
        return s

    mpv = MpvLocalPlayer(
        audio_resolver=resolver,
        audio_cache=cache,
        socket_path=sock_path,
        ipc_connector=_connect,
        spawn_process=False,
    )
    app = create_app(
        db_path=tmp_path / "radio.db",
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models",
        auto_dig=False,
        audio_resolver=resolver,
        audio_cache=cache,
        mpv_player=mpv,
        auto_prefetch=False,
    )
    rt = app.state.runtime
    db: RadioDatabase = rt.db
    for i in range(10):
        db.upsert_track(
            "pes_passion_groove",
            TrackEntity.build(artist=f"PES A{i}", title=f"PES T{i}", video_id=f"P_SYNC_{i:02d}", source="watch_playlist"),
        )
        db.upsert_track(
            "fast_furious_drive",
            TrackEntity.build(artist=f"FF A{i}", title=f"FF T{i}", video_id=f"F_SYNC_{i:02d}", source="watch_playlist"),
        )
        db.upsert_track(
            "edm_dance_party",
            TrackEntity.build(artist=f"EDM A{i}", title=f"EDM T{i}", video_id=f"E_SYNC_{i:02d}", source="watch_playlist"),
        )

    client = TestClient(app)
    try:
        rt._touch_station_access("pes_passion_groove")
        assert rt.build_offline_prefetch_plan()[0] == ("pes_passion_groove", 10)

        # POST /api/offline-cache/prefetch with station_id immediately promotes fast_furious_drive
        resp_pf = client.post("/api/offline-cache/prefetch", json={"station_id": "fast_furious_drive"})
        assert resp_pf.status_code == 200
        body_pf = resp_pf.json()
        assert body_pf["triggered"] is True
        assert body_pf["active_station_id"] == "fast_furious_drive"
        assert rt.prefetch_worker.get_active_station_id() == "fast_furious_drive"
        assert rt.build_offline_prefetch_plan()[0] == ("fast_furious_drive", 10)

        # Stop background thread spawned by force_start before verifying /play and /next sync deterministically
        rt.prefetch_worker.stop()
        assert _wait_until(lambda: not rt.prefetch_worker.is_prefetching)
        if downloaded_order:
            assert downloaded_order[0].startswith("F_SYNC_")

        # POST /api/local-player/play syncs active_station_id to edm_dance_party
        resp_play = client.post("/api/local-player/play", json={"station_id": "edm_dance_party"})
        assert resp_play.status_code == 200
        assert rt.prefetch_worker.get_active_station_id() == "edm_dance_party"
        assert rt.build_offline_prefetch_plan()[0] == ("edm_dance_party", 10)

        # POST /api/local-player/next syncs active_station_id to ukg_bass_bounce
        resp_next = client.post("/api/local-player/next", json={"station_id": "ukg_bass_bounce", "event_type": "SKIP"})
        assert resp_next.status_code == 200
        assert rt.prefetch_worker.get_active_station_id() == "ukg_bass_bounce"
        assert rt.build_offline_prefetch_plan()[0] == ("ukg_bass_bounce", 10)
    finally:
        rt.prefetch_worker.stop()
        mpv.shutdown()
        ipc.close()


def test_offline_failover_never_switches_to_other_station_and_retries_two_same_station_candidates(
    tmp_path: Path,
) -> None:
    """When fast_furious_drive has 0 cached tracks and online resolve fails:
    1) Try initial + up to 2 alternate candidates from fast_furious_drive.
    2) Never switch to pes_passion_groove even if pes_passion_groove has cached files.
    3) Stop cleanly with error_message when all retries fail and station cache is empty.
    4) If a same-station retry candidate succeeds online, play it without stopping.
    """
    cache_dir = tmp_path / "no_cross_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for vid in ("PES_CACHE_01", "PES_CACHE_02"):
        (cache_dir / f"{vid}.m4a").write_bytes(b"CACHED_PES_AUDIO_" * 50)

    resolve_calls: list[str] = []
    mode: dict[str, Any] = {"succeed_vids": set()}

    def fake_extract(vid: str) -> CachedAudioStream | None:
        resolve_calls.append(vid)
        if vid in mode["succeed_vids"]:
            return CachedAudioStream(
                video_id=vid,
                url=f"https://cdn.example/{vid}.m4a",
                mime_type="audio/mp4",
                expires_at=time.time() + 1800,
            )
        return None

    resolver = AudioStreamResolver(extractor=fake_extract)
    cache = OfflineAudioCache(cache_dir=cache_dir, audio_resolver=resolver)
    sock_path = tmp_path / "mpv_no_cross.sock"
    ipc = _FakeMpvIPCServer(sock_path)

    def _connect(path: Path) -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(str(path))
        s.settimeout(0.2)
        return s

    mpv = MpvLocalPlayer(
        audio_resolver=resolver,
        audio_cache=cache,
        socket_path=sock_path,
        ipc_connector=_connect,
        spawn_process=False,
    )
    app = create_app(
        db_path=tmp_path / "radio.db",
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models",
        auto_dig=False,
        audio_resolver=resolver,
        audio_cache=cache,
        mpv_player=mpv,
        auto_prefetch=False,
    )
    rt = app.state.runtime
    db: RadioDatabase = rt.db

    for idx in range(1, 5):
        db.upsert_track(
            "fast_furious_drive",
            TrackEntity.build(
                artist=f"FF Offline Artist {idx}",
                title=f"FF Offline Song {idx}",
                video_id=f"FF_OFF_{idx:02d}",
                duration_seconds=185,
                source="watch_playlist",
            ),
        )
    for idx in range(1, 3):
        db.upsert_track(
            "pes_passion_groove",
            TrackEntity.build(
                artist=f"PES Cached Artist {idx}",
                title=f"PES Cached Song {idx}",
                video_id=f"PES_CACHE_{idx:02d}",
                duration_seconds=195,
                source="watch_playlist",
            ),
        )

    try:
        # Provider itself MUST return empty for fast_furious_drive (never cross-station pes_passion_groove)
        assert rt._mpv_cached_fallback_tracks("fast_furious_drive", set()) == []

        # Scenario A: all online resolves fail -> tries 3 distinct FF tracks, NEVER loads PES cache, stops cleanly
        st_a = mpv.play("fast_furious_drive")
        assert len(resolve_calls) == 3, f"Expected initial + 2 retries (3 total), got {resolve_calls}"
        assert len(set(resolve_calls)) == 3
        assert all(vid.startswith("FF_OFF_") for vid in resolve_calls)
        assert ipc.get_commands("loadfile") == []
        assert st_a["station_id"] == "fast_furious_drive"
        assert st_a["stopped"] is True
        assert st_a["active"] is False
        assert st_a["error_message"]

        # Scenario B: 1st resolve fails, 2nd same-station candidate succeeds online -> plays seamlessly
        resolve_calls.clear()
        mode["succeed_vids"] = {"FF_OFF_02", "FF_OFF_03", "FF_OFF_04"}
        st_b = mpv.play(
            "fast_furious_drive",
            track={
                "track_id": "trk_ff_initial",
                "video_id": "FF_OFF_01",
                "artist": "FF Offline Artist 1",
                "title": "FF Offline Song 1",
                "duration_seconds": 185,
            },
        )
        assert resolve_calls[0] == "FF_OFF_01"
        assert st_b["track"] is not None
        recovered_vid = st_b["track"]["video_id"]
        assert recovered_vid.startswith("FF_OFF_") and recovered_vid != "FF_OFF_01"
        assert resolve_calls[1] == recovered_vid
        assert _wait_until(lambda: len(ipc.get_commands("loadfile")) == 1)
        loads = ipc.get_commands("loadfile")
        assert recovered_vid in loads[0][1]
        assert st_b["station_id"] == "fast_furious_drive"
        assert st_b["active"] is True
        assert st_b["stopped"] is False
        assert st_b["error_message"] is None
    finally:
        rt.prefetch_worker.stop()
        mpv.shutdown()
        ipc.close()


def test_offline_cache_get_cached_path_refreshes_lru_mtime(tmp_path: Path) -> None:
    cache_dir = tmp_path / "lru_touch"
    chunk = b"x" * 4500

    resolver = AudioStreamResolver(
        extractor=lambda vid: CachedAudioStream(
            video_id=vid,
            url=f"https://cdn.example/{vid}.m4a",
            mime_type="audio/mp4",
        )
    )
    cache = OfflineAudioCache(
        cache_dir=cache_dir,
        audio_resolver=resolver,
        max_mb=0.01,
        downloader=lambda _s, part: (part.write_bytes(chunk), len(chunk))[1],
    )
    p_old = cache.download_track("LRU_OLD_01", station_id="s1")
    p_new = cache.download_track("LRU_NEW_02", station_id="s1")
    assert p_old is not None and p_new is not None
    os.utime(p_old, (1000, 1000))
    os.utime(p_new, (2000, 2000))

    # Existence check via has_cached must NOT disturb mtime
    assert cache.has_cached("LRU_OLD_01") is True
    assert int(p_old.stat().st_mtime) == 1000

    # Playback/serve hit via get_cached_path MUST refresh mtime -> LRU_NEW_02 becomes oldest!
    hit = cache.get_cached_path("LRU_OLD_01")
    assert hit is not None
    assert hit.stat().st_mtime > 2000

    p_third = cache.download_track("LRU_NEW_03", station_id="s1")
    assert p_third is not None
    assert cache.get_cached_path("LRU_OLD_01") is not None
    assert cache.get_cached_path("LRU_NEW_02") is None
    assert cache.get_cached_path("LRU_NEW_03") is not None


def test_purge_blocked_noise_unheard_and_next_queue_all_stations(tmp_path: Path) -> None:
    db_path = tmp_path / "radio_noise.db"
    app = create_app(
        db_path=db_path,
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models_noise",
        auto_dig=False,
        auto_prefetch=False,
    )
    rt = app.state.runtime
    db: RadioDatabase = rt.db

    # Non-western_only station (mixed): lofi_jazz_sampling
    noise_tr = TrackEntity.build(
        artist="HIMEHINA",
        title="CARDIO DANCE FITNESS MIX",
        video_id="NOISE_UNHEARD_1",
        duration_seconds=180,
        source="watch_playlist",
    )
    clean_tr = TrackEntity.build(
        artist="Uyama Hiroto",
        title="Ribbon in the Sea",
        video_id="CLEAN_UNHEARD_1",
        duration_seconds=210,
        source="watch_playlist",
    )
    db.upsert_track("lofi_jazz_sampling", noise_tr)
    db.upsert_track("lofi_jazz_sampling", clean_tr)

    # 1. next_queue() filters blocked noise even before reload_stations() purges it
    queued = rt.next_queue("lofi_jazz_sampling", count=5)
    vids_queued = [q["video_id"] for q in queued]
    assert "CLEAN_UNHEARD_1" in vids_queued
    assert "NOISE_UNHEARD_1" not in vids_queued

    # 2. reload_stations() invokes purge_blocked_noise_unheard() across all stations
    rt.reload_stations()
    remaining_ids = {t.video_id for t in db.get_eligible_candidates("lofi_jazz_sampling", 10_000_000)}
    assert "CLEAN_UNHEARD_1" in remaining_ids
    assert "NOISE_UNHEARD_1" not in remaining_ids


