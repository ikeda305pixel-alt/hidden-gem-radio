"""Server-side native mpv audio playback controller over UNIX domain socket JSON IPC.

Designed for Termux (Android / Python 3.14 / ARM64) so continuous background playback
runs natively inside Termux without Android Brave's background autoplay restrictions.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.adapters.audio_stream import AudioStreamResolver

if TYPE_CHECKING:
    from src.adapters.audio_cache import OfflineAudioCache

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_MPV_ERRORS = 5
MAX_ONLINE_RESOLVE_RETRIES = 2
MAX_UNIX_SOCKET_PATH_BYTES = 96
TERMUX_AO_PRIORITY = "audiotrack,opensles,aaudio,pulse"
STALL_FREEZE_TIMEOUT_SEC = 12.0
_PR_SET_PDEATHSIG = 1


def _set_pdeathsig_sigterm() -> None:
    """Ask Linux/Android kernel to send SIGTERM to child mpv if parent Python process dies."""
    if not sys.platform.startswith("linux"):
        return
    with suppress(Exception):
        for lib_name in ("libc.so.6", "libc.so"):
            try:
                libc = ctypes.CDLL(lib_name, use_errno=True)
                libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
                return
            except OSError:
                continue


def _normalize_unix_socket_path(raw_path: Path | str | None, instance_id: int) -> Path:
    """Resolve absolute socket path and guard against the 108-byte AF_UNIX path limit."""
    if raw_path is not None:
        resolved = Path(raw_path).resolve()
    else:
        resolved = (Path(tempfile.gettempdir()) / f"hgr_mpv_{instance_id}.sock").resolve()
    if len(str(resolved).encode("utf-8")) >= MAX_UNIX_SOCKET_PATH_BYTES:
        fallback = (Path(tempfile.gettempdir()) / "hgr_mpv.sock").resolve()
        logger.warning(
            "mpv socket path %s exceeds %d bytes; falling back to %s",
            resolved,
            MAX_UNIX_SOCKET_PATH_BYTES,
            fallback,
        )
        return fallback
    return resolved


class MpvLocalPlayer:
    """Controls a background `mpv --idle=yes` daemon via UNIX socket JSON IPC."""

    def __init__(
        self,
        *,
        audio_resolver: AudioStreamResolver | None = None,
        audio_cache: OfflineAudioCache | None = None,
        next_tracks_provider: Callable[[str, int, set[str]], list[dict[str, Any]]] | None = None,
        cached_tracks_provider: Callable[[str, set[str]], list[tuple[str, dict[str, Any]]]] | None = None,
        feedback_recorder: Callable[[str, dict[str, Any], str, float | None, float | None], Any] | None = None,
        on_track_consumed: Callable[[str, str], None] | None = None,
        socket_path: Path | str | None = None,
        api_base_url: str | None = None,
        ipc_connector: Callable[[Path], socket.socket] | None = None,
        spawn_process: bool = True,
        stall_timeout_sec: float = STALL_FREEZE_TIMEOUT_SEC,
        stall_poll_interval_sec: float = 1.0,
    ) -> None:
        self.audio_resolver = audio_resolver or AudioStreamResolver()
        self.audio_cache = audio_cache
        self._next_tracks_provider = next_tracks_provider
        self._cached_tracks_provider = cached_tracks_provider
        self._feedback_recorder = feedback_recorder
        self._on_track_consumed = on_track_consumed
        port = os.environ.get("PORT", "8000").strip() or "8000"
        self.api_base_url = (api_base_url or f"http://127.0.0.1:{port}").rstrip("/")
        self._custom_ipc_connector = ipc_connector
        self._spawn_process = spawn_process
        self.socket_path = _normalize_unix_socket_path(socket_path, id(self))
        self._stall_timeout_sec = max(0.05, float(stall_timeout_sec))
        self._stall_poll_interval_sec = max(0.02, float(stall_poll_interval_sec))

        self._control_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._send_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._reader_thread: threading.Thread | None = None
        self._reader_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._watchdog_stop = threading.Event()
        self._req_id = 0
        self._pending_lock = threading.Lock()
        self._pending_replies: dict[int, tuple[threading.Event, dict[str, Any]]] = {}

        # Playback state: ALWAYS starts stopped (never auto-plays on server startup)
        self._active = False
        self._user_stopped = True
        self._paused = False
        self._muted = False
        self._station_id: str | None = None
        self._current_track: dict[str, Any] | None = None
        self._queue_preview: list[dict[str, Any]] = []
        self._position_sec: float = 0.0
        self._duration_sec: float = 0.0
        self._load_generation: int = 0
        self._consecutive_errors: int = 0
        self._retried_error_vids: set[str] = set()
        self._stall_retries_by_video: dict[str, int] = {}
        self._pending_resume_seek_sec: float | None = None
        self._last_progress_mono: float = 0.0
        self._last_observed_pos: float = -1.0
        self._stall_triggered_gen: int = -1
        self._error_message: str | None = None
        self._last_stop_reason: str | None = None
        self._shutdown_called = False

        atexit.register(self.shutdown)

    def is_available(self) -> bool:
        """Return True if a custom IPC connector is injected or `mpv` binary is on PATH."""
        if self._custom_ipc_connector is not None:
            return True
        return shutil.which("mpv") is not None

    def get_state(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "mpv_available": self.is_available(),
                "active": self._active,
                "stopped": self._user_stopped,
                "station_id": self._station_id,
                "track": dict(self._current_track) if self._current_track else None,
                "paused": self._paused,
                "muted": self._muted,
                "position_sec": round(float(self._position_sec), 2),
                "duration_sec": round(float(self._duration_sec), 2),
                "queue_preview": [dict(t) for t in self._queue_preview[:5]],
                "error_message": self._error_message,
                "last_stop_reason": self._last_stop_reason,
            }

    def _build_mpv_spawn_cmd(self) -> list[str]:
        return [
            "mpv",
            "--no-video",
            "--idle=yes",
            "--no-terminal",
            "--force-window=no",
            f"--ao={TERMUX_AO_PRIORITY}",
            "--cache=yes",
            "--demuxer-max-bytes=32MiB",
            "--demuxer-max-back-bytes=16MiB",
            "--demuxer-readahead-secs=300",
            "--stream-lavf-o=reconnect=1,reconnect_streamed=1,reconnect_delay_max=5",
            "--audio-stream-silence=no",
            f"--input-ipc-server={self.socket_path}",
        ]

    def _quit_stale_daemon_if_socket_exists(self) -> None:
        if not self.socket_path.exists():
            return
        with suppress(OSError):
            stale_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                stale_sock.settimeout(0.35)
                stale_sock.connect(str(self.socket_path))
                stale_sock.sendall(b'{"command":["quit"]}\n')
                time.sleep(0.08)
            finally:
                stale_sock.close()
        with suppress(OSError):
            self.socket_path.unlink()

    def _ensure_connected(self) -> bool:
        with self._state_lock:
            if self._sock is not None and self._reader_thread is not None and self._reader_thread.is_alive():
                return True
            if not self.is_available():
                return False

            self._close_socket_locked()
            self.socket_path.parent.mkdir(parents=True, exist_ok=True)

            if self._custom_ipc_connector is not None:
                sock = self._custom_ipc_connector(self.socket_path)
            else:
                if self._spawn_process and not self._spawn_mpv_daemon_locked():
                    return False
                sock = self._connect_unix_socket(self.socket_path, timeout_sec=4.0)
                if sock is None:
                    return False

            self._sock = sock
            self._reader_stop.clear()
            self._reader_thread = threading.Thread(
                target=self._ipc_reader_loop,
                args=(sock,),
                daemon=True,
                name="mpv-ipc-reader",
            )
            self._reader_thread.start()

            if self._watchdog_thread is None or not self._watchdog_thread.is_alive():
                self._watchdog_stop.clear()
                self._watchdog_thread = threading.Thread(
                    target=self._stall_watchdog_loop,
                    daemon=True,
                    name="mpv-stall-watchdog",
                )
                self._watchdog_thread.start()

        # Observe core properties asynchronously so get_state() never blocks
        for obs_id, prop in ((1, "time-pos"), (2, "duration"), (3, "pause"), (4, "mute")):
            self._send_command(["observe_property", obs_id, prop], wait_reply=False)
        return True

    def _stall_watchdog_loop(self) -> None:
        """Detect silent playback freezes (time-pos stagnant >= stall_timeout_sec) and auto-recover."""
        while not self._watchdog_stop.wait(timeout=self._stall_poll_interval_sec):
            trigger: tuple[int, str, dict[str, Any], float] | None = None
            now_mono = time.monotonic()
            with self._state_lock:
                if (
                    self._active
                    and not self._paused
                    and not self._user_stopped
                    and self._current_track is not None
                    and self._station_id is not None
                    and self._last_progress_mono > 0.0
                    and self._stall_triggered_gen != self._load_generation
                    and (now_mono - self._last_progress_mono) >= self._stall_timeout_sec
                ):
                    self._stall_triggered_gen = self._load_generation
                    last_pos = max(0.0, float(self._position_sec or 0.0))
                    trigger = (self._load_generation, self._station_id, dict(self._current_track), last_pos)

            if trigger is not None:
                gen, st_id, frozen_track, last_pos = trigger
                logger.warning(
                    "mpv silence-freeze detected (%.1fs stagnant on %s at %.1fs); recovering via refresh/skip",
                    self._stall_timeout_sec,
                    frozen_track.get("video_id"),
                    last_pos,
                )
                threading.Thread(
                    target=self._handle_stall_recovery,
                    args=(gen, st_id, frozen_track, last_pos),
                    daemon=True,
                    name="mpv-stall-recover",
                ).start()

    def _spawn_mpv_daemon_locked(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        self._quit_stale_daemon_if_socket_exists()

        cmd = self._build_mpv_spawn_cmd()
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform.startswith("linux"):
            popen_kwargs["preexec_fn"] = _set_pdeathsig_sigterm

        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            logger.warning("Failed to spawn mpv (%s): %s", cmd, exc)
            return False

        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                logger.warning("mpv exited immediately with rc=%s", proc.returncode)
                return False
            if self.socket_path.exists():
                self._proc = proc
                return True
            time.sleep(0.05)

        if proc.poll() is None:
            self._proc = proc
            return True
        return False

    @staticmethod
    def _connect_unix_socket(sock_path: Path, timeout_sec: float = 4.0) -> socket.socket | None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if sock_path.exists():
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    s.connect(str(sock_path))
                    s.settimeout(0.5)
                    return s
                except OSError:
                    s.close()
            time.sleep(0.05)
        return None

    def _send_command(
        self,
        command: list[Any],
        *,
        wait_reply: bool = False,
        timeout_sec: float = 2.0,
    ) -> dict[str, Any] | None:
        with self._state_lock:
            sock = self._sock
        if sock is None:
            return None

        with self._pending_lock:
            self._req_id += 1
            req_id = self._req_id
            ev = threading.Event()
            reply_box: dict[str, Any] = {}
            if wait_reply:
                self._pending_replies[req_id] = (ev, reply_box)

        payload = (json.dumps({"command": command, "request_id": req_id}) + "\n").encode("utf-8")
        try:
            with self._send_lock:
                sock.sendall(payload)
        except OSError as exc:
            logger.warning("mpv IPC send failed for %s: %s", command[0] if command else "?", exc)
            if wait_reply:
                with self._pending_lock:
                    self._pending_replies.pop(req_id, None)
            return None

        if not wait_reply:
            return None

        ev.wait(timeout=timeout_sec)
        with self._pending_lock:
            self._pending_replies.pop(req_id, None)
        return reply_box if reply_box else None

    def _ipc_reader_loop(self, sock: socket.socket) -> None:
        buf = b""
        while not self._reader_stop.is_set():
            try:
                chunk = sock.recv(4096)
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
                try:
                    msg = json.loads(line.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    self._handle_ipc_message(msg)

    def _handle_ipc_message(self, msg: dict[str, Any]) -> None:
        req_id = msg.get("request_id")
        if isinstance(req_id, int):
            with self._pending_lock:
                waiter = self._pending_replies.get(req_id)
                if waiter is not None:
                    ev, box = waiter
                    box.update(msg)
                    ev.set()

        event = msg.get("event")
        if event == "property-change":
            name = msg.get("name")
            data = msg.get("data")
            with self._state_lock:
                if name == "time-pos" and isinstance(data, (int, float)):
                    new_pos = max(0.0, float(data))
                    self._position_sec = new_pos
                    if self._last_observed_pos < 0.0 or new_pos > self._last_observed_pos + 0.05:
                        self._last_observed_pos = new_pos
                        self._last_progress_mono = time.monotonic()
                    if self._position_sec > 0.3:
                        self._consecutive_errors = 0
                elif name == "duration" and isinstance(data, (int, float)) and data > 0:
                    self._duration_sec = float(data)
                elif name == "pause" and isinstance(data, bool):
                    self._paused = data
                    if not data:
                        self._last_progress_mono = time.monotonic()
                elif name == "mute" and isinstance(data, bool):
                    self._muted = data
            return

        if event == "file-loaded":
            seek_target: float | None = None
            with self._state_lock:
                if (
                    self._active
                    and not self._user_stopped
                    and self._pending_resume_seek_sec is not None
                    and self._pending_resume_seek_sec > 1.0
                ):
                    seek_target = self._pending_resume_seek_sec
                    self._pending_resume_seek_sec = None
            if seek_target is not None:
                self._send_command(["seek", seek_target, "absolute"], wait_reply=False)
            return

        if event == "end-file":
            reason = str(msg.get("reason") or "").strip().lower()
            with self._state_lock:
                gen = self._load_generation
                stopped = self._user_stopped
                active = self._active
                paused = self._paused
                ended_track = dict(self._current_track) if self._current_track else None
                station_id = self._station_id
                pos_sec = self._position_sec
                dur_sec = self._duration_sec

            if stopped or not active or paused:
                # Hard stop & pause lock: NEVER advance, retry, or record COMPLETE while stopped or paused
                return

            if reason == "eof" and station_id and ended_track:
                threading.Thread(
                    target=self._handle_eof_advance,
                    args=(gen, station_id, ended_track, pos_sec, dur_sec),
                    daemon=True,
                    name="mpv-eof-advance",
                ).start()
            elif reason == "error" and station_id:
                threading.Thread(
                    target=self._handle_error_retry,
                    args=(gen, station_id, ended_track, pos_sec),
                    daemon=True,
                    name="mpv-error-retry",
                ).start()

    def _resolve_stream_info(
        self,
        video_id: str,
        *,
        force_refresh: bool = False,
    ) -> tuple[str | None, dict[str, str], bool]:
        # Local-First: play cached offline audio file directly without touching network / yt-dlp
        if self.audio_cache is not None and not force_refresh:
            local_path = self.audio_cache.get_cached_path(video_id)
            if local_path is not None:
                return str(local_path), {}, True

        # Stream fallback: resolve direct URL + http_headers via AudioStreamResolver
        if self.audio_resolver.is_available():
            try:
                stream = self.audio_resolver.resolve(video_id, force_refresh=force_refresh)
            except Exception as exc:  # noqa: BLE001
                logger.debug("AudioStreamResolver error for %s: %s", video_id, exc)
                return None, {}, False
            if stream is not None and stream.url:
                return stream.url, dict(stream.http_headers or {}), False
            return None, {}, False
        return f"{self.api_base_url}/api/audio/{video_id}", {}, False

    def _pick_offline_fallback_track(
        self,
        station_id: str,
        exclude_ids: set[str],
    ) -> tuple[str, dict[str, Any]] | None:
        """Select a cached unheard track strictly within the current station (never cross-station)."""
        if self.audio_cache is None:
            return None
        if self._cached_tracks_provider is not None:
            try:
                cands = self._cached_tracks_provider(station_id, exclude_ids) or []
            except Exception as exc:  # noqa: BLE001
                logger.debug("Cached fallback provider failed: %s", exc)
                cands = []
            for fb_sid, fb_track in cands:
                if str(fb_sid) != str(station_id):
                    continue
                fb_vid = str(fb_track.get("video_id") or "").strip()
                fb_tid = str(fb_track.get("track_id") or "").strip()
                if not fb_vid or fb_vid in exclude_ids or fb_tid in exclude_ids:
                    continue
                if self.audio_cache.get_cached_path(fb_vid) is not None:
                    return fb_sid, fb_track

        with self._state_lock:
            for cand in self._queue_preview:
                c_vid = str(cand.get("video_id") or "").strip()
                c_tid = str(cand.get("track_id") or "").strip()
                if not c_vid or c_vid in exclude_ids or c_tid in exclude_ids:
                    continue
                if self.audio_cache.get_cached_path(c_vid) is not None:
                    return station_id, dict(cand)
        return None

    def _apply_http_headers_to_mpv(self, headers: dict[str, str]) -> None:
        if not headers:
            return
        ua = None
        extra_fields: list[str] = []
        for k, v in headers.items():
            key_clean = str(k).strip()
            val_clean = str(v).strip()
            if not key_clean or not val_clean:
                continue
            if key_clean.lower() == "user-agent":
                ua = val_clean
            elif key_clean.lower() in {"referer", "origin", "cookie"}:
                extra_fields.append(f"{key_clean}: {val_clean}")
        if ua:
            self._send_command(["set_property", "user-agent", ua], wait_reply=False)
        if extra_fields:
            self._send_command(["set_property", "http-header-fields", extra_fields], wait_reply=False)

    def _load_track_internal(
        self,
        station_id: str,
        track: dict[str, Any],
        *,
        expected_gen: int,
        force_refresh: bool = False,
        start_sec: float | None = None,
    ) -> bool:
        vid = str(track.get("video_id") or "").strip()
        if not vid:
            return False
        if not self._ensure_connected():
            return False

        # Resolve local cache or stream URL outside control_lock so stop() is never blocked by yt-dlp latency
        target_url, http_headers, is_local = self._resolve_stream_info(vid, force_refresh=force_refresh)
        resume_pos = float(start_sec) if (start_sec is not None and float(start_sec) > 1.0) else None

        # On resolution failure: try up to 2 alternate candidates from the SAME station,
        # then same-station offline cache, else stop safely without switching stations.
        if target_url is None:
            tried_ids = {x for x in (vid, str(track.get("track_id") or "")) if x}
            for _ in range(MAX_ONLINE_RESOLVE_RETRIES):
                with self._state_lock:
                    if self._user_stopped or not self._active or self._load_generation != expected_gen:
                        return False
                alt_track = self._pick_next_track(station_id, tried_ids, allow_empty_fallback=False)
                if alt_track is None:
                    break
                alt_vid = str(alt_track.get("video_id") or "").strip()
                alt_tid = str(alt_track.get("track_id") or "").strip()
                if alt_vid:
                    tried_ids.add(alt_vid)
                if alt_tid:
                    tried_ids.add(alt_tid)
                if not alt_vid:
                    continue
                alt_url, alt_headers, alt_local = self._resolve_stream_info(alt_vid, force_refresh=False)
                if alt_url is not None:
                    logger.info(
                        "Stream resolve retry succeeded on same station %s: %s -> %s",
                        station_id,
                        vid,
                        alt_vid,
                    )
                    track = alt_track
                    target_url = alt_url
                    http_headers = alt_headers
                    is_local = alt_local
                    resume_pos = None
                    break

        if target_url is None:
            fb = self._pick_offline_fallback_track(station_id, tried_ids)
            if fb is not None and self.audio_cache is not None:
                fb_station_id, fb_track = fb
                if str(fb_station_id) == str(station_id):
                    fb_local = self.audio_cache.get_cached_path(str(fb_track.get("video_id") or ""))
                    if fb_local is not None:
                        logger.info(
                            "Offline failover: %s unresolvable -> playing cached %s (same station %s)",
                            vid,
                            fb_track.get("video_id"),
                            fb_station_id,
                        )
                        track = fb_track
                        target_url = str(fb_local)
                        http_headers = {}
                        is_local = True
                        resume_pos = None

        if target_url is None:
            with self._control_lock:
                with self._state_lock:
                    if self._user_stopped or not self._active or self._load_generation != expected_gen:
                        return False
                    self._active = False
                    self._user_stopped = True
                    self._paused = False
                    self._station_id = station_id
                    self._load_generation += 1
                    self._last_stop_reason = None
                    self._error_message = "再生URLの取得に失敗し、現在局のオフライン在庫もありません"
                self._send_command(["stop"], wait_reply=False)
            logger.warning(
                "Stopped playback on station %s: stream resolution failed after %d retries and offline cache is empty",
                station_id,
                MAX_ONLINE_RESOLVE_RETRIES,
            )
            return False

        with self._control_lock:
            with self._state_lock:
                # Stale generation or stop() arrived while resolving URL -> abort without sending loadfile!
                if self._user_stopped or not self._active or self._load_generation != expected_gen:
                    return False
                self._load_generation += 1
                self._station_id = station_id
                self._current_track = dict(track)
                self._active = True
                self._paused = False
                self._error_message = None
                self._position_sec = resume_pos if resume_pos is not None else 0.0
                self._duration_sec = float(track.get("duration_seconds") or 0.0)
                self._last_observed_pos = resume_pos if resume_pos is not None else 0.0
                self._last_progress_mono = time.monotonic()
                self._pending_resume_seek_sec = resume_pos

            if not is_local and http_headers:
                self._apply_http_headers_to_mpv(http_headers)
            self._send_command(["loadfile", target_url, "replace"], wait_reply=False)
            self._send_command(["set_property", "pause", False], wait_reply=False)

        self._refresh_queue_preview(station_id, exclude_track=track)
        return True

    def _refresh_queue_preview(self, station_id: str, *, exclude_track: dict[str, Any] | None = None) -> None:
        if self._next_tracks_provider is None:
            return
        exclude: set[str] = set()
        if exclude_track:
            for key in ("track_id", "video_id"):
                val = exclude_track.get(key)
                if val:
                    exclude.add(str(val))
        try:
            upcoming = self._next_tracks_provider(station_id, 4, exclude) or []
        except Exception as exc:  # noqa: BLE001
            logger.debug("mpv queue preview refresh failed: %s", exc)
            return
        with self._state_lock:
            self._queue_preview = list(upcoming)
        vids = [str(item.get("video_id") or "") for item in upcoming[:3] if item.get("video_id")]
        if vids:
            self.audio_resolver.prefetch_many(vids, limit=3)

    def _pick_next_track(
        self,
        station_id: str,
        exclude_ids: set[str],
        *,
        allow_empty_fallback: bool = True,
    ) -> dict[str, Any] | None:
        with self._state_lock:
            while self._queue_preview:
                cand = self._queue_preview.pop(0)
                if str(cand.get("video_id") or "") not in exclude_ids and str(cand.get("track_id") or "") not in exclude_ids:
                    return cand
        if self._next_tracks_provider is None:
            return None
        items = self._next_tracks_provider(station_id, 4, exclude_ids) or []
        if not items and allow_empty_fallback:
            # 1-track fallback: retry without exclude
            items = self._next_tracks_provider(station_id, 4, set()) or []
        if not items:
            return None
        with self._state_lock:
            self._queue_preview = list(items[1:])
        return items[0]

    def _handle_eof_advance(
        self,
        expected_gen: int,
        station_id: str,
        ended_track: dict[str, Any],
        pos_sec: float,
        dur_sec: float,
    ) -> None:
        with self._state_lock:
            if self._user_stopped or not self._active or self._paused or self._load_generation != expected_gen:
                return

        if self._feedback_recorder is not None:
            try:
                effective_dur = dur_sec if dur_sec > 0 else float(ended_track.get("duration_seconds") or 0.0) or None
                effective_pos = pos_sec if pos_sec > 0 else effective_dur
                self._feedback_recorder(station_id, ended_track, "COMPLETE", effective_pos, effective_dur)
            except Exception as exc:  # noqa: BLE001
                logger.warning("mpv COMPLETE feedback recording failed: %s", exc)

        # Free offline buffer slot immediately on COMPLETE
        ended_vid = str(ended_track.get("video_id") or "").strip()
        if self.audio_cache is not None and ended_vid:
            self.audio_cache.delete_track(ended_vid)
        if self._on_track_consumed is not None:
            with suppress(Exception):
                self._on_track_consumed(station_id, "COMPLETE")

        with self._state_lock:
            if self._user_stopped or not self._active or self._paused or self._load_generation != expected_gen:
                return

        exclude = {str(x) for x in (ended_track.get("track_id"), ended_track.get("video_id")) if x}
        next_tr = self._pick_next_track(station_id, exclude)
        if next_tr is not None:
            self._load_track_internal(station_id, next_tr, expected_gen=expected_gen)

    def _handle_stall_recovery(
        self,
        expected_gen: int,
        station_id: str,
        frozen_track: dict[str, Any] | None,
        last_pos: float,
    ) -> None:
        """Recover from 12s silence freeze: max 1 reload per video_id (preserving last_pos), then skip to next track."""
        frozen_vid = str(frozen_track.get("video_id") or "").strip() if frozen_track else ""
        should_retry_same = False
        with self._state_lock:
            if self._user_stopped or not self._active or self._paused or self._load_generation != expected_gen:
                return
            retries = self._stall_retries_by_video.get(frozen_vid, 0) if frozen_vid else 1
            if frozen_vid and retries < 1:
                self._stall_retries_by_video[frozen_vid] = retries + 1
                should_retry_same = True
            else:
                self._consecutive_errors += 1
                if self._consecutive_errors >= MAX_CONSECUTIVE_MPV_ERRORS:
                    logger.warning("mpv hit %d consecutive stall/errors; stopping safely", self._consecutive_errors)
                    self._active = False
                    self._user_stopped = True
                    self._last_stop_reason = None
                    self._error_message = "再生エラーが続いたため停止しました（通信状態を確認してください）"
                    return

        if should_retry_same and frozen_track is not None and frozen_vid:
            self.audio_resolver.invalidate(frozen_vid)
            self._load_track_internal(
                station_id,
                frozen_track,
                expected_gen=expected_gen,
                force_refresh=True,
                start_sec=(last_pos if last_pos > 1.0 else None),
            )
            return

        exclude = set()
        if frozen_track:
            exclude = {str(x) for x in (frozen_track.get("track_id"), frozen_track.get("video_id")) if x}
        fb = self._pick_offline_fallback_track(station_id, exclude)
        if fb is not None:
            fb_sid, fb_track = fb
            self._load_track_internal(fb_sid, fb_track, expected_gen=expected_gen)
            return
        next_tr = self._pick_next_track(station_id, exclude)
        if next_tr is not None:
            self._load_track_internal(station_id, next_tr, expected_gen=expected_gen)

    def _handle_error_retry(
        self,
        expected_gen: int,
        station_id: str,
        failed_track: dict[str, Any] | None,
        last_pos: float = 0.0,
    ) -> None:
        failed_vid = str(failed_track.get("video_id") or "").strip() if failed_track else ""
        should_retry_same = False
        with self._state_lock:
            if self._user_stopped or not self._active or self._paused or self._load_generation != expected_gen:
                return
            if failed_vid and failed_vid not in self._retried_error_vids:
                self._retried_error_vids.add(failed_vid)
                should_retry_same = True
            else:
                self._consecutive_errors += 1
                if self._consecutive_errors >= MAX_CONSECUTIVE_MPV_ERRORS:
                    logger.warning("mpv hit %d consecutive errors; stopping safely", self._consecutive_errors)
                    self._active = False
                    self._user_stopped = True
                    self._last_stop_reason = None
                    self._error_message = "再生エラーが続いたため停止しました（通信状態を確認してください）"
                    return

        exclude = set()
        if failed_track:
            exclude = {str(x) for x in (failed_track.get("track_id"), failed_track.get("video_id")) if x}

        if should_retry_same and failed_track is not None and failed_vid:
            # Prefer immediate offline failover if an uncached track fails and cached fallback exists
            is_cached = self.audio_cache is not None and self.audio_cache.has_cached(failed_vid)
            if not is_cached:
                fb = self._pick_offline_fallback_track(station_id, exclude)
                if fb is not None:
                    fb_sid, fb_track = fb
                    self._load_track_internal(fb_sid, fb_track, expected_gen=expected_gen)
                    return
            # Invalidate expired/403 signed URL cache and retry the same track once with force_refresh=True
            resume_pos = max(0.0, float(last_pos or 0.0))
            self.audio_resolver.invalidate(failed_vid)
            self._load_track_internal(
                station_id,
                failed_track,
                expected_gen=expected_gen,
                force_refresh=True,
                start_sec=(resume_pos if resume_pos > 1.0 else None),
            )
            return

        fb = self._pick_offline_fallback_track(station_id, exclude)
        if fb is not None:
            fb_sid, fb_track = fb
            self._load_track_internal(fb_sid, fb_track, expected_gen=expected_gen)
            return
        next_tr = self._pick_next_track(station_id, exclude)
        if next_tr is not None:
            self._load_track_internal(station_id, next_tr, expected_gen=expected_gen)

    def play(self, station_id: str, track: dict[str, Any] | None = None) -> dict[str, Any]:
        """Start or switch station playback on local mpv (clears stopped lock)."""
        with self._state_lock:
            was_stopped = self._user_stopped or not self._active
            station_changed = station_id != self._station_id
            resume_track = (
                dict(self._current_track)
                if (track is None and was_stopped and not station_changed and self._current_track)
                else None
            )
            self._user_stopped = False
            self._active = True
            self._paused = False
            self._error_message = None
            self._last_stop_reason = None
            self._consecutive_errors = 0
            self._retried_error_vids.clear()
            self._stall_retries_by_video.clear()
            self._station_id = station_id
            self._load_generation += 1
            op_gen = self._load_generation
            if station_changed:
                self._queue_preview = []

        target = track or resume_track
        if target is None:
            target = self._pick_next_track(station_id, set())
        if target is not None:
            self._load_track_internal(station_id, target, expected_gen=op_gen)
        return self.get_state()

    def stop(self, *, reason: str | None = None) -> dict[str, Any]:
        """Hard stop: silence mpv and lock out autonomous EOF/error transitions until explicit play()."""
        with self._control_lock:
            with self._state_lock:
                self._user_stopped = True
                self._active = False
                self._paused = False
                self._error_message = None
                self._last_stop_reason = (str(reason).strip() or None) if reason is not None else None
                self._load_generation += 1
                self._position_sec = 0.0
            self._send_command(["stop"], wait_reply=False)
        return self.get_state()

    def toggle_pause(self, station_id: str | None = None) -> dict[str, Any]:
        """Toggle pause/resume; if completely stopped, starts playback for current/given station."""
        with self._state_lock:
            is_stopped = self._user_stopped or not self._active
            target_station = station_id or self._station_id
            current_track = dict(self._current_track) if self._current_track else None

        if is_stopped:
            if target_station:
                return self.play(target_station, track=current_track)
            return self.get_state()

        with self._control_lock:
            with self._state_lock:
                if self._user_stopped or not self._active:
                    return self.get_state()
                self._paused = not self._paused
                new_paused = self._paused
                if not new_paused:
                    self._last_stop_reason = None
                    self._last_progress_mono = time.monotonic()
            self._send_command(["set_property", "pause", new_paused], wait_reply=False)
        return self.get_state()

    def next_track(self, *, event_type: str = "SKIP", station_id: str | None = None) -> dict[str, Any]:
        """Record SKIP or BAD and immediately advance to next track (respecting concurrent stop())."""
        ev = str(event_type or "SKIP").strip().upper()
        with self._control_lock:
            with self._state_lock:
                target_station = station_id or self._station_id
                station_changed = bool(target_station and target_station != self._station_id)
                prev_track = dict(self._current_track) if self._current_track else None
                pos_sec = self._position_sec
                dur_sec = self._duration_sec
                self._load_generation += 1
                op_gen = self._load_generation
                self._user_stopped = False
                self._active = bool(target_station)
                self._paused = False
                self._error_message = None
                self._last_stop_reason = None
                self._consecutive_errors = 0
                self._retried_error_vids.clear()
                if station_changed:
                    self._station_id = target_station
                    self._queue_preview = []
                if ev == "BAD":
                    self._queue_preview = []
            if ev == "BAD":
                # Silence audio IMMEDIATELY before recording feedback / loading next track
                self._send_command(["stop"], wait_reply=False)

        if target_station and prev_track and self._feedback_recorder is not None:
            try:
                self._feedback_recorder(target_station, prev_track, ev, pos_sec, dur_sec or None)
            except Exception as exc:  # noqa: BLE001
                logger.warning("mpv %s feedback recording failed: %s", ev, exc)

        # Free offline buffer slot immediately on BAD
        if ev == "BAD" and prev_track:
            prev_vid = str(prev_track.get("video_id") or "").strip()
            if self.audio_cache is not None and prev_vid:
                self.audio_cache.delete_track(prev_vid)
            if self._on_track_consumed is not None and target_station:
                with suppress(Exception):
                    self._on_track_consumed(target_station, "BAD")

        if not target_station:
            return self.get_state()

        # Re-verify stop() or another control action did NOT arrive during feedback recording!
        with self._state_lock:
            if self._user_stopped or not self._active or self._load_generation != op_gen:
                return self.get_state()

        exclude = set()
        if prev_track:
            exclude = {str(x) for x in (prev_track.get("track_id"), prev_track.get("video_id")) if x}
        next_tr = self._pick_next_track(target_station, exclude)
        if next_tr is not None:
            self._load_track_internal(target_station, next_tr, expected_gen=op_gen)
        else:
            self.stop()
        return self.get_state()

    def seek(self, position_sec: float) -> dict[str, Any]:
        pos = max(0.0, float(position_sec))
        with self._control_lock:
            with self._state_lock:
                self._position_sec = pos
                self._last_observed_pos = pos
                self._last_progress_mono = time.monotonic()
            self._send_command(["seek", pos, "absolute"], wait_reply=False)
        return self.get_state()

    def toggle_mute(self, muted: bool | None = None) -> dict[str, Any]:
        with self._control_lock:
            with self._state_lock:
                self._muted = (not self._muted) if muted is None else bool(muted)
                new_muted = self._muted
            self._send_command(["set_property", "mute", new_muted], wait_reply=False)
        return self.get_state()

    def _close_socket_locked(self) -> None:
        self._reader_stop.set()
        if self._sock is not None:
            with suppress(OSError):
                self._sock.shutdown(socket.SHUT_RDWR)
            with suppress(OSError):
                self._sock.close()
            self._sock = None

    def shutdown(self) -> None:
        """Cleanly terminate mpv subprocess and remove IPC socket so no orphaned audio survives."""
        with self._state_lock:
            if self._shutdown_called:
                return
            self._shutdown_called = True
            self._user_stopped = True
            self._active = False
            self._load_generation += 1
            self._watchdog_stop.set()

        with suppress(Exception):
            self._send_command(["quit"], wait_reply=False)

        with self._state_lock:
            self._close_socket_locked()
            proc = self._proc
            self._proc = None

        if proc is not None and proc.poll() is None:
            with suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.kill()
                with suppress(Exception):
                    proc.wait(timeout=1.0)

        if self.socket_path.exists():
            with suppress(OSError):
                self.socket_path.unlink()
