"""Local-first offline audio buffer with atomic `.part` writes, 150 MB LRU cap, and Plan A prefetch worker.

Uses Python standard library (`urllib.request`, `os.replace`, `threading`) and the existing
`AudioStreamResolver` so Termux (Android / Python 3.14 / ARM64) needs zero extra dependencies.
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from src.adapters.audio_stream import AudioStreamResolver, CachedAudioStream
from src.db import sanitize_video_id

logger = logging.getLogger(__name__)

DEFAULT_MAX_CACHE_MB = 150.0
DEFAULT_ACTIVE_STATION_TARGET = 10
DEFAULT_TOP_STATION_TARGET = 5
DEFAULT_TOP_STATIONS_COUNT = 3
DEFAULT_POLL_INTERVAL_SEC = 75.0
SUPPORTED_AUDIO_EXTS: tuple[str, ...] = (".m4a", ".opus", ".webm", ".ogg", ".mp3", ".mp4")
_EXT_BY_MIME: dict[str, str] = {
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "audio/webm": ".webm",
    "audio/opus": ".opus",
    "audio/ogg": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
}
_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36"
)


def _ext_from_stream(stream: CachedAudioStream) -> str:
    mime = (stream.mime_type or "").split(";", 1)[0].strip().lower()
    if mime in _EXT_BY_MIME:
        return _EXT_BY_MIME[mime]
    url_low = (stream.url or "").lower().split("?", 1)[0]
    for ext in SUPPORTED_AUDIO_EXTS:
        if url_low.endswith(ext):
            return ext
    return ".m4a"


def _resolve_max_mb(explicit_max_mb: float | None) -> float:
    if explicit_max_mb is not None:
        return max(0.001, float(explicit_max_mb))
    raw = os.environ.get("AUDIO_CACHE_MAX_MB", str(int(DEFAULT_MAX_CACHE_MB))).strip()
    try:
        parsed = float(raw)
    except ValueError:
        parsed = DEFAULT_MAX_CACHE_MB
    return max(1.0, parsed)


class OfflineAudioCache:
    """Manages `data/audio_cache/<video_id>.<ext>` with atomic saves, LRU eviction, and Plan A status."""

    def __init__(
        self,
        *,
        cache_dir: Path | str = Path("data/audio_cache"),
        audio_resolver: AudioStreamResolver | None = None,
        max_mb: float | None = None,
        downloader: Callable[[CachedAudioStream, Path], int] | None = None,
        download_timeout_sec: float = 20.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.audio_resolver = audio_resolver or AudioStreamResolver()
        self.max_mb = _resolve_max_mb(max_mb)
        self.max_bytes = max(1, int(self.max_mb * 1024 * 1024))
        self._custom_downloader = downloader
        self.download_timeout_sec = max(2.0, float(download_timeout_sec))

        self._lock = threading.RLock()
        self._video_station_hints: dict[str, str] = {}
        self.cleanup_stale_part_files()

    def cleanup_stale_part_files(self) -> int:
        """Delete leftover `.part` files from interrupted downloads on startup."""
        removed = 0
        with self._lock:
            if not self.cache_dir.exists():
                return 0
            for path in self.cache_dir.glob("*.part"):
                try:
                    path.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    continue
        if removed:
            logger.info("Cleaned up %d stale offline audio .part files", removed)
        return removed

    def _find_cached_file_locked(self, clean_vid: str) -> Path | None:
        for ext in SUPPORTED_AUDIO_EXTS:
            cand = self.cache_dir / f"{clean_vid}{ext}"
            if cand.is_file():
                try:
                    if cand.stat().st_size > 0:
                        return cand.resolve()
                except OSError:
                    continue
        return None

    def get_cached_path(self, video_id: str | None) -> Path | None:
        """Return absolute path to a valid cached audio file for video_id, or None (refreshes LRU mtime)."""
        clean_vid = sanitize_video_id(video_id)
        if not clean_vid:
            return None
        with self._lock:
            found = self._find_cached_file_locked(clean_vid)
            if found is not None:
                with suppress(OSError):
                    os.utime(found, None)
            return found

    def has_cached(self, video_id: str | None) -> bool:
        clean_vid = sanitize_video_id(video_id)
        if not clean_vid:
            return False
        with self._lock:
            return self._find_cached_file_locked(clean_vid) is not None

    def list_cached_video_ids(self) -> set[str]:
        """Return all valid non-empty cached video IDs (excluding `.part` files)."""
        result: set[str] = set()
        with self._lock:
            if not self.cache_dir.exists():
                return result
            for path in self.cache_dir.iterdir():
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
                    continue
                try:
                    if path.stat().st_size <= 0:
                        continue
                except OSError:
                    continue
                clean_vid = sanitize_video_id(path.stem)
                if clean_vid:
                    result.add(clean_vid)
        return result

    def delete_track(self, video_id: str | None) -> bool:
        """Immediately remove cached audio and any `.part` file for video_id (COMPLETE / BAD)."""
        clean_vid = sanitize_video_id(video_id)
        if not clean_vid:
            return False
        removed = False
        with self._lock:
            for ext in (*SUPPORTED_AUDIO_EXTS, ".part"):
                cand = self.cache_dir / f"{clean_vid}{ext}"
                if cand.exists():
                    try:
                        cand.unlink(missing_ok=True)
                        removed = True
                    except OSError as exc:
                        logger.warning("Failed to delete cached file %s: %s", cand, exc)
            self._video_station_hints.pop(clean_vid, None)
        return removed

    def _list_audio_files_locked(self) -> list[tuple[Path, int, float]]:
        items: list[tuple[Path, int, float]] = []
        if not self.cache_dir.exists():
            return items
        for path in self.cache_dir.iterdir():
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            if st.st_size <= 0:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
                continue
            items.append((path, int(st.st_size), float(st.st_mtime)))
        return items

    def enforce_capacity_limit(self, protect_video_ids: set[str] | None = None) -> int:
        """Evict oldest cached files (LRU by mtime) until total size <= max_bytes."""
        protected = {v for raw in (protect_video_ids or set()) if (v := sanitize_video_id(raw))}
        evicted = 0
        with self._lock:
            files = self._list_audio_files_locked()
            total_bytes = sum(sz for _, sz, _ in files)
            if total_bytes <= self.max_bytes:
                return 0

            # Oldest first: un-protected items first, then protected only if still over cap
            files.sort(key=lambda row: (row[2], row[0].name))
            for pass_protected in (False, True):
                for path, size, _mtime in list(files):
                    if total_bytes <= self.max_bytes:
                        break
                    vid = sanitize_video_id(path.stem) or path.stem
                    is_prot = vid in protected
                    if is_prot != pass_protected:
                        continue
                    try:
                        path.unlink(missing_ok=True)
                        total_bytes -= size
                        evicted += 1
                        self._video_station_hints.pop(vid, None)
                        files.remove((path, size, _mtime))
                    except OSError:
                        continue
                if total_bytes <= self.max_bytes:
                    break
        return evicted

    def _default_download_to_part(self, stream: CachedAudioStream, part_path: Path) -> int:
        headers: dict[str, str] = {}
        for k, v in (stream.http_headers or {}).items():
            if k and v:
                headers[str(k)] = str(v)
        if not any(k.lower() == "user-agent" for k in headers):
            headers["User-Agent"] = _DEFAULT_USER_AGENT

        req = urllib.request.Request(stream.url, headers=headers, method="GET")
        written = 0
        with urllib.request.urlopen(req, timeout=self.download_timeout_sec) as resp:
            raw_len = resp.headers.get("Content-Length")
            expected_len = int(raw_len) if raw_len and raw_len.isdigit() else 0
            with part_path.open("wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    written += len(chunk)
            if written <= 0:
                raise OSError("Downloaded audio stream is empty (0 bytes)")
            if expected_len > 0 and written < expected_len:
                raise OSError(f"Incomplete download: got {written} of {expected_len} bytes")
        return written

    def _run_download(self, stream: CachedAudioStream, part_path: Path) -> int:
        if self._custom_downloader is not None:
            written = int(self._custom_downloader(stream, part_path))
            if written <= 0 or not part_path.is_file() or part_path.stat().st_size <= 0:
                raise OSError("Custom downloader wrote 0 bytes")
            return written
        return self._default_download_to_part(stream, part_path)

    def download_track(
        self,
        video_id: str,
        *,
        station_id: str | None = None,
        force_refresh: bool = False,
    ) -> Path | None:
        """Download video_id via `.part` temp file and commit atomically with `os.replace()`."""
        clean_vid = sanitize_video_id(video_id)
        if not clean_vid:
            return None

        if not force_refresh:
            existing = self.get_cached_path(clean_vid)
            if existing is not None:
                if station_id:
                    with self._lock:
                        self._video_station_hints[clean_vid] = station_id
                return existing

        if not self.audio_resolver.is_available():
            return None

        part_path = self.cache_dir / f"{clean_vid}.part"
        stream: CachedAudioStream | None = None
        for attempt in range(2):
            use_refresh = force_refresh or (attempt == 1)
            try:
                stream = self.audio_resolver.resolve(clean_vid, force_refresh=use_refresh)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Offline cache URL resolve failed for %s: %s", clean_vid, exc)
                return None
            if stream is None or not stream.url:
                return None

            with suppress(OSError):
                part_path.unlink(missing_ok=True)
            try:
                self._run_download(stream, part_path)
                break
            except urllib.error.HTTPError as exc:
                with suppress(OSError):
                    part_path.unlink(missing_ok=True)
                if exc.code in {403, 410} and attempt == 0 and not force_refresh:
                    self.audio_resolver.invalidate(clean_vid)
                    continue
                logger.debug("Offline cache HTTP error %s for %s", exc.code, clean_vid)
                return None
            except Exception as exc:  # noqa: BLE001
                with suppress(OSError):
                    part_path.unlink(missing_ok=True)
                logger.debug("Offline cache download failed for %s: %s", clean_vid, exc)
                return None
        else:
            with suppress(OSError):
                part_path.unlink(missing_ok=True)
            return None

        ext = _ext_from_stream(stream)
        final_path = self.cache_dir / f"{clean_vid}{ext}"
        with self._lock:
            try:
                if not part_path.is_file() or part_path.stat().st_size <= 0:
                    part_path.unlink(missing_ok=True)
                    return None
                for other_ext in SUPPORTED_AUDIO_EXTS:
                    if other_ext != ext:
                        (self.cache_dir / f"{clean_vid}{other_ext}").unlink(missing_ok=True)
                os.replace(part_path, final_path)
                if station_id:
                    self._video_station_hints[clean_vid] = station_id
            except OSError as exc:
                with suppress(OSError):
                    part_path.unlink(missing_ok=True)
                logger.warning("Atomic commit failed for %s: %s", final_path, exc)
                return None

        self.enforce_capacity_limit(protect_video_ids={clean_vid})
        return final_path.resolve()

    @staticmethod
    def compute_allocation_plan(
        active_station_id: str | None,
        top_station_ids: list[str],
        all_station_ids: list[str],
        *,
        active_target: int = DEFAULT_ACTIVE_STATION_TARGET,
        top_target: int = DEFAULT_TOP_STATION_TARGET,
        top_count: int = DEFAULT_TOP_STATIONS_COUNT,
    ) -> list[tuple[str, int]]:
        """Plan A balanced allocation: active station=10 tracks, top 3 recent stations=5 tracks each."""
        plan: list[tuple[str, int]] = []
        seen: set[str] = set()
        if active_station_id and active_station_id in all_station_ids:
            plan.append((active_station_id, max(1, int(active_target))))
            seen.add(active_station_id)

        added_top = 0
        for sid in [*top_station_ids, *all_station_ids]:
            if added_top >= max(0, int(top_count)):
                break
            if not sid or sid in seen or sid not in all_station_ids:
                continue
            plan.append((sid, max(1, int(top_target))))
            seen.add(sid)
            added_top += 1
        return plan

    def get_status(
        self,
        *,
        station_video_map: dict[str, set[str]] | None = None,
        prefetching: bool = False,
    ) -> dict[str, Any]:
        """Return inventory summary for `/api/offline-cache/status`."""
        with self._lock:
            files = self._list_audio_files_locked()
            cached_vids: set[str] = set()
            total_bytes = 0
            for path, size, _mtime in files:
                total_bytes += size
                vid = sanitize_video_id(path.stem)
                if vid:
                    cached_vids.add(vid)

            by_station: dict[str, int] = {}
            if station_video_map is not None:
                mapped_vids: set[str] = set()
                for sid, vids in station_video_map.items():
                    matched = cached_vids & set(vids)
                    by_station[sid] = len(matched)
                    mapped_vids.update(matched)
                for vid in cached_vids - mapped_vids:
                    hint = self._video_station_hints.get(vid)
                    if hint:
                        by_station[hint] = by_station.get(hint, 0) + 1
            else:
                for vid in cached_vids:
                    hint = self._video_station_hints.get(vid)
                    if hint:
                        by_station[hint] = by_station.get(hint, 0) + 1

        max_mb_out: int | float = int(self.max_mb) if float(self.max_mb).is_integer() else round(self.max_mb, 2)
        return {
            "total_tracks": len(cached_vids),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "max_mb": max_mb_out,
            "prefetching": bool(prefetching),
            "by_station": by_station,
        }


class OfflinePrefetchWorker:
    """Single serial daemon thread replenishing offline audio cache under Plan A with backoff."""

    def __init__(
        self,
        cache: OfflineAudioCache,
        *,
        plan_provider: Callable[[], list[tuple[str, int]]],
        candidates_provider: Callable[[str, int], list[str]],
        active_station_provider: Callable[[], str | None] | None = None,
        poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
        backoff_base_sec: float = 15.0,
        backoff_max_sec: float = 180.0,
        enabled: bool = True,
    ) -> None:
        self.cache = cache
        self._plan_provider = plan_provider
        self._candidates_provider = candidates_provider
        self._active_station_provider = active_station_provider
        self.poll_interval_sec = max(1.0, float(poll_interval_sec))
        self.backoff_base_sec = max(1.0, float(backoff_base_sec))
        self.backoff_max_sec = max(self.backoff_base_sec, float(backoff_max_sec))
        self.enabled = bool(enabled)

        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._prefetching = False
        self._active_station_id: str | None = None
        self._consecutive_failures = 0

    @property
    def is_prefetching(self) -> bool:
        with self._lock:
            return self._prefetching

    def set_active_station(self, station_id: str | None, *, trigger: bool = False) -> None:
        """Immediately update the highest-priority station for the next track download."""
        clean_sid = str(station_id).strip() if station_id else None
        with self._lock:
            self._active_station_id = clean_sid
        if trigger:
            self.trigger(reason="active_station_change")

    def get_active_station_id(self) -> str | None:
        """Return currently prioritized active station ID (explicit override or provider)."""
        with self._lock:
            explicit = self._active_station_id
        if explicit:
            return explicit
        if self._active_station_provider is not None:
            try:
                provided = self._active_station_provider()
                return str(provided).strip() if provided else None
            except Exception as exc:  # noqa: BLE001
                logger.debug("active_station_provider failed: %s", exc)
        return None

    def start(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop,
                daemon=True,
                name="offline-audio-prefetch",
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=2.0)

    def trigger(
        self,
        reason: str = "event",
        *,
        force_start: bool = False,
        station_id: str | None = None,
    ) -> None:
        """Wake the background worker immediately (optionally promoting station_id to top priority)."""
        del reason
        if station_id is not None:
            clean_sid = str(station_id).strip() or None
            with self._lock:
                self._active_station_id = clean_sid
        if not self.enabled and not force_start:
            return
        with self._lock:
            alive = self._thread is not None and self._thread.is_alive()
            if not alive and (self.enabled or force_start):
                self._stop_event.clear()
                self._thread = threading.Thread(
                    target=self._loop,
                    daemon=True,
                    name="offline-audio-prefetch",
                )
                self._thread.start()
        self._wake_event.set()

    def _compute_wait_seconds(self) -> float:
        if self._consecutive_failures <= 0:
            return self.poll_interval_sec
        return min(
            self.backoff_max_sec,
            self.backoff_base_sec * (2 ** min(4, self._consecutive_failures - 1)),
        )

    def _loop(self) -> None:
        # Initial slight delay so HTTP server startup finishes smoothly
        self._wake_event.wait(timeout=1.5)
        while not self._stop_event.is_set():
            self._wake_event.clear()
            try:
                self.run_once()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Offline prefetch sweep error: %s", exc)
            wait_sec = self._compute_wait_seconds()
            self._wake_event.wait(timeout=wait_sec)

    def _pick_next_download_target(self, failed_vids: set[str]) -> tuple[str, str] | None:
        """Re-evaluate active_station_id and return the single highest-priority (station_id, video_id)."""
        raw_plan = list(self._plan_provider() or [])
        active_sid = self.get_active_station_id()

        plan: list[tuple[str, int]] = []
        seen_sids: set[str] = set()
        if active_sid:
            active_target = next(
                (max(1, int(tgt)) for sid, tgt in raw_plan if sid == active_sid),
                DEFAULT_ACTIVE_STATION_TARGET,
            )
            plan.append((active_sid, active_target))
            seen_sids.add(active_sid)
        for sid, tgt in raw_plan:
            if not sid or sid in seen_sids:
                continue
            plan.append((sid, max(1, int(tgt))))
            seen_sids.add(sid)

        for station_id, target_count in plan:
            if self._stop_event.is_set():
                return None
            target = max(1, int(target_count))
            try:
                candidates = self._candidates_provider(station_id, max(target + 5, target * 2)) or []
            except Exception as exc:  # noqa: BLE001
                logger.debug("Prefetch candidate lookup failed for %s: %s", station_id, exc)
                continue

            seen_vids: set[str] = set()
            ordered_vids: list[str] = []
            for raw_vid in candidates:
                vid = sanitize_video_id(raw_vid)
                if vid and vid not in seen_vids:
                    seen_vids.add(vid)
                    ordered_vids.append(vid)

            cached_count = sum(1 for vid in ordered_vids if self.cache.has_cached(vid))
            if cached_count >= target:
                continue

            for vid in ordered_vids:
                if vid in failed_vids or self.cache.has_cached(vid):
                    continue
                return station_id, vid
        return None

    def run_once(self) -> int:
        """Run one dynamic Plan A replenishment pass, re-checking active_station_id after EVERY track."""
        with self._lock:
            if self._prefetching:
                return 0
            self._prefetching = True

        downloaded = 0
        sweep_failures = 0
        failed_vids: set[str] = set()
        max_steps = 64
        try:
            for _ in range(max_steps):
                if self._stop_event.is_set():
                    break
                picked = self._pick_next_download_target(failed_vids)
                if picked is None:
                    break
                station_id, vid = picked
                saved = self.cache.download_track(vid, station_id=station_id)
                if saved is not None:
                    downloaded += 1
                    sweep_failures = 0
                    self._consecutive_failures = 0
                else:
                    failed_vids.add(vid)
                    sweep_failures += 1
                    self._consecutive_failures += 1
                    # Weak/offline protection: abort sweep quietly and back off
                    if sweep_failures >= 2:
                        return downloaded
        finally:
            with self._lock:
                self._prefetching = False
        return downloaded
