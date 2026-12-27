"""FastAPI local radio server connecting Candidate Pool, 10-dim Theory DNA Bandit, Playlists, and Web UI."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from src.adapters.audio_cache import OfflineAudioCache, OfflinePrefetchWorker
from src.adapters.audio_output_guard import AudioOutputGuard
from src.adapters.audio_stream import AudioStreamResolver
from src.adapters.deezer import DeezerClient
from src.adapters.mpv_player import MpvLocalPlayer
from src.adapters.youtube import YouTubeMusicAdapter
from src.adapters.youtube_sync import YouTubeDataSyncClient, YouTubeSyncWorker
from src.analytics.feedback_report import (
    format_report_markdown,
    generate_feedback_report,
)
from src.db import RadioDatabase, sanitize_video_id
from src.digger.history_importer import generate_stations_yaml
from src.digger.pool import CandidatePoolDigger
from src.models import (
    StationConfig,
    has_modern_country_anchor,
    load_history_index,
    load_known_familiar_artists,
    load_stations_yaml,
    normalize_artist,
)
from src.recommender.audio_mir import AudioMIRExtractor
from src.recommender.bandit import ContextualBanditRecommender
from src.recommender.theory_features import THEORY_AXIS_KEYS, TheoryFeatureExtractor

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PERMANENT_YT_UNPLAYABLE_CODES = frozenset({100, 101, 150})
_CONFIG_YT_ERROR_CODES = frozenset({153})  # Referrer / embed configuration error (not permanent track unplayability)
_TRANSIENT_YT_ERROR_CODES = frozenset({2, 5}) | _CONFIG_YT_ERROR_CODES
LOW_POOL_BG_DIG_THRESHOLD = 10
STARTUP_BG_DIG_THRESHOLD = 5
DIG_TARGET_UNHEARD = 25


class FeedbackRequest(BaseModel):
    station_id: str
    track_id: str | None = None
    video_id: str | None = None
    event_type: str = Field(..., description="GOOD | BAD | COMPLETE | MID_SKIP | EARLY_SKIP | SKIP | ENDED | UNPLAYABLE")
    listen_seconds: float | None = None
    duration_seconds: float | None = None
    yt_error_code: int | None = None
    playlist_id: str | None = None
    youtube_playlist_id: str | None = None


class ImportHistoryRequest(BaseModel):
    browser_auth_path: str = "config/browser.json"
    takeout_path: str = "data/watch-history.json"
    num_stations: int = Field(default=12, ge=2, le=12)
    offline: bool = False


class UnplayableRequest(BaseModel):
    station_id: str | None = None
    track_id: str | None = None
    reason: str = "playback_stall_or_error"
    yt_error_code: int | None = None
    ttl_days: int = Field(default=30, ge=1, le=365)


class CreatePlaylistRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    youtube_playlist_id: str | None = None


class AddPlaylistTrackRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    track_id: str | None = None
    artist: str = "Unknown Artist"
    title: str = "Untitled"
    station_id: str | None = None
    sync_youtube: bool = False
    youtube_playlist_id: str | None = None

    @field_validator("video_id")
    @classmethod
    def _validate_video_id(cls, value: str) -> str:
        clean = sanitize_video_id(value)
        if clean is None:
            raise ValueError("Invalid YouTube video_id format")
        return clean


class YouTubeSyncRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    youtube_playlist_id: str | None = None

    @field_validator("video_id")
    @classmethod
    def _validate_video_id(cls, value: str) -> str:
        clean = sanitize_video_id(value)
        if clean is None:
            raise ValueError("Invalid YouTube video_id format")
        return clean


class LocalPlayerPlayRequest(BaseModel):
    station_id: str | None = None
    track: dict[str, Any] | None = None


class LocalPlayerToggleRequest(BaseModel):
    station_id: str | None = None


class LocalPlayerNextRequest(BaseModel):
    station_id: str | None = None
    event_type: str = Field(default="SKIP", description="SKIP | BAD")


class LocalPlayerSeekRequest(BaseModel):
    position_sec: float = Field(..., ge=0.0)


class LocalPlayerMuteRequest(BaseModel):
    muted: bool | None = None


class LocalPlayerStopRequest(BaseModel):
    reason: str | None = None


class OfflinePrefetchRequest(BaseModel):
    station_id: str | None = None


class RadioRuntime:
    """Holds stations, SQLite DB, Stage 1 graph digger, 16-dim MIR extractor, and per-station Bandits."""

    def __init__(
        self,
        db_path: Path | str = PROJECT_ROOT / "data/radio.db",
        stations_path: Path | str = PROJECT_ROOT / "config/stations.yaml",
        model_dir: Path | str = PROJECT_ROOT / "data",
        browser_auth_path: Path | str = PROJECT_ROOT / "config/browser.json",
        web_index_path: Path | str = PROJECT_ROOT / "web/index.html",
        auto_dig: bool = True,
        audio_resolver: AudioStreamResolver | None = None,
        audio_http_factory: Callable[[], httpx.Client] | None = None,
        mpv_player: MpvLocalPlayer | None = None,
        audio_cache: OfflineAudioCache | None = None,
        auto_prefetch: bool | None = None,
        youtube_sync_client: YouTubeDataSyncClient | None = None,
        auto_youtube_sync: bool | None = None,
        audio_output_guard: AudioOutputGuard | None = None,
        auto_audio_guard: bool | None = None,
    ) -> None:
        self.stations_path = Path(stations_path)
        self.model_dir = Path(model_dir)
        self.browser_auth_path = Path(browser_auth_path)
        self.web_index_path = Path(web_index_path)
        self.auto_dig = auto_dig
        self.audio_resolver = audio_resolver or AudioStreamResolver()
        self.audio_http_factory: Callable[[], httpx.Client] = audio_http_factory or (
            lambda: httpx.Client(timeout=httpx.Timeout(20.0, connect=8.0), follow_redirects=True)
        )
        self.audio_cache = audio_cache or OfflineAudioCache(
            cache_dir=Path(db_path).parent / "audio_cache",
            audio_resolver=self.audio_resolver,
        )

        self.db = RadioDatabase(db_path)
        self.theory_extractor = TheoryFeatureExtractor()
        self._deezer_client: DeezerClient | None = None
        self.mir_extractor = AudioMIRExtractor(db=self.db)
        self._yt_adapter: YouTubeMusicAdapter | None = None
        self._digger: CandidatePoolDigger | None = None
        self._digger_init_lock = threading.Lock()
        self._dig_state_lock = threading.Lock()
        self._dig_locks: dict[str, threading.Lock] = {}
        self._digging_stations: dict[str, set[object]] = {}
        self._bg_dig_semaphore = threading.Semaphore(2)
        self._active_station_id: str | None = None
        self._recent_station_lock = threading.Lock()
        self._recent_stations: list[str] = []
        self.stations: dict[str, StationConfig] = {}
        self.bandits: dict[str, ContextualBanditRecommender] = {}
        self.known_video_ids: set[str] = set()
        self.known_track_keys: set[str] = set()
        self.known_familiar_artists: set[str] = set()
        self.reload_stations()

        sock_path = Path(db_path).parent / "mpv.sock"
        if mpv_player is not None:
            self.mpv_player = mpv_player
            self.mpv_player.audio_resolver = self.audio_resolver
            if self.mpv_player.audio_cache is None:
                self.mpv_player.audio_cache = self.audio_cache
            self.mpv_player._next_tracks_provider = self._mpv_next_tracks
            self.mpv_player._cached_tracks_provider = self._mpv_cached_fallback_tracks
            self.mpv_player._feedback_recorder = self._mpv_record_feedback
            self.mpv_player._on_track_consumed = self._on_track_consumed
        else:
            port = os.environ.get("PORT", "8000").strip() or "8000"
            self.mpv_player = MpvLocalPlayer(
                audio_resolver=self.audio_resolver,
                audio_cache=self.audio_cache,
                next_tracks_provider=self._mpv_next_tracks,
                cached_tracks_provider=self._mpv_cached_fallback_tracks,
                feedback_recorder=self._mpv_record_feedback,
                on_track_consumed=self._on_track_consumed,
                socket_path=sock_path,
                api_base_url=f"http://127.0.0.1:{port}",
            )

        self.audio_output_guard = audio_output_guard or AudioOutputGuard(
            is_playing_provider=self._is_mpv_playing,
            on_disconnect=lambda reason: self.mpv_player.stop(reason=reason),
            enabled=auto_audio_guard,
        )

        self.prefetch_worker = OfflinePrefetchWorker(
            self.audio_cache,
            plan_provider=self.build_offline_prefetch_plan,
            candidates_provider=self._get_station_prefetch_candidates,
            active_station_provider=self.get_active_station_id,
            enabled=(bool(auto_dig) if auto_prefetch is None else bool(auto_prefetch)),
        )

        data_dir = Path(db_path).parent
        self.youtube_sync_client = youtube_sync_client or YouTubeDataSyncClient(
            client_secret_path=data_dir / "youtube_client_secret.json",
            token_path=data_dir / "youtube_token.json",
        )
        self.youtube_sync_worker = YouTubeSyncWorker(
            self.db,
            self.youtube_sync_client,
            station_name_resolver=lambda sid: self.stations[sid].name if sid in self.stations else sid,
            enabled=(bool(auto_dig) if auto_youtube_sync is None else bool(auto_youtube_sync)),
        )

    def _is_mpv_playing(self) -> bool:
        st = self.mpv_player.get_state()
        return bool(st.get("active") and not st.get("stopped") and not st.get("paused"))

    def get_youtube_sync_status(self) -> dict[str, Any]:
        status = self.db.get_youtube_sync_status()
        status["authenticated"] = self.youtube_sync_client.is_authenticated()
        return status

    def get_active_station_id(self) -> str | None:
        """Return currently selected or playing station ID if known and valid."""
        if self._active_station_id and self._active_station_id in self.stations:
            return self._active_station_id
        with suppress(Exception):
            lp_state = self.mpv_player.get_state()
            if lp_state.get("active") and not lp_state.get("stopped"):
                mpv_sid = lp_state.get("station_id")
                if mpv_sid and mpv_sid in self.stations:
                    return str(mpv_sid)
        return None

    def _touch_station_access(self, station_id: str) -> bool:
        """Track recently accessed station order; returns True if active station changed."""
        if station_id not in self.stations:
            return False
        changed = self._active_station_id != station_id
        self._active_station_id = station_id
        if hasattr(self, "prefetch_worker"):
            self.prefetch_worker.set_active_station(station_id)
        with self._recent_station_lock:
            if station_id in self._recent_stations:
                self._recent_stations.remove(station_id)
            self._recent_stations.insert(0, station_id)
            del self._recent_stations[20:]
        return changed

    def _on_track_consumed(self, station_id: str, event_type: str) -> None:
        if station_id in self.stations:
            self._touch_station_access(station_id)
        if self.prefetch_worker.enabled:
            self.prefetch_worker.trigger(reason=event_type.lower(), station_id=station_id if station_id in self.stations else None)

    def get_top_recent_stations(self, exclude_station_id: str | None = None, limit: int = 3) -> list[str]:
        """Return up to `limit` most-played/recently-used stations excluding exclude_station_id."""
        ranked: list[str] = []
        seen: set[str] = {exclude_station_id} if exclude_station_id else set()
        sources: list[str] = []
        with suppress(Exception):
            sources.extend(self.db.get_station_activity_ranking(limit=12, days=30))
        with self._recent_station_lock:
            sources.extend(self._recent_stations)
        sources.extend(self.stations.keys())
        for sid in sources:
            if sid in seen or sid not in self.stations:
                continue
            seen.add(sid)
            ranked.append(sid)
            if len(ranked) >= max(0, int(limit)):
                break
        return ranked

    def build_offline_prefetch_plan(self) -> list[tuple[str, int]]:
        """Plan A allocation: active station=10 tracks, top 3 recent stations=5 tracks each."""
        all_ids = list(self.stations.keys())
        if not all_ids:
            return []
        candidate_active = self.prefetch_worker.get_active_station_id() or self.get_active_station_id()
        active_id = candidate_active if candidate_active in self.stations else all_ids[0]
        top_ids = self.get_top_recent_stations(exclude_station_id=active_id, limit=3)
        return self.audio_cache.compute_allocation_plan(
            active_id,
            top_ids,
            all_ids,
            active_target=10,
            top_target=5,
            top_count=3,
        )

    def _get_station_prefetch_candidates(self, station_id: str, limit: int) -> list[str]:
        if station_id not in self.stations:
            return []
        items = self.next_queue(
            station_id=station_id,
            count=max(1, int(limit)),
            allow_sync_dig=False,
            update_active_station=False,
        )
        return [str(item["video_id"]) for item in items if item.get("video_id")]

    def get_offline_cache_status(self) -> dict[str, Any]:
        unheard_map = self.db.get_station_unheard_video_ids()
        station_video_map = {sid: unheard_map.get(sid, set()) for sid in self.stations}
        status = self.audio_cache.get_status(
            station_video_map=station_video_map,
            prefetching=self.prefetch_worker.is_prefetching,
        )
        status["active_station_id"] = self.prefetch_worker.get_active_station_id() or self.get_active_station_id()
        return status

    def _mpv_cached_fallback_tracks(
        self,
        station_id: str,
        exclude_ids: set[str],
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return cached unheard tracks for offline failover strictly within the current station."""
        cached_vids = self.audio_cache.list_cached_video_ids()
        if not cached_vids:
            return []
        eff_exclude = set(exclude_ids or set()) | self.known_video_ids
        rows: list[tuple[str, Any]] = []
        if station_id in self.stations:
            st = self.stations[station_id]
            rows = self.db.get_cached_unheard_candidates(
                station_id,
                cached_vids,
                max_popularity_views=st.max_popularity_views,
                exclude_track_ids=eff_exclude,
                exclude_canonical_keys=self.known_track_keys,
                limit=10,
            )

        formatted: list[tuple[str, dict[str, Any]]] = []
        for fb_sid, tr in rows:
            if fb_sid != station_id:
                continue
            if station_id == "modern_country_crossover" and not has_modern_country_anchor(
                title=tr.title,
                artist=tr.artist,
                tags=tr.tags,
            ):
                continue
            formatted.append(
                (
                    fb_sid,
                    {
                        "track_id": tr.track_id,
                        "video_id": tr.video_id,
                        "artist": tr.artist,
                        "title": tr.title,
                        "tags": list(tr.tags),
                        "view_count": tr.view_count,
                        "duration_seconds": tr.duration_seconds,
                        "source": tr.source,
                        "seed_artist": tr.seed_artist,
                        "discovery_route": tr.discovery_route or "オフラインキャッシュ再生",
                        "reason": {
                            "mode": "オフライン",
                            "hidden_level": "保存済",
                            "summary": "💾 オフライン音声バッファから途切れず再生中",
                        },
                    },
                )
            )
        return formatted

    def _mpv_next_tracks(self, station_id: str, count: int, exclude_ids: set[str]) -> list[dict[str, Any]]:
        if station_id not in self.stations:
            return []
        return self.next_queue(station_id=station_id, count=count, exclude_ids=exclude_ids, allow_sync_dig=False)

    def _mpv_record_feedback(
        self,
        station_id: str,
        track_dict: dict[str, Any],
        event_type: str,
        listen_seconds: float | None,
        duration_seconds: float | None,
    ) -> dict[str, Any] | None:
        if station_id not in self.stations:
            return None
        ev = str(event_type or "SKIP").strip().upper()
        track = self.db.get_track(track_id=track_dict.get("track_id"), video_id=track_dict.get("video_id"))
        if track is None:
            return None
        seen_artists = self.db.get_seen_artists(station_id)
        is_new_artist = normalize_artist(track.artist) not in seen_artists
        bandit = self.bandits[station_id]
        reward = ContextualBanditRecommender.compute_reward(
            ev,
            listen_seconds=listen_seconds,
            duration_seconds=duration_seconds,
        )
        feedback_id = self.db.record_feedback(
            station_id=station_id,
            track=track,
            event_type=ev,
            reward=reward,
            listen_seconds=listen_seconds,
            duration_seconds=duration_seconds,
        )
        try:
            bandit.update(
                track,
                event_type=ev,
                listen_seconds=listen_seconds,
                duration_seconds=duration_seconds,
                is_new_artist=is_new_artist,
            )
        except Exception:
            self.db.delete_feedback(feedback_id)
            raise
        if ev in {"COMPLETE", "BAD"} and track.video_id:
            self.audio_cache.delete_track(track.video_id)
        return {"status": "ok", "event_type": ev, "reward": reward, "model_updates": bandit.n_updates}

    @property
    def yt_adapter(self) -> YouTubeMusicAdapter:
        if self._yt_adapter is None:
            with self._digger_init_lock:
                if self._yt_adapter is None:
                    self._yt_adapter = YouTubeMusicAdapter(
                        browser_auth_path=self.browser_auth_path,
                        project_root=PROJECT_ROOT,
                    )
        return self._yt_adapter

    @property
    def digger(self) -> CandidatePoolDigger:
        if self._digger is None:
            with self._digger_init_lock:
                if self._digger is None:
                    if self._yt_adapter is None:
                        self._yt_adapter = YouTubeMusicAdapter(
                            browser_auth_path=self.browser_auth_path,
                            project_root=PROJECT_ROOT,
                        )
                    if self._deezer_client is None:
                        self._deezer_client = DeezerClient(db=self.db)
                        self.mir_extractor.deezer = self._deezer_client
                    self._digger = CandidatePoolDigger(
                        self.db,
                        yt_adapter=self._yt_adapter,
                        deezer_client=self._deezer_client,
                        mir_extractor=self.mir_extractor,
                        enable_mir_enrichment=True,
                        max_mir_tracks_per_dig=15,
                    )
        return self._digger

    def reload_stations(self) -> None:
        if not self.stations_path.exists():
            generate_stations_yaml(
                output_path=self.stations_path,
                browser_auth_path=self.browser_auth_path,
                takeout_path=PROJECT_ROOT / "data/watch-history.json",
                num_stations=12,
                offline=True,
            )
        station_list = load_stations_yaml(self.stations_path)
        self.known_video_ids, self.known_track_keys = load_history_index(self.stations_path)
        self.known_familiar_artists = load_known_familiar_artists(self.stations_path)
        self.stations = {s.station_id: s for s in station_list}
        self.bandits = {
            s.station_id: ContextualBanditRecommender(
                station_id=s.station_id,
                seed_tags=s.seed_tags,
                exploration_rate=s.exploration_rate,
                model_path=self.model_dir / f"bandit_{s.station_id}.pkl",
                station_config=s,
                theory_extractor=self.theory_extractor,
                mir_extractor=self.mir_extractor,
                db=self.db,
            )
            for s in station_list
        }
        with self._dig_state_lock:
            for s in station_list:
                self._dig_locks.setdefault(s.station_id, threading.Lock())
        for s in station_list:
            if s.region_policy == "western_only":
                self.db.purge_japanese_unheard_for_station(s.station_id)
        self.db.purge_blocked_noise_unheard()
        self.db.purge_non_country_unheard_for_modern_country()

    def get_station(self, station_id: str) -> StationConfig:
        station = self.stations.get(station_id)
        if station is None:
            raise HTTPException(status_code=404, detail=f"Unknown station_id: {station_id}")
        return station

    def _get_station_dig_lock(self, station_id: str) -> threading.Lock:
        with self._dig_state_lock:
            lock = self._dig_locks.get(station_id)
            if lock is None:
                lock = threading.Lock()
                self._dig_locks[station_id] = lock
            return lock

    def _add_dig_token(self, station_id: str, token: object) -> None:
        """Register an active/waiting dig token for station_id without overwriting other tokens."""
        with self._dig_state_lock:
            self._digging_stations.setdefault(station_id, set()).add(token)

    def _release_dig_token(self, station_id: str, token: object) -> None:
        """Remove a dig token from station_id and delete the station key once no tokens remain."""
        with self._dig_state_lock:
            tokens = self._digging_stations.get(station_id)
            if tokens is not None:
                tokens.discard(token)
                if not tokens:
                    del self._digging_stations[station_id]

    def _count_effective_unheard(self, station: StationConfig) -> int:
        """Count unheard playable candidates excluding known YouTube watch-history tracks."""
        return self.db.count_playable_candidates(
            station.station_id,
            station.max_popularity_views,
            exclude_track_ids=self.known_video_ids,
            exclude_canonical_keys=self.known_track_keys,
        )

    def _run_station_dig(
        self,
        station: StationConfig,
        target_pool_size: int = 60,
        skip_if_unheard_gte: int = 0,
        owner_token: object | None = None,
        is_background: bool = False,
    ) -> dict[str, Any] | None:
        """Serialize digging per station, cap background concurrency at 2, and guarantee token cleanup."""
        my_token = owner_token
        sem_acquired = False
        try:
            if is_background:
                self._bg_dig_semaphore.acquire()
                sem_acquired = True
            lock = self._get_station_dig_lock(station.station_id)
            with lock:
                if my_token is None:
                    my_token = object()
                self._add_dig_token(station.station_id, my_token)
                if skip_if_unheard_gte > 0:
                    existing = self._count_effective_unheard(station)
                    if existing >= skip_if_unheard_gte:
                        return {
                            "station_id": station.station_id,
                            "added": 0,
                            "total_playable": existing,
                            "skipped_duplicate_dig": True,
                        }
                try:
                    # Pass known history sets & familiar artists when digger supports them (keeps test mock compatibility)
                    try:
                        return self.digger.dig_station(
                            station,
                            target_pool_size=target_pool_size,
                            known_video_ids=self.known_video_ids,
                            known_track_keys=self.known_track_keys,
                            known_familiar_artists=self.known_familiar_artists,
                        )
                    except TypeError:
                        try:
                            return self.digger.dig_station(
                                station,
                                target_pool_size=target_pool_size,
                                known_video_ids=self.known_video_ids,
                                known_track_keys=self.known_track_keys,
                            )
                        except TypeError:
                            return self.digger.dig_station(station, target_pool_size=target_pool_size)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Auto-digging failed for %s: %s", station.station_id, exc)
                    return None
        finally:
            if sem_acquired:
                self._bg_dig_semaphore.release()
            if my_token is not None:
                self._release_dig_token(station.station_id, my_token)

    def _trigger_background_dig(
        self,
        station: StationConfig,
        target_pool_size: int = 60,
        min_unheard: int = 5,
    ) -> bool:
        """Start a single non-blocking background dig thread if one is not already active."""
        with self._dig_state_lock:
            if self._digging_stations.get(station.station_id):
                return False
            token = object()
            self._digging_stations.setdefault(station.station_id, set()).add(token)

        def _worker() -> None:
            self._run_station_dig(
                station,
                target_pool_size=target_pool_size,
                skip_if_unheard_gte=min_unheard,
                owner_token=token,
                is_background=True,
            )

        try:
            thread = threading.Thread(
                target=_worker,
                name=f"dig-{station.station_id}",
                daemon=True,
            )
            thread.start()
        except Exception:
            self._release_dig_token(station.station_id, token)
            raise
        return True

    def next_queue(
        self,
        station_id: str,
        count: int = 3,
        exclude_ids: set[str] | None = None,
        *,
        allow_sync_dig: bool = False,
        update_active_station: bool = True,
    ) -> list[dict[str, Any]]:
        station = self.get_station(station_id)
        if update_active_station:
            changed = self._touch_station_access(station.station_id)
            if changed and self.prefetch_worker.enabled:
                self.prefetch_worker.trigger(reason="station_switch", station_id=station.station_id)
        min_unheard_threshold = max(count, LOW_POOL_BG_DIG_THRESHOLD)
        effective_exclude_ids = set(exclude_ids or set()) | self.known_video_ids
        required_bg_unheard = min_unheard_threshold + len(exclude_ids or ())
        cold_skip_unheard = max(count, 5) + len(exclude_ids or ())

        # [M4] Judge depletion strictly on UNHEARD candidates
        unheard = self.db.get_eligible_candidates(
            station_id=station.station_id,
            max_popularity_views=station.max_popularity_views,
            exclude_track_ids=effective_exclude_ids,
            include_heard_fallback=False,
            exclude_canonical_keys=self.known_track_keys,
        )

        if self.auto_dig and len(unheard) < min_unheard_threshold:
            if unheard or not allow_sync_dig:
                # [P0 Fix #2] Never block HTTP /batch or /next on network digging; replenish asynchronously
                self._trigger_background_dig(
                    station,
                    target_pool_size=60,
                    min_unheard=required_bg_unheard,
                )
            else:
                # Legacy synchronous cold-pool path (used only when allow_sync_dig=True, e.g. /queue/next)
                self._run_station_dig(
                    station,
                    target_pool_size=60,
                    skip_if_unheard_gte=cold_skip_unheard,
                )
                unheard = self.db.get_eligible_candidates(
                    station_id=station.station_id,
                    max_popularity_views=station.max_popularity_views,
                    exclude_track_ids=effective_exclude_ids,
                    include_heard_fallback=False,
                    exclude_canonical_keys=self.known_track_keys,
                )

        # [M4 / Audit #8] Fall back to previously liked/completed tracks ONLY if unheard is still empty,
        # while continuing to exclude already-known YouTube history video IDs and track keys
        candidates = unheard
        if not candidates:
            candidates = self.db.get_eligible_candidates(
                station_id=station.station_id,
                max_popularity_views=station.max_popularity_views,
                exclude_track_ids=effective_exclude_ids,
                include_heard_fallback=True,
                exclude_canonical_keys=self.known_track_keys,
            )

        if candidates:
            from src.models import is_blocked_noise_metadata

            candidates = [
                tr
                for tr in candidates
                if not is_blocked_noise_metadata(
                    title=tr.title,
                    artist=tr.artist,
                    extra_texts=[*tr.tags],
                )
            ]

        if station.region_policy == "western_only" and candidates:
            from src.models import has_japanese_metadata, is_japanese_music_entity

            candidates = [
                tr
                for tr in candidates
                if not (
                    is_japanese_music_entity(tr.artist, tr.title)
                    or has_japanese_metadata(
                        title=tr.title,
                        artist=tr.artist,
                        extra_texts=[*tr.tags],
                    )
                )
            ]

        if station.station_id == "modern_country_crossover" and candidates:
            from src.models import has_modern_country_anchor

            candidates = [
                tr
                for tr in candidates
                if has_modern_country_anchor(
                    title=tr.title,
                    artist=tr.artist,
                    tags=tr.tags,
                )
            ]

        bandit = self.bandits[station.station_id]
        ranked = bandit.rank_candidates(
            candidates,
            seen_artists=self.db.get_seen_artists(station.station_id),
            max_popularity_views=station.max_popularity_views,
            limit=count,
            recent_artists=self.db.get_recent_played_artists(station.station_id, limit=5),
            recent_mir_vectors=self.db.get_recent_played_mir_vectors(station.station_id, limit=5),
            recent_seed_artists=self.db.get_recent_played_seed_artists(station.station_id, limit=3),
        )
        return [item.to_queue_dict() for item in ranked]

    def get_theory_profile(self, station_id: str | None = None) -> dict[str, Any]:
        """Return learned 5-axis Deep Music Theory DNA profile for one station or aggregated globally."""
        if station_id:
            self.get_station(station_id)
            return self.bandits[station_id].get_learned_theory_profile()

        per_station = {sid: b.get_learned_theory_profile() for sid, b in self.bandits.items()}
        if not per_station:
            return {"station_id": None, "updates": 0, "scores": {}, "axes": [], "stations": {}}

        total_updates = sum(int(p["updates"]) for p in per_station.values())
        axes_agg: list[dict[str, Any]] = []
        scores_agg: dict[str, float] = {}

        for ax in THEORY_AXIS_KEYS:
            meta = self.theory_extractor.axes_meta.get(ax, {})
            # Weight stations by (1 + updates) so actively rated stations shape the global profile
            weighted_sum = 0.0
            weight_total = 0.0
            for prof in per_station.values():
                w = 1.0 + float(prof["updates"])
                weighted_sum += w * float(prof["scores"].get(ax, 0.65))
                weight_total += w
            avg_score = round(weighted_sum / max(1.0, weight_total), 3)
            scores_agg[ax] = avg_score
            axes_agg.append(
                {
                    "axis": ax,
                    "key": meta.get("key", ax.lower()),
                    "label_ja": meta.get("label_ja", ax),
                    "label_en": meta.get("label_en", ax),
                    "score": avg_score,
                }
            )

        return {
            "station_id": None,
            "updates": total_updates,
            "scores": scores_agg,
            "axes": axes_agg,
            "stations": per_station,
        }


def create_app(
    *,
    db_path: Path | str = PROJECT_ROOT / "data/radio.db",
    stations_path: Path | str = PROJECT_ROOT / "config/stations.yaml",
    model_dir: Path | str = PROJECT_ROOT / "data",
    browser_auth_path: Path | str = PROJECT_ROOT / "config/browser.json",
    web_index_path: Path | str = PROJECT_ROOT / "web/index.html",
    auto_dig: bool = True,
    audio_resolver: AudioStreamResolver | None = None,
    audio_http_factory: Callable[[], httpx.Client] | None = None,
    mpv_player: MpvLocalPlayer | None = None,
    audio_cache: OfflineAudioCache | None = None,
    auto_prefetch: bool | None = None,
    youtube_sync_client: YouTubeDataSyncClient | None = None,
    auto_youtube_sync: bool | None = None,
    audio_output_guard: AudioOutputGuard | None = None,
    auto_audio_guard: bool | None = None,
) -> FastAPI:
    """Create configured FastAPI application."""
    runtime = RadioRuntime(
        db_path=db_path,
        stations_path=stations_path,
        model_dir=model_dir,
        browser_auth_path=browser_auth_path,
        web_index_path=web_index_path,
        auto_dig=auto_dig,
        audio_resolver=audio_resolver,
        audio_http_factory=audio_http_factory,
        mpv_player=mpv_player,
        audio_cache=audio_cache,
        auto_prefetch=auto_prefetch,
        youtube_sync_client=youtube_sync_client,
        auto_youtube_sync=auto_youtube_sync,
        audio_output_guard=audio_output_guard,
        auto_audio_guard=auto_audio_guard,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if runtime.prefetch_worker.enabled:
            runtime.prefetch_worker.start()
        if runtime.youtube_sync_worker.enabled:
            runtime.youtube_sync_worker.start()
        runtime.audio_output_guard.start()
        try:
            yield
        finally:
            runtime.audio_output_guard.stop()
            runtime.youtube_sync_worker.stop()
            runtime.prefetch_worker.stop()
            runtime.mpv_player.shutdown()

    app = FastAPI(title="Hidden Gem Radio", version="0.3.0", lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        if not runtime.web_index_path.exists():
            return HTMLResponse("<h1>Hidden Gem Radio</h1><p>web/index.html not found.</p>", status_code=404)
        return HTMLResponse(runtime.web_index_path.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "station_count": len(runtime.stations),
            "audio_stream_available": runtime.audio_resolver.is_available(),
            "mpv_available": runtime.mpv_player.is_available(),
            "audio_disconnect_guard_enabled": runtime.audio_output_guard.enabled,
            "audio_disconnect_guard_backend": runtime.audio_output_guard.backend_name,
        }

    # --- Offline Audio Buffer API ---
    @app.get("/api/offline-cache/status")
    def api_offline_cache_status() -> dict[str, Any]:
        return runtime.get_offline_cache_status()

    @app.post("/api/offline-cache/prefetch")
    def api_offline_cache_prefetch(req: OfflinePrefetchRequest | None = None) -> dict[str, Any]:
        target_sid: str | None = None
        if req and req.station_id and req.station_id in runtime.stations:
            target_sid = req.station_id
            runtime._touch_station_access(target_sid)
        runtime.prefetch_worker.trigger(reason="manual", force_start=True, station_id=target_sid)
        status = runtime.get_offline_cache_status()
        status["triggered"] = True
        return status

    # --- Feedback Auto-Analysis Report API ---
    @app.get("/api/analytics/feedback-report")
    def api_analytics_feedback_report(
        days: int | None = Query(default=None, ge=1, le=3650),
    ) -> dict[str, Any]:
        report = generate_feedback_report(str(runtime.db.db_path), days=days)
        markdown = format_report_markdown(report)
        return {"report": report, "markdown": markdown}

    # --- YouTube Data API v3 Genre-Playlist Auto-Sync API ---
    @app.get("/api/youtube-sync/status")
    def api_youtube_sync_status() -> dict[str, Any]:
        return runtime.get_youtube_sync_status()

    @app.post("/api/youtube-sync/sync-all")
    def api_youtube_sync_all() -> dict[str, Any]:
        enqueued = runtime.db.enqueue_all_existing_good_tracks(retry_failed=True)
        authed = runtime.youtube_sync_client.is_authenticated()
        triggered = (
            runtime.youtube_sync_worker.trigger(reason="sync_all", force_start=True)
            if authed
            else False
        )
        status = runtime.get_youtube_sync_status()
        status["enqueued"] = enqueued
        status["triggered"] = triggered
        return status

    # --- Server-side Native mpv Remote Control Endpoints ---
    @app.get("/api/local-player/state")
    def api_local_player_state() -> dict[str, Any]:
        return runtime.mpv_player.get_state()

    @app.post("/api/local-player/play")
    def api_local_player_play(req: LocalPlayerPlayRequest | None = None) -> dict[str, Any]:
        if not runtime.mpv_player.is_available():
            raise HTTPException(status_code=503, detail="mpv is not available on this host")
        body = req or LocalPlayerPlayRequest()
        sid = body.station_id or runtime._active_station_id or (next(iter(runtime.stations.keys())) if runtime.stations else None)
        if not sid or sid not in runtime.stations:
            raise HTTPException(status_code=404, detail="Station not found")
        runtime._touch_station_access(sid)
        if runtime.prefetch_worker.enabled:
            runtime.prefetch_worker.trigger(reason="play", station_id=sid)
        state = runtime.mpv_player.play(sid, track=body.track)
        runtime.audio_output_guard.notify_playback_started()
        return state

    @app.post("/api/local-player/toggle")
    def api_local_player_toggle(req: LocalPlayerToggleRequest | None = None) -> dict[str, Any]:
        if not runtime.mpv_player.is_available():
            raise HTTPException(status_code=503, detail="mpv is not available on this host")
        body = req or LocalPlayerToggleRequest()
        sid = body.station_id or runtime._active_station_id or (next(iter(runtime.stations.keys())) if runtime.stations else None)
        if sid and sid in runtime.stations:
            runtime._touch_station_access(sid)
            if runtime.prefetch_worker.enabled:
                runtime.prefetch_worker.trigger(reason="toggle", station_id=sid)
        state = runtime.mpv_player.toggle_pause(station_id=sid)
        if state.get("active") and not state.get("stopped") and not state.get("paused"):
            runtime.audio_output_guard.notify_playback_started()
        return state

    @app.post("/api/local-player/stop")
    def api_local_player_stop(req: LocalPlayerStopRequest | None = None) -> dict[str, Any]:
        return runtime.mpv_player.stop(reason=(req.reason if req else None))

    @app.post("/api/local-player/next")
    def api_local_player_next(req: LocalPlayerNextRequest | None = None) -> dict[str, Any]:
        if not runtime.mpv_player.is_available():
            raise HTTPException(status_code=503, detail="mpv is not available on this host")
        body = req or LocalPlayerNextRequest()
        sid = body.station_id or runtime._active_station_id or runtime.mpv_player.get_state().get("station_id")
        if sid and sid in runtime.stations:
            runtime._touch_station_access(sid)
            if runtime.prefetch_worker.enabled:
                runtime.prefetch_worker.trigger(reason="next", station_id=sid)
        state = runtime.mpv_player.next_track(event_type=body.event_type, station_id=sid)
        if state.get("active") and not state.get("stopped") and not state.get("paused"):
            runtime.audio_output_guard.notify_playback_started()
        return state

    @app.post("/api/local-player/seek")
    def api_local_player_seek(req: LocalPlayerSeekRequest) -> dict[str, Any]:
        if not runtime.mpv_player.is_available():
            raise HTTPException(status_code=503, detail="mpv is not available on this host")
        return runtime.mpv_player.seek(req.position_sec)

    @app.post("/api/local-player/mute")
    def api_local_player_mute(req: LocalPlayerMuteRequest | None = None) -> dict[str, Any]:
        if not runtime.mpv_player.is_available():
            raise HTTPException(status_code=503, detail="mpv is not available on this host")
        body = req or LocalPlayerMuteRequest()
        return runtime.mpv_player.toggle_mute(muted=body.muted)

    @app.get("/api/audio/{video_id}")
    def api_proxy_audio_stream(video_id: str, request: Request) -> Any:
        clean_vid = sanitize_video_id(video_id)
        if clean_vid is None:
            raise HTTPException(status_code=400, detail="Invalid YouTube video_id format")
        # Local-First: serve downloaded offline audio immediately with Range support
        local_path = runtime.audio_cache.get_cached_path(clean_vid)
        if local_path is not None:
            return FileResponse(
                path=local_path,
                headers={"Accept-Ranges": "bytes", "Cache-Control": "no-store"},
            )
        if not runtime.audio_resolver.is_available():
            raise HTTPException(status_code=503, detail="yt-dlp is not available on this host")

        stream_info = runtime.audio_resolver.resolve(clean_vid)
        if stream_info is None:
            raise HTTPException(status_code=502, detail="Failed to extract audio stream URL")

        range_header = request.headers.get("range")

        def _open_upstream(info_obj: Any) -> tuple[httpx.Client, Any, httpx.Response]:
            req_headers: dict[str, str] = {
                "User-Agent": info_obj.http_headers.get(
                    "User-Agent",
                    "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36",
                ),
            }
            if range_header:
                req_headers["Range"] = range_header
            client = runtime.audio_http_factory()
            try:
                ctx = client.stream("GET", info_obj.url, headers=req_headers)
                resp = ctx.__enter__()
                return client, ctx, resp
            except Exception:
                client.close()
                raise

        client: httpx.Client | None = None
        ctx: Any = None
        upstream: httpx.Response | None = None
        try:
            client, ctx, upstream = _open_upstream(stream_info)
            # If signed GoogleVideo URL expired (403/410), invalidate cache once and re-resolve
            if upstream.status_code in {403, 410}:
                ctx.__exit__(None, None, None)
                client.close()
                client = ctx = upstream = None
                runtime.audio_resolver.invalidate(clean_vid)
                refreshed = runtime.audio_resolver.resolve(clean_vid, force_refresh=True)
                if refreshed is None:
                    raise HTTPException(status_code=502, detail="Failed to refresh expired audio stream URL")
                stream_info = refreshed
                client, ctx, upstream = _open_upstream(stream_info)

            if upstream.status_code >= 400:
                status_code = upstream.status_code
                ctx.__exit__(None, None, None)
                client.close()
                raise HTTPException(status_code=502, detail=f"Upstream audio returned HTTP {status_code}")
        except HTTPException:
            raise
        except Exception as exc:
            if ctx is not None:
                with suppress(Exception):
                    ctx.__exit__(None, None, None)
            if client is not None:
                with suppress(Exception):
                    client.close()
            raise HTTPException(status_code=502, detail=f"Audio stream proxy error: {exc}") from exc

        resp_headers: dict[str, str] = {
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-store",
        }
        for hdr in ("Content-Range", "Content-Length"):
            val = upstream.headers.get(hdr)
            if val:
                resp_headers[hdr] = val
        content_type = upstream.headers.get("Content-Type") or stream_info.mime_type or "audio/mp4"
        out_status = 206 if upstream.status_code == 206 else 200

        def _iter_audio_chunks() -> Iterator[bytes]:
            try:
                for chunk in upstream.iter_bytes(chunk_size=32768):
                    if chunk:
                        yield chunk
            finally:
                with suppress(Exception):
                    ctx.__exit__(None, None, None)
                with suppress(Exception):
                    client.close()

        return StreamingResponse(
            _iter_audio_chunks(),
            status_code=out_status,
            media_type=content_type,
            headers=resp_headers,
        )

    @app.get("/stations")
    @app.get("/api/stations")
    def list_stations() -> dict[str, Any]:
        payload = []
        low_stations: list[StationConfig] = []
        cache_status = runtime.get_offline_cache_status()
        by_station_cache = cache_status.get("by_station") or {}
        for s in runtime.stations.values():
            bandit = runtime.bandits[s.station_id]
            entry = s.to_dict()
            cand_count = runtime._count_effective_unheard(s)
            entry["candidate_count"] = cand_count
            entry["offline_cached_count"] = int(by_station_cache.get(s.station_id, 0))
            entry["model_updates"] = bandit.n_updates
            entry["feedback_count"] = runtime.db.count_feedback(s.station_id)
            if runtime.auto_dig and cand_count < STARTUP_BG_DIG_THRESHOLD:
                low_stations.append(s)
            payload.append(entry)

        # Prioritize currently active station first; background semaphore caps concurrent digs at 2
        if low_stations:
            active_id = runtime._active_station_id
            low_stations.sort(key=lambda st: 0 if st.station_id == active_id else 1)
            for s in low_stations[:2]:
                runtime._trigger_background_dig(
                    s,
                    target_pool_size=60,
                    min_unheard=DIG_TARGET_UNHEARD,
                )
        return {"stations": payload}

    @app.post("/stations/import-history")
    def import_history(req: ImportHistoryRequest) -> dict[str, Any]:
        summary = generate_stations_yaml(
            output_path=runtime.stations_path,
            browser_auth_path=req.browser_auth_path,
            takeout_path=req.takeout_path,
            num_stations=req.num_stations,
            offline=req.offline,
        )
        runtime.reload_stations()
        return summary

    @app.post("/stations/{station_id}/dig")
    def dig_station(station_id: str, target_pool_size: int = Query(default=60, ge=10, le=120)) -> dict[str, Any]:
        station = runtime.get_station(station_id)
        result = runtime._run_station_dig(station, target_pool_size=target_pool_size)
        return result or {"station_id": station.station_id, "added": 0, "total_playable": 0}

    @app.get("/queue/next")
    def queue_next(
        station_id: str | None = Query(default=None),
        count: int = Query(default=3, ge=1, le=10),
        exclude: str = Query(default="", description="Comma-separated track_ids or video_ids to omit"),
    ) -> dict[str, Any]:
        if not station_id:
            if not runtime.stations:
                raise HTTPException(status_code=404, detail="No stations configured")
            station_id = next(iter(runtime.stations.keys()))
        exclude_set = {item.strip() for item in exclude.split(",") if item.strip()}
        items = runtime.next_queue(
            station_id=station_id,
            count=count,
            exclude_ids=exclude_set,
            allow_sync_dig=True,
        )
        return {"station_id": station_id, "count": len(items), "items": items}

    @app.get("/api/stations/{station_id}/next")
    def api_station_next(
        station_id: str,
        exclude: str = Query(default="", description="Comma-separated track_ids or video_ids to omit"),
    ) -> dict[str, Any]:
        exclude_set = {item.strip() for item in exclude.split(",") if item.strip()}
        items = runtime.next_queue(station_id=station_id, count=1, exclude_ids=exclude_set)
        return {
            "station_id": station_id,
            "track": items[0] if items else None,
        }

    @app.get("/api/stations/{station_id}/batch")
    def api_station_batch(
        station_id: str,
        count: int = Query(default=3, ge=1, le=10),
        exclude: str = Query(default="", description="Comma-separated track_ids or video_ids to omit"),
    ) -> dict[str, Any]:
        exclude_set = {item.strip() for item in exclude.split(",") if item.strip()}
        items = runtime.next_queue(station_id=station_id, count=count, exclude_ids=exclude_set)
        if items:
            prefetch_vids = [str(item.get("video_id") or "") for item in items[:3] if item.get("video_id")]
            if prefetch_vids:
                runtime.audio_resolver.prefetch_many(prefetch_vids, limit=3)
        return {"station_id": station_id, "count": len(items), "items": items}

    @app.get("/api/profile/theory")
    def api_theory_profile(station_id: str | None = Query(default=None)) -> dict[str, Any]:
        return runtime.get_theory_profile(station_id=station_id)

    def _handle_mark_track_unplayable(
        video_id: str,
        req: UnplayableRequest | None = None,
        *,
        station_id_override: str | None = None,
    ) -> dict[str, Any]:
        """Blacklist an unplayable/stalled video_id for 30 days WITHOUT polluting BAD bandit learning.

        Transient / config YT player errors (codes 2, 5, 153) return a replacement without blacklisting.
        Permanent YT errors (codes 100, 101, 150) also mark tracks.unplayable = 1 and immediately
        trigger a non-blocking background dig if remaining playable inventory falls below 10.
        """
        clean_vid = sanitize_video_id(video_id)
        if clean_vid is None:
            raise HTTPException(status_code=400, detail="Invalid YouTube video_id format")

        body = req or UnplayableRequest()
        target_station_id = station_id_override or body.station_id
        is_watchdog_stall = str(body.reason or "").strip().lower().startswith("stall_watchdog")
        is_transient = (
            body.yt_error_code in _TRANSIENT_YT_ERROR_CODES
            or is_watchdog_stall
            or body.yt_error_code is None
        )
        is_permanent = body.yt_error_code in _PERMANENT_YT_UNPLAYABLE_CODES
        expires_at: float | None = None

        if not is_transient:
            expires_at = runtime.db.blacklist_unplayable(
                clean_vid,
                reason=body.reason,
                yt_error_code=body.yt_error_code,
                ttl_days=body.ttl_days,
            )
            if is_permanent:
                runtime.db.mark_unplayable(video_id=clean_vid, track_id=body.track_id)

        bg_dig_triggered = False
        replacement = None
        if target_station_id and target_station_id in runtime.stations:
            station = runtime.stations[target_station_id]
            if is_permanent and runtime.auto_dig:
                remaining_playable = runtime._count_effective_unheard(station)
                if remaining_playable < LOW_POOL_BG_DIG_THRESHOLD:
                    bg_dig_triggered = runtime._trigger_background_dig(
                        station,
                        target_pool_size=60,
                        min_unheard=DIG_TARGET_UNHEARD,
                    )
            exclude = {x for x in (clean_vid, body.track_id) if x}
            reps = runtime.next_queue(target_station_id, count=1, exclude_ids=exclude)
            replacement = reps[0] if reps else None

        return {
            "status": "ok",
            "video_id": clean_vid,
            "blacklisted": not is_transient,
            "blacklisted_days": 0 if is_transient else body.ttl_days,
            "expires_at": expires_at,
            "bad_learning_polluted": False,
            "background_dig_triggered": bg_dig_triggered,
            "replacement": replacement,
        }

    @app.post("/api/tracks/{video_id}/unplayable")
    def api_mark_track_unplayable(
        video_id: str,
        req: UnplayableRequest | None = None,
    ) -> dict[str, Any]:
        return _handle_mark_track_unplayable(video_id, req)

    @app.post("/api/stations/{station_id}/tracks/{video_id}/unplayable")
    def api_mark_station_track_unplayable(
        station_id: str,
        video_id: str,
        req: UnplayableRequest | None = None,
    ) -> dict[str, Any]:
        return _handle_mark_track_unplayable(video_id, req, station_id_override=station_id)

    # --- Playlists & Hybrid YouTube Integration ---
    @app.get("/api/playlists")
    def api_list_playlists() -> dict[str, Any]:
        return {"playlists": runtime.db.list_playlists()}

    @app.post("/api/playlists")
    def api_create_playlist(req: CreatePlaylistRequest) -> dict[str, Any]:
        try:
            created = runtime.db.create_playlist(req.name, youtube_playlist_id=req.youtube_playlist_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok", "playlist": created}

    @app.get("/api/playlists/{playlist_id}/tracks")
    def api_get_playlist_tracks(playlist_id: str) -> dict[str, Any]:
        data = runtime.db.get_playlist_tracks(playlist_id)
        if data is None:
            raise HTTPException(status_code=404, detail=f"Unknown playlist_id: {playlist_id}")
        return data

    @app.post("/api/playlists/{playlist_id}/tracks")
    def api_add_playlist_track(playlist_id: str, req: AddPlaylistTrackRequest) -> dict[str, Any]:
        if not runtime.db.playlist_exists(playlist_id):
            raise HTTPException(status_code=404, detail=f"Unknown playlist_id: {playlist_id}")
        saved = runtime.db.add_track_to_playlist(
            playlist_id,
            video_id=req.video_id,
            track_id=req.track_id,
            artist=req.artist,
            title=req.title,
            station_id=req.station_id,
        )
        yt_sync: dict[str, Any] | None = None
        if req.sync_youtube:
            yt_sync = runtime.yt_adapter.sync_liked_track(
                req.video_id,
                youtube_playlist_id=req.youtube_playlist_id,
            )
        return {"status": "ok", "entry": saved, "youtube_sync": yt_sync}

    @app.delete("/api/playlists/{playlist_id}/tracks/{video_id}")
    def api_remove_playlist_track(playlist_id: str, video_id: str) -> dict[str, Any]:
        if not runtime.db.playlist_exists(playlist_id):
            raise HTTPException(status_code=404, detail=f"Unknown playlist_id: {playlist_id}")
        clean_vid = sanitize_video_id(video_id)
        if clean_vid is None:
            raise HTTPException(status_code=400, detail="Invalid YouTube video_id format")
        removed = runtime.db.remove_track_from_playlist(playlist_id, clean_vid)
        return {"status": "ok", "removed": removed > 0}

    @app.get("/api/youtube/playlists")
    def api_youtube_playlists() -> dict[str, Any]:
        return runtime.yt_adapter.list_user_playlists()

    @app.post("/api/youtube/sync")
    def api_youtube_sync(req: YouTubeSyncRequest) -> dict[str, Any]:
        return runtime.yt_adapter.sync_liked_track(
            req.video_id,
            youtube_playlist_id=req.youtube_playlist_id,
        )

    @app.post("/feedback")
    def post_feedback(req: FeedbackRequest) -> dict[str, Any]:
        station = runtime.get_station(req.station_id)
        event = req.event_type.strip().upper()

        # Silent fallback path when YouTube IFrame Player fires onError
        if event == "UNPLAYABLE" or req.yt_error_code is not None:
            # [M5] Only permanently mark unplayable on embed/removal codes (100/101/150) or explicit UNPLAYABLE
            is_permanent = req.yt_error_code is None or req.yt_error_code in _PERMANENT_YT_UNPLAYABLE_CODES
            updated_rows = (
                runtime.db.mark_unplayable(video_id=req.video_id, track_id=req.track_id)
                if is_permanent
                else 0
            )
            exclude = {x for x in (req.track_id, req.video_id) if x}
            replacements = runtime.next_queue(station.station_id, count=1, exclude_ids=exclude)
            return {
                "status": "ok",
                "event_type": "UNPLAYABLE",
                "unplayable_marked": updated_rows > 0,
                "replacement": replacements[0] if replacements else None,
            }

        track = runtime.db.get_track(track_id=req.track_id, video_id=req.video_id)
        if track is None:
            raise HTTPException(status_code=404, detail="Track not found for feedback")

        seen_artists = runtime.db.get_seen_artists(station.station_id)
        is_new_artist = normalize_artist(track.artist) not in seen_artists

        bandit = runtime.bandits[station.station_id]
        reward = ContextualBanditRecommender.compute_reward(
            event,
            listen_seconds=req.listen_seconds,
            duration_seconds=req.duration_seconds,
        )

        # [C1 / Bug #3] Record feedback in SQLite FIRST, and roll back row if bandit.update fails
        feedback_id = runtime.db.record_feedback(
            station_id=station.station_id,
            track=track,
            event_type=event,
            reward=reward,
            listen_seconds=req.listen_seconds,
            duration_seconds=req.duration_seconds,
        )
        try:
            bandit.update(
                track,
                event_type=event,
                listen_seconds=req.listen_seconds,
                duration_seconds=req.duration_seconds,
                is_new_artist=is_new_artist,
            )
        except Exception:
            runtime.db.delete_feedback(feedback_id)
            raise

        if event in {"COMPLETE", "BAD"} and track.video_id:
            runtime.audio_cache.delete_track(track.video_id)
            if runtime.prefetch_worker.enabled:
                runtime.prefetch_worker.trigger(reason=event.lower())

        playlist_saved: dict[str, Any] | None = None
        yt_sync: dict[str, Any] | None = None
        if event == "GOOD" and track.video_id:
            runtime.db.enqueue_youtube_sync(track.video_id, station.station_id)
            if runtime.youtube_sync_client.is_authenticated() and runtime.youtube_sync_worker.enabled:
                runtime.youtube_sync_worker.trigger(reason="good")
            if req.playlist_id and runtime.db.playlist_exists(req.playlist_id):
                playlist_saved = runtime.db.add_track_to_playlist(
                    req.playlist_id,
                    video_id=track.video_id,
                    track_id=track.track_id,
                    artist=track.artist,
                    title=track.title,
                    station_id=station.station_id,
                )
            if req.youtube_playlist_id and runtime.yt_adapter.is_authenticated:
                yt_sync = runtime.yt_adapter.sync_liked_track(
                    track.video_id,
                    youtube_playlist_id=req.youtube_playlist_id,
                )

        return {
            "status": "ok",
            "station_id": station.station_id,
            "track_id": track.track_id,
            "event_type": event,
            "reward": reward,
            "theory_reward": ContextualBanditRecommender.compute_theory_reward(
                event,
                listen_seconds=req.listen_seconds,
                duration_seconds=req.duration_seconds,
            ),
            "model_updates": bandit.n_updates,
            "playlist_saved": playlist_saved,
            "youtube_sync": yt_sync,
        }

    return app


app = create_app()
