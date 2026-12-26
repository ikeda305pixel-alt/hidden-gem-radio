"""Regression tests for stdlib OAuth2 YouTube Data API v3 genre-playlist auto-sync."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.adapters.youtube_sync import YouTubeDataSyncClient, YouTubeSyncWorker
from src.db import RadioDatabase
from src.models import TrackEntity
from src.radio_server import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_INDEX_PATH = PROJECT_ROOT / "web" / "index.html"


def _write_oauth_files(base_dir: Path, *, expired: bool = False) -> tuple[Path, Path]:
    secret_path = base_dir / "youtube_client_secret.json"
    token_path = base_dir / "youtube_token.json"
    secret_path.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "test-client-id.apps.googleusercontent.com",
                    "client_secret": "test-client-secret",
                    "redirect_uris": ["http://127.0.0.1:8765/callback"],
                }
            }
        ),
        encoding="utf-8",
    )
    token_path.write_text(
        json.dumps(
            {
                "access_token": "expired-token" if expired else "valid-token",
                "refresh_token": "test-refresh-token",
                "expires_at": (time.time() - 120.0) if expired else (time.time() + 3600.0),
            }
        ),
        encoding="utf-8",
    )
    return secret_path, token_path


def test_good_feedback_enqueues_youtube_sync_without_duplicates(tmp_path: Path) -> None:
    db_path = tmp_path / "radio.db"
    app = create_app(
        db_path=db_path,
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models",
        auto_dig=False,
        auto_prefetch=False,
        auto_youtube_sync=False,
    )
    db: RadioDatabase = app.state.runtime.db
    tr = TrackEntity.build(artist="Teriyaki Boyz", title="Tokyo Drift", video_id="iuJDhFRDx9M")
    db.upsert_track("fast_furious_drive", tr)

    client = TestClient(app)
    r1 = client.post(
        "/feedback",
        json={"station_id": "fast_furious_drive", "video_id": "iuJDhFRDx9M", "event_type": "GOOD"},
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/feedback",
        json={"station_id": "fast_furious_drive", "video_id": "iuJDhFRDx9M", "event_type": "GOOD"},
    )
    assert r2.status_code == 200

    pending = db.get_pending_youtube_syncs(limit=10)
    assert len(pending) == 1
    assert pending[0]["video_id"] == "iuJDhFRDx9M"
    assert pending[0]["station_id"] == "fast_furious_drive"
    assert db.enqueue_youtube_sync("iuJDhFRDx9M", "fast_furious_drive") is False


def test_youtube_sync_creates_playlist_once_reuses_id_refreshes_token_and_handles_409(tmp_path: Path) -> None:
    secret_path, token_path = _write_oauth_files(tmp_path, expired=True)
    db = RadioDatabase(tmp_path / "radio.db")
    calls: list[tuple[str, dict[str, Any] | str]] = []
    playlist_created_count = {"n": 0}

    def fake_opener(req: urllib.request.Request, _timeout: float) -> tuple[int, str]:
        url = req.full_url
        body_raw = req.data.decode("utf-8") if req.data else ""
        if "oauth2.googleapis.com/token" in url:
            calls.append(("token_refresh", body_raw))
            return 200, json.dumps({"access_token": "refreshed-token-123", "expires_in": 3600})
        payload = json.loads(body_raw) if body_raw else {}
        calls.append((url, payload))
        if "/playlists?" in url:
            playlist_created_count["n"] += 1
            return 200, json.dumps({"id": "PL_FF_001"})
        if "/playlistItems?" in url:
            vid = payload["snippet"]["resourceId"]["videoId"]
            if vid == "VID_DUP_409":
                return 409, json.dumps({"error": {"errors": [{"reason": "videoAlreadyInPlaylist"}]}})
            return 200, json.dumps({"id": f"ITEM_{vid}"})
        raise AssertionError(f"Unexpected URL: {url}")

    yt_client = YouTubeDataSyncClient(
        client_secret_path=secret_path,
        token_path=token_path,
        http_opener=fake_opener,
    )
    worker = YouTubeSyncWorker(
        db,
        yt_client,
        station_name_resolver=lambda sid: "ワイスピ・ドライブ" if sid == "fast_furious_drive" else sid,
    )

    assert db.enqueue_youtube_sync("VID_SYNC_01", "fast_furious_drive") is True
    assert db.enqueue_youtube_sync("VID_SYNC_02", "fast_furious_drive") is True
    assert db.enqueue_youtube_sync("VID_DUP_409", "fast_furious_drive") is True

    result = worker.run_once(limit=10)
    assert result == {"synced": 3, "retried": 0, "failed": 0}
    assert playlist_created_count["n"] == 1
    assert calls[0][0] == "token_refresh"
    assert "[HGR] ワイスピ・ドライブ" in json.dumps(calls[1][1], ensure_ascii=False)
    assert calls[1][0].endswith("playlists?part=snippet,status")
    assert calls[2][0].endswith("playlistItems?part=snippet")
    assert calls[3][0].endswith("playlistItems?part=snippet")
    assert calls[4][0].endswith("playlistItems?part=snippet")

    # Token file was refreshed atomically
    saved_tok = json.loads(token_path.read_text(encoding="utf-8"))
    assert saved_tok["access_token"] == "refreshed-token-123"
    assert saved_tok["refresh_token"] == "test-refresh-token"

    status = db.get_youtube_sync_status()
    assert status["pending_count"] == 0
    assert status["synced_count"] == 3
    assert status["failed_count"] == 0
    assert status["playlists"][0]["playlist_id"] == "PL_FF_001"
    assert status["playlists"][0]["url"] == "https://www.youtube.com/playlist?list=PL_FF_001"


def test_youtube_sync_network_error_keeps_pending_and_recovers_online(tmp_path: Path) -> None:
    secret_path, token_path = _write_oauth_files(tmp_path, expired=False)
    db = RadioDatabase(tmp_path / "radio.db")
    db.enqueue_youtube_sync("VID_NET_01", "edm_dance_party")
    state = {"offline": True}

    def fake_opener(req: urllib.request.Request, _timeout: float) -> tuple[int, str]:
        if state["offline"]:
            raise urllib.error.URLError("temporary network outage")
        if "/playlists?" in req.full_url:
            return 200, json.dumps({"id": "PL_EDM_001"})
        return 200, json.dumps({"id": "ITEM_NET_01"})

    yt_client = YouTubeDataSyncClient(
        client_secret_path=secret_path,
        token_path=token_path,
        http_opener=fake_opener,
    )
    worker = YouTubeSyncWorker(db, yt_client, station_name_resolver=lambda _sid: "ブチ上げ 4つ打ち")

    # Offline sweep leaves item in pending with retry_count incremented
    res_off = worker.run_once()
    assert res_off == {"synced": 0, "retried": 1, "failed": 0}
    pending = db.get_pending_youtube_syncs()
    assert len(pending) == 1
    assert pending[0]["status"] == "pending"
    assert pending[0]["retry_count"] == 1
    assert "outage" in (pending[0]["last_error"] or "")

    # Online recovery completes sync cleanly
    state["offline"] = False
    res_on = worker.run_once()
    assert res_on == {"synced": 1, "retried": 0, "failed": 0}
    assert db.get_pending_youtube_syncs() == []
    assert db.get_youtube_sync_status()["synced_count"] == 1


def test_youtube_sync_api_status_sync_all_and_ui_elements(tmp_path: Path) -> None:
    db_path = tmp_path / "radio.db"
    secret_path, token_path = _write_oauth_files(tmp_path, expired=False)

    def fake_opener(req: urllib.request.Request, _timeout: float) -> tuple[int, str]:
        if "/playlists?" in req.full_url:
            return 200, json.dumps({"id": "PL_API_001"})
        return 200, json.dumps({"id": "ITEM_API_001"})

    yt_client = YouTubeDataSyncClient(
        client_secret_path=secret_path,
        token_path=token_path,
        http_opener=fake_opener,
    )
    app = create_app(
        db_path=db_path,
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models",
        auto_dig=False,
        auto_prefetch=False,
        youtube_sync_client=yt_client,
        auto_youtube_sync=False,
    )
    db: RadioDatabase = app.state.runtime.db
    # Seed historical GOOD feedback directly
    tr = TrackEntity.build(artist="Nujabes", title="Feather", video_id="HIST_GOOD_1")
    db.upsert_track("lofi_jazz_sampling", tr)
    db.record_feedback("lofi_jazz_sampling", tr, "GOOD", 1.0, 180.0, 200.0)

    with TestClient(app) as client:
        st0 = client.get("/api/youtube-sync/status")
        assert st0.status_code == 200
        assert st0.json()["authenticated"] is True
        assert st0.json()["pending_count"] == 0

        # Worker thread is not started (auto_youtube_sync=False) -> force_start=False MUST return False
        assert app.state.runtime.youtube_sync_worker.trigger(force_start=False) is False

        sync_resp = client.post("/api/youtube-sync/sync-all")
        assert sync_resp.status_code == 200
        body = sync_resp.json()
        assert body["enqueued"] == 1
        assert body["triggered"] is True
        assert (body["pending_count"] + body["synced_count"]) == 1

        deadline = time.monotonic() + 2.0
        st1 = client.get("/api/youtube-sync/status").json()
        while st1["synced_count"] < 1 and time.monotonic() < deadline:
            time.sleep(0.03)
            st1 = client.get("/api/youtube-sync/status").json()
        assert st1["pending_count"] == 0
        assert st1["synced_count"] == 1
        assert st1["playlists"][0]["playlist_id"] == "PL_API_001"
        assert st1["playlists"][0]["url"] == "https://www.youtube.com/playlist?list=PL_API_001"

    # Unauthenticated sync-all MUST report triggered=False
    unauth_client = YouTubeDataSyncClient(
        client_secret_path=tmp_path / "missing_secret.json",
        token_path=tmp_path / "missing_token.json",
        http_opener=fake_opener,
    )
    app_unauth = create_app(
        db_path=tmp_path / "radio_unauth.db",
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models_unauth",
        auto_dig=False,
        auto_prefetch=False,
        youtube_sync_client=unauth_client,
        auto_youtube_sync=False,
    )
    with TestClient(app_unauth) as client_unauth:
        res_unauth = client_unauth.post("/api/youtube-sync/sync-all")
        assert res_unauth.status_code == 200
        assert res_unauth.json()["triggered"] is False

    html = WEB_INDEX_PATH.read_text(encoding="utf-8")
    assert 'id="btnYoutubeSync"' in html
    assert 'id="youtubeSyncModal"' in html
    assert 'id="btnYoutubeSyncAll"' in html
    assert "python3 -m src.adapters.youtube_sync --auth" in html
    assert "grid-template-columns: repeat(4, minmax(0, 1fr));" in html
    assert "refreshYoutubeSyncStatus()" in html


def test_youtube_sync_403_quota_exceeded_is_transient_and_stops_batch(tmp_path: Path) -> None:
    db = RadioDatabase(tmp_path / "radio_quota.db")
    secret_path, token_path = _write_oauth_files(tmp_path, expired=False)
    db.enqueue_youtube_sync("QUOTA_VID_01", "ukg_bass_bounce")
    db.enqueue_youtube_sync("QUOTA_VID_02", "ukg_bass_bounce")

    calls: list[str] = []

    def quota_opener(req: urllib.request.Request, _timeout: float) -> tuple[int, str]:
        calls.append(req.full_url)
        body = json.dumps(
            {
                "error": {
                    "code": 403,
                    "message": "The request cannot be completed because you have exceeded your quota.",
                    "errors": [{"reason": "quotaExceeded", "domain": "youtube.quota"}],
                }
            }
        )
        return 403, body

    yt_client = YouTubeDataSyncClient(
        client_secret_path=secret_path,
        token_path=token_path,
        http_opener=quota_opener,
    )
    worker = YouTubeSyncWorker(
        db=db,
        client=yt_client,
        station_name_resolver=lambda sid: sid,
        enabled=False,
    )
    res = worker.run_once(limit=10)
    assert res == {"synced": 0, "retried": 1, "failed": 0}
    # Must break early on quotaExceeded without hammering the 2nd queued item
    assert len(calls) == 1
    assert worker._consecutive_net_errors == 1
    status = db.get_youtube_sync_status()
    assert status["pending_count"] == 2
    assert status["failed_count"] == 0
    pending = db.get_pending_youtube_syncs(limit=10)
    assert pending[0]["retry_count"] == 1
    assert pending[1]["retry_count"] == 0
