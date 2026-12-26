"""YouTube Data API v3 automatic genre-playlist sync (pure stdlib, Termux-ready).

Uses ONLY Python standard library (`urllib.request`, `urllib.parse`, `json`) for OAuth2
token exchange/refresh and YouTube Data API v3 `playlists.insert` / `playlistItems.insert`.

CLI:
    python3 -m src.adapters.youtube_sync --auth
    python3 -m src.adapters.youtube_sync --status
    python3 -m src.adapters.youtube_sync --sync-now
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.db import RadioDatabase

logger = logging.getLogger(__name__)

YOUTUBE_SCOPE = "https://www.googleapis.com/auth/youtube"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
YT_PLAYLISTS_URL = "https://www.googleapis.com/youtube/v3/playlists?part=snippet,status"
YT_PLAYLIST_ITEMS_URL = "https://www.googleapis.com/youtube/v3/playlistItems?part=snippet"
DEFAULT_REDIRECT_URI = "http://127.0.0.1:8765/callback"
_VALID_PRIVACY_STATUSES = frozenset({"private", "unlisted", "public"})


class YouTubeSyncAPIError(RuntimeError):
    """Represents an HTTP error returned by Google OAuth2 or YouTube Data API v3."""

    def __init__(self, status_code: int, body: str, *, transient: bool | None = None) -> None:
        self.status_code = int(status_code)
        self.body = str(body or "")
        body_low = self.body.lower()
        is_quota_403 = self.status_code == 403 and any(
            marker in body_low for marker in ("quotaexceeded", "ratelimitexceeded", "userratelimitexceeded")
        )
        self.transient = (
            bool(transient)
            if transient is not None
            else (self.status_code == 429 or self.status_code >= 500 or is_quota_403)
        )
        super().__init__(f"YouTube API HTTP {self.status_code}: {self.body[:240]}")


def _default_http_opener(req: urllib.request.Request, timeout: float = 15.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            body = resp.read().decode("utf-8", errors="replace")
            return status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), body


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


class YouTubeDataSyncClient:
    """Pure-stdlib OAuth2 & YouTube Data API v3 client for genre-playlist auto-sync."""

    def __init__(
        self,
        *,
        client_secret_path: Path | str = Path("data/youtube_client_secret.json"),
        token_path: Path | str = Path("data/youtube_token.json"),
        privacy_status: str | None = None,
        timeout_sec: float = 15.0,
        http_opener: Callable[[urllib.request.Request, float], tuple[int, str]] | None = None,
    ) -> None:
        self.client_secret_path = Path(client_secret_path)
        self.token_path = Path(token_path)
        env_privacy = (privacy_status or os.environ.get("YOUTUBE_SYNC_PRIVACY", "private")).strip().lower()
        self.privacy_status = env_privacy if env_privacy in _VALID_PRIVACY_STATUSES else "private"
        self.timeout_sec = float(timeout_sec)
        self._http_opener = http_opener or _default_http_opener
        self._token_lock = threading.Lock()

    def _read_token(self) -> dict[str, Any] | None:
        if not self.token_path.exists():
            return None
        try:
            data = json.loads(self.token_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def is_authenticated(self) -> bool:
        """Return True when a token file with an access_token or refresh_token exists."""
        tok = self._read_token()
        if not tok:
            return False
        return bool(str(tok.get("access_token") or "").strip() or str(tok.get("refresh_token") or "").strip())

    def load_client_credentials(self) -> tuple[str, str, str]:
        """Load (client_id, client_secret, redirect_uri) from Desktop OAuth client JSON."""
        if not self.client_secret_path.exists():
            raise FileNotFoundError(
                f"OAuth client secret not found: {self.client_secret_path}. "
                "Google Cloud Console のデスクトップアプリ用 OAuth クライアント JSON を配置してください。"
            )
        raw = json.loads(self.client_secret_path.read_text(encoding="utf-8"))
        section = raw.get("installed") or raw.get("web") or raw
        client_id = str(section.get("client_id") or "").strip()
        client_secret = str(section.get("client_secret") or "").strip()
        redirect_uris = section.get("redirect_uris") or []
        redirect_uri = DEFAULT_REDIRECT_URI
        if isinstance(redirect_uris, list) and redirect_uris:
            first = str(redirect_uris[0]).strip()
            if first.startswith("http"):
                redirect_uri = first
        if not client_id or not client_secret:
            raise ValueError("Invalid OAuth client secret JSON: client_id / client_secret missing")
        return client_id, client_secret, redirect_uri

    def build_auth_url(self, redirect_uri: str | None = None) -> str:
        """Build Google OAuth2 authorization URL with offline refresh_token access."""
        client_id, _secret, default_redirect = self.load_client_credentials()
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri or default_redirect,
            "response_type": "code",
            "scope": YOUTUBE_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
        }
        return f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"

    @staticmethod
    def extract_code_from_input(raw: str) -> str:
        """Extract authorization code from either a pasted code or full redirect URL."""
        text = str(raw or "").strip()
        if not text:
            raise ValueError("Authorization code is empty")
        if text.startswith(("http://", "https://")) or "code=" in text:
            parsed = urllib.parse.urlparse(text)
            qs = urllib.parse.parse_qs(parsed.query or text)
            if qs.get("code"):
                return str(qs["code"][0]).strip()
        return text

    def _post_form(self, url: str, data: dict[str, str]) -> dict[str, Any]:
        encoded = urllib.parse.urlencode(data).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=encoded,
            method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        status, body = self._http_opener(req, self.timeout_sec)
        if status >= 400:
            raise YouTubeSyncAPIError(status, body)
        parsed = json.loads(body) if body else {}
        if not isinstance(parsed, dict):
            raise TypeError("Unexpected non-object OAuth token response")
        return parsed

    def exchange_code_for_token(
        self,
        code_or_url: str,
        redirect_uri: str | None = None,
    ) -> dict[str, Any]:
        """Exchange an OAuth2 authorization code/URL for tokens and save atomically."""
        client_id, client_secret, default_redirect = self.load_client_credentials()
        code = self.extract_code_from_input(code_or_url)
        resp = self._post_form(
            GOOGLE_TOKEN_URL,
            {
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri or default_redirect,
                "grant_type": "authorization_code",
            },
        )
        now = time.time()
        expires_in = float(resp.get("expires_in") or 3600)
        token_payload = {
            "access_token": str(resp.get("access_token") or ""),
            "refresh_token": str(resp.get("refresh_token") or ""),
            "expires_at": now + expires_in,
            "token_type": str(resp.get("token_type") or "Bearer"),
            "scope": str(resp.get("scope") or YOUTUBE_SCOPE),
        }
        with self._token_lock:
            _atomic_write_json(self.token_path, token_payload)
        return token_payload

    def refresh_access_token(self) -> dict[str, Any]:
        """Refresh access_token using refresh_token and persist atomically."""
        with self._token_lock:
            tok = self._read_token()
            if not tok or not str(tok.get("refresh_token") or "").strip():
                raise YouTubeSyncAPIError(401, "Missing refresh_token for token refresh", transient=False)
            refresh_token = str(tok["refresh_token"]).strip()
            client_id, client_secret, _redirect = self.load_client_credentials()
            resp = self._post_form(
                GOOGLE_TOKEN_URL,
                {
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            now = time.time()
            expires_in = float(resp.get("expires_in") or 3600)
            updated = {
                "access_token": str(resp.get("access_token") or ""),
                "refresh_token": str(resp.get("refresh_token") or refresh_token),
                "expires_at": now + expires_in,
                "token_type": str(resp.get("token_type") or tok.get("token_type") or "Bearer"),
                "scope": str(resp.get("scope") or tok.get("scope") or YOUTUBE_SCOPE),
            }
            _atomic_write_json(self.token_path, updated)
            return updated

    def get_valid_access_token(self, *, force_refresh: bool = False) -> str:
        """Return a valid Bearer access_token, refreshing automatically if near expiry."""
        tok = self._read_token()
        if not tok:
            raise YouTubeSyncAPIError(401, "Not authenticated (youtube_token.json missing)", transient=False)
        expires_at = float(tok.get("expires_at") or 0.0)
        access_token = str(tok.get("access_token") or "").strip()
        if (
            (force_refresh or not access_token or expires_at <= time.time() + 60.0)
            and str(tok.get("refresh_token") or "").strip()
        ):
            tok = self.refresh_access_token()
            access_token = str(tok.get("access_token") or "").strip()
        if not access_token:
            raise YouTubeSyncAPIError(401, "No usable access_token available", transient=False)
        return access_token

    def _api_post_json(self, url: str, payload: dict[str, Any]) -> tuple[int, str]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        for attempt in range(2):
            token = self.get_valid_access_token(force_refresh=(attempt == 1))
            req = urllib.request.Request(
                url,
                data=body_bytes,
                method="POST",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json; charset=utf-8",
                    "Accept": "application/json",
                },
            )
            status, body = self._http_opener(req, self.timeout_sec)
            if status == 401 and attempt == 0:
                tok = self._read_token()
                if tok and str(tok.get("refresh_token") or "").strip():
                    continue
            return status, body
        return 401, "Unauthorized after token refresh"

    def create_playlist(
        self,
        title: str,
        *,
        description: str = "",
        privacy_status: str | None = None,
    ) -> str:
        """Create a YouTube playlist via playlists.insert and return its playlist_id."""
        privacy = (privacy_status or self.privacy_status).strip().lower()
        if privacy not in _VALID_PRIVACY_STATUSES:
            privacy = "private"
        payload = {
            "snippet": {
                "title": str(title).strip()[:150],
                "description": description or "Hidden Gem Radio 自動同期プレイリスト",
            },
            "status": {"privacyStatus": privacy},
        }
        status, body = self._api_post_json(YT_PLAYLISTS_URL, payload)
        if status >= 400:
            raise YouTubeSyncAPIError(status, body)
        parsed = json.loads(body) if body else {}
        playlist_id = str(parsed.get("id") or "").strip()
        if not playlist_id:
            raise YouTubeSyncAPIError(502, "playlists.insert response missing id", transient=True)
        return playlist_id

    def add_video_to_playlist(self, playlist_id: str, video_id: str) -> str:
        """Add a video via playlistItems.insert; treats duplicate/409 as already synced."""
        payload = {
            "snippet": {
                "playlistId": playlist_id,
                "resourceId": {
                    "kind": "youtube#video",
                    "videoId": video_id,
                },
            }
        }
        status, body = self._api_post_json(YT_PLAYLIST_ITEMS_URL, payload)
        if 200 <= status < 300:
            return "added"
        body_lower = (body or "").lower()
        if status == 409 or "videoalreadyinplaylist" in body_lower or "duplicate" in body_lower:
            return "already_exists"
        raise YouTubeSyncAPIError(status, body)

    def sync_queue_item(
        self,
        db: RadioDatabase,
        item: dict[str, Any],
        station_name: str,
    ) -> str:
        """Sync one queued `(video_id, station_id)` item. Returns 'synced' | 'retry' | 'failed'."""
        queue_id = int(item["id"])
        video_id = str(item["video_id"]).strip()
        station_id = str(item["station_id"]).strip()
        playlist_title = f"[HGR] {station_name}"

        try:
            cached = db.get_youtube_playlist(station_id)
            if cached and cached.get("playlist_id"):
                playlist_id = str(cached["playlist_id"])
            else:
                playlist_id = self.create_playlist(playlist_title)
                db.save_youtube_playlist(station_id, playlist_id, playlist_title)

            try:
                self.add_video_to_playlist(playlist_id, video_id)
            except YouTubeSyncAPIError as exc:
                if exc.status_code == 404 and "playlistnotfound" in exc.body.lower():
                    playlist_id = self.create_playlist(playlist_title)
                    db.save_youtube_playlist(station_id, playlist_id, playlist_title)
                    self.add_video_to_playlist(playlist_id, video_id)
                else:
                    raise

            db.mark_youtube_sync_done(queue_id)
            return "synced"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            db.mark_youtube_sync_failed(queue_id, error=str(exc), permanent=False)
            return "retry"
        except YouTubeSyncAPIError as exc:
            db.mark_youtube_sync_failed(queue_id, error=str(exc), permanent=not exc.transient)
            return "retry" if exc.transient else "failed"
        except Exception as exc:  # noqa: BLE001
            db.mark_youtube_sync_failed(queue_id, error=str(exc), permanent=True)
            return "failed"


class YouTubeSyncWorker:
    """Single-thread background worker syncing queued GOOD tracks to YouTube playlists."""

    def __init__(
        self,
        db: RadioDatabase,
        client: YouTubeDataSyncClient,
        *,
        station_name_resolver: Callable[[str], str],
        enabled: bool = True,
        interval_sec: float = 75.0,
    ) -> None:
        self.db = db
        self.client = client
        self._station_name_resolver = station_name_resolver
        self.enabled = bool(enabled)
        self.interval_sec = max(1.0, float(interval_sec))
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_lock = threading.Lock()
        self._consecutive_net_errors = 0
        self._run_lock = threading.Lock()

    def trigger(self, reason: str = "good", *, force_start: bool = False) -> bool:
        """Wake sync worker (optionally starting its daemon thread). Returns True only if woken."""
        _ = reason
        if not self.client.is_authenticated():
            return False
        with self._thread_lock:
            if self._thread is None or not self._thread.is_alive():
                if not force_start:
                    return False
                self._stop.clear()
                self._wake.set()
                self._thread = threading.Thread(target=self._loop, daemon=True, name="yt-sync-worker")
                self._thread.start()
                return True
        self._wake.set()
        return True

    def run_once(self, limit: int = 20) -> dict[str, int]:
        """Process pending sync queue items once (serially). Stops early on transient network errors."""
        if not self.client.is_authenticated():
            return {"synced": 0, "retried": 0, "failed": 0, "skipped_unauth": 1}
        if not self._run_lock.acquire(blocking=False):
            return {"synced": 0, "retried": 0, "failed": 0, "busy": 1}
        synced = 0
        retried = 0
        failed = 0
        try:
            items = self.db.get_pending_youtube_syncs(limit=limit)
            for item in items:
                if self._stop.is_set():
                    break
                sid = str(item["station_id"])
                sname = self._station_name_resolver(sid)
                outcome = self.client.sync_queue_item(self.db, item, sname)
                if outcome == "synced":
                    synced += 1
                    self._consecutive_net_errors = 0
                elif outcome == "retry":
                    retried += 1
                    self._consecutive_net_errors += 1
                    break  # Network/rate-limit issue: back off quietly until next wake/interval
                else:
                    failed += 1
        finally:
            self._run_lock.release()
        return {"synced": synced, "retried": retried, "failed": failed}

    def _loop(self) -> None:
        while not self._stop.is_set():
            backoff = min(300.0, self.interval_sec * (2 ** min(self._consecutive_net_errors, 3)))
            wait_sec = backoff if self._consecutive_net_errors > 0 else self.interval_sec
            self._wake.wait(timeout=wait_sec)
            self._wake.clear()
            if self._stop.is_set():
                break
            if self.client.is_authenticated():
                with suppress(Exception):
                    self.run_once(limit=20)

    def start(self) -> None:
        if not self.enabled:
            return
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="yt-sync-worker")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hidden Gem Radio YouTube Data API v3 OAuth2 & Sync CLI.")
    parser.add_argument("--auth", action="store_true", help="Run interactive Termux-friendly OAuth2 authorization")
    parser.add_argument("--status", action="store_true", help="Show YouTube sync queue status as JSON")
    parser.add_argument("--sync-now", action="store_true", help="Run one immediate sync sweep")
    parser.add_argument("--db", default="data/radio.db", help="Path to SQLite database")
    parser.add_argument("--client-secret", default="data/youtube_client_secret.json", help="OAuth client secret JSON")
    parser.add_argument("--token", default="data/youtube_token.json", help="OAuth token JSON output path")
    args = parser.parse_args(argv)

    from src.db import RadioDatabase

    client = YouTubeDataSyncClient(
        client_secret_path=args.client_secret,
        token_path=args.token,
    )
    if args.auth:
        auth_url = client.build_auth_url()
        print("\n=== YouTube OAuth2 初回認証 ===")
        print("1. 以下の URL をブラウザで開いて Google アカウントで許可してください：\n")
        print(auth_url)
        print("\n2. リダイレクト先の URL 全体（または ?code=... の値）を貼り付けてください：")
        pasted = input("Code or Redirect URL > ").strip()
        tok = client.exchange_code_for_token(pasted)
        print(f"\n認証成功！トークンを保存しました: {client.token_path} (scope={tok.get('scope')})")
        return 0

    db = RadioDatabase(args.db)
    if args.sync_now:
        from src.digger.history_importer import default_theory_stations

        names = {s.station_id: s.name for s in default_theory_stations()}
        worker = YouTubeSyncWorker(db, client, station_name_resolver=lambda sid: names.get(sid, sid))
        result = worker.run_once(limit=50)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    status = db.get_youtube_sync_status()
    status["authenticated"] = client.is_authenticated()
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
