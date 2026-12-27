"""Regression tests for Audio Becoming Noisy Guard (external audio disconnect auto-stop)."""

from __future__ import annotations

import json
import logging
import re
import socket
import subprocess
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.adapters.audio_output_guard import (
    DISCONNECT_STOP_REASON,
    TERMUX_API_INSTALL_HINT,
    AudioOutputGuard,
    parse_pactl_sinks,
    parse_termux_audio_info,
)
from src.adapters.audio_stream import CachedAudioStream
from src.adapters.mpv_player import MpvLocalPlayer
from src.radio_server import create_app


class _FakeStreamResolver:
    def is_available(self) -> bool:
        return True

    def invalidate(self, video_id: str) -> None:
        return None

    def resolve(self, video_id: str, *, force_refresh: bool = False) -> CachedAudioStream:
        return CachedAudioStream(
            video_id=video_id,
            url=f"https://example.invalid/{video_id}.m4a",
            mime_type="audio/mp4",
            expires_at=9999999999.0,
            http_headers={"User-Agent": "TestAgent/1.0"},
        )


def _make_mock_mpv(tmp_path: Path) -> tuple[MpvLocalPlayer, list[list[Any]]]:
    commands: list[list[Any]] = []
    client_sock, peer_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    peer_sock.close()

    player = MpvLocalPlayer(
        audio_resolver=_FakeStreamResolver(),  # type: ignore[arg-type]
        socket_path=tmp_path / "mpv.sock",
        ipc_connector=lambda _p: client_sock,
    )

    def _fake_send(cmd: list[Any], wait_reply: bool = False, timeout: float = 2.0) -> dict[str, Any]:
        commands.append(list(cmd))
        return {"error": "success"}

    player._send_command = _fake_send  # type: ignore[method-assign]
    return player, commands


def test_bluetooth_a2dp_disconnect_triggers_immediate_stop() -> None:
    playing = True
    stops: list[str] = []
    responses = iter(
        [
            json.dumps({"BLUETOOTH_A2DP_IS_ON": True, "WIREDHEADSET_IS_CONNECTED": False, "STREAM_MUSIC_VOLUME": 8}),
            json.dumps({"BLUETOOTH_A2DP_IS_ON": False, "WIREDHEADSET_IS_CONNECTED": False, "STREAM_MUSIC_VOLUME": 8}),
        ]
    )

    def _on_disconnect(reason: str) -> None:
        nonlocal playing
        stops.append(reason)
        playing = False

    guard = AudioOutputGuard(
        is_playing_provider=lambda: playing,
        on_disconnect=_on_disconnect,
        enabled=True,
        which_fn=lambda name: "/usr/bin/termux-audio-info" if name == "termux-audio-info" else None,
        runner_fn=lambda _cmd, _t: (0, next(responses)),
    )

    assert guard.backend_name == "termux-audio-info"
    assert guard.poll_once() is False  # Baseline: BT connected
    assert stops == []
    assert guard.poll_once() is True  # Edge: BT -> speaker
    assert stops == [DISCONNECT_STOP_REASON]
    assert guard.last_stop_reason == DISCONNECT_STOP_REASON
    assert playing is False


def test_wired_headset_disconnect_triggers_immediate_stop() -> None:
    stops: list[str] = []
    responses = iter(
        [
            json.dumps({"BLUETOOTH_A2DP_IS_ON": False, "WIREDHEADSET_IS_CONNECTED": True}),
            json.dumps({"BLUETOOTH_A2DP_IS_ON": False, "WIREDHEADSET_IS_CONNECTED": False}),
        ]
    )

    guard = AudioOutputGuard(
        is_playing_provider=lambda: True,
        on_disconnect=stops.append,
        enabled=True,
        which_fn=lambda name: "/usr/bin/termux-audio-info" if name == "termux-audio-info" else None,
        runner_fn=lambda _cmd, _t: (0, next(responses)),
    )

    assert guard.poll_once() is False
    assert guard.poll_once() is True
    assert stops == [DISCONNECT_STOP_REASON]


def test_speaker_only_and_connect_transition_do_not_stop() -> None:
    stops: list[str] = []
    responses = iter(
        [
            json.dumps({"BLUETOOTH_A2DP_IS_ON": False, "WIREDHEADSET_IS_CONNECTED": False}),
            json.dumps({"BLUETOOTH_A2DP_IS_ON": False, "WIREDHEADSET_IS_CONNECTED": False}),
            json.dumps({"BLUETOOTH_A2DP_IS_ON": True, "WIREDHEADSET_IS_CONNECTED": False}),
            json.dumps({"BLUETOOTH_A2DP_IS_ON": True, "WIREDHEADSET_IS_CONNECTED": False}),
        ]
    )

    guard = AudioOutputGuard(
        is_playing_provider=lambda: True,
        on_disconnect=stops.append,
        enabled=True,
        which_fn=lambda name: "/usr/bin/termux-audio-info" if name == "termux-audio-info" else None,
        runner_fn=lambda _cmd, _t: (0, next(responses)),
    )

    for _ in range(4):
        assert guard.poll_once() is False
    assert stops == []
    assert guard.last_stop_reason is None


def test_missing_termux_api_logs_hint_and_errors_never_raise(caplog: Any) -> None:
    stops: list[str] = []
    guard_missing = AudioOutputGuard(
        is_playing_provider=lambda: True,
        on_disconnect=stops.append,
        enabled=True,
        which_fn=lambda _name: None,
    )
    with caplog.at_level(logging.INFO):
        started = guard_missing.start()
    assert started is False
    assert guard_missing.backend_name == "none"
    assert TERMUX_API_INSTALL_HINT in caplog.text
    assert guard_missing.poll_once() is False
    assert stops == []

    # Subprocess error / timeout / malformed JSON must never crash or trigger false stop
    calls = iter(
        [
            lambda: (0, json.dumps({"BLUETOOTH_A2DP_IS_ON": True})),
            lambda: (0, "{not-valid-json"),
            lambda: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd="termux-audio-info", timeout=1.0)),
            lambda: (1, ""),
        ]
    )
    guard_err = AudioOutputGuard(
        is_playing_provider=lambda: True,
        on_disconnect=stops.append,
        enabled=True,
        which_fn=lambda name: "/usr/bin/termux-audio-info" if name == "termux-audio-info" else None,
        runner_fn=lambda _cmd, _t: next(calls)(),
    )
    assert guard_err.poll_once() is False  # Baseline BT connected
    assert guard_err.poll_once() is False  # Malformed JSON ignored
    assert guard_err.poll_once() is False  # Timeout ignored
    assert guard_err.poll_once() is False  # Non-zero exit ignored
    assert stops == []


def test_pactl_fallback_detects_sink_disconnect() -> None:
    assert parse_pactl_sinks("bluez_output.AA_BB_CC.1").external_connected is True
    assert parse_pactl_sinks("alsa_output.platform-sound.speaker").external_connected is False
    assert parse_termux_audio_info({"STREAM_MUSIC_VOLUME": 12, "PROPERTY_OUTPUT_SAMPLE_RATE": 48000}).external_connected is False

    stops: list[str] = []
    sinks = iter(
        [
            "bluez_sink.11_22_33.a2dp_sink",
            "alsa_output.pci-0000_00_1f.3.analog-stereo",
        ]
    )
    guard = AudioOutputGuard(
        is_playing_provider=lambda: True,
        on_disconnect=stops.append,
        enabled=True,
        which_fn=lambda name: "/usr/bin/pactl" if name == "pactl" else None,
        runner_fn=lambda _cmd, _t: (0, next(sinks)),
    )

    assert guard.backend_name == "pactl"
    assert guard.poll_once() is False
    assert guard.poll_once() is True
    assert stops == [DISCONNECT_STOP_REASON]


def test_env_flag_disables_audio_output_guard(monkeypatch: Any) -> None:
    monkeypatch.setenv("AUTO_STOP_ON_AUDIO_DISCONNECT", "0")
    stops: list[str] = []
    guard = AudioOutputGuard(
        is_playing_provider=lambda: True,
        on_disconnect=stops.append,
        which_fn=lambda name: "/usr/bin/termux-audio-info" if name == "termux-audio-info" else None,
        runner_fn=lambda _cmd, _t: (0, json.dumps({"BLUETOOTH_A2DP_IS_ON": True})),
    )
    assert guard.enabled is False
    assert guard.start() is False
    assert guard.poll_once() is False
    assert stops == []


def test_server_exposes_last_stop_reason_and_clears_on_play(tmp_path: Path) -> None:
    player, commands = _make_mock_mpv(tmp_path)
    current_audio: dict[str, Any] = {"BLUETOOTH_A2DP_IS_ON": True}
    guard = AudioOutputGuard(
        is_playing_provider=lambda: bool(
            player.get_state()["active"] and not player.get_state()["stopped"] and not player.get_state()["paused"]
        ),
        on_disconnect=lambda reason: player.stop(reason=reason),
        enabled=True,
        poll_interval_sec=10.0,  # Drive edge checks deterministically via poll_once()
        which_fn=lambda name: "/usr/bin/termux-audio-info" if name == "termux-audio-info" else None,
        runner_fn=lambda _cmd, _t: (0, json.dumps(current_audio)),
    )

    app = create_app(
        db_path=tmp_path / "radio.db",
        model_dir=tmp_path / "models",
        auto_dig=False,
        audio_resolver=_FakeStreamResolver(),  # type: ignore[arg-type]
        mpv_player=player,
        audio_output_guard=guard,
    )

    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["audio_disconnect_guard_enabled"] is True
        assert health["audio_disconnect_guard_backend"] == "termux-audio-info"

        stations = client.get("/stations").json()["stations"]
        sid = stations[0]["station_id"]

        play_res = client.post(
            "/api/local-player/play",
            json={
                "station_id": sid,
                "track": {
                    "track_id": "t1",
                    "video_id": "vid12345678",
                    "artist": "Test Artist",
                    "title": "Test Track",
                },
            },
        )
        assert play_res.status_code == 200
        assert play_res.json()["active"] is True
        assert play_res.json()["last_stop_reason"] is None

        # Baseline: BT connected (safe even if background thread also observed BT=True)
        assert guard.poll_once() is False
        current_audio["BLUETOOTH_A2DP_IS_ON"] = False
        assert guard.poll_once() is True  # Disconnect -> hard stop

        state = client.get("/api/local-player/state").json()
        assert state["stopped"] is True
        assert state["active"] is False
        assert state["last_stop_reason"] == DISCONNECT_STOP_REASON
        assert ["stop"] in commands

        # Manual restart clears last_stop_reason
        play_again = client.post(
            "/api/local-player/play",
            json={
                "station_id": sid,
                "track": {
                    "track_id": "t1",
                    "video_id": "vid12345678",
                    "artist": "Test Artist",
                    "title": "Test Track",
                },
            },
        ).json()
        assert play_again["last_stop_reason"] is None

        # Browser devicechange can also pass reason to POST /api/local-player/stop
        stop_res = client.post(
            "/api/local-player/stop",
            json={"reason": DISCONNECT_STOP_REASON},
        ).json()
        assert stop_res["stopped"] is True
        assert stop_res["last_stop_reason"] == DISCONNECT_STOP_REASON


def test_web_ui_contains_devicechange_guard_and_executes_cleanly() -> None:
    html = Path("web/index.html").read_text(encoding="utf-8")
    assert "initAudioOutputDisconnectGuard" in html
    assert '"devicechange"' in html
    assert "audio_output_disconnected" in html
    assert "オーディオ切断を検知して停止しました" in html

    js = "\n".join(re.findall(r"<script(?![^>]*src=)[^>]*>(.*?)</script>", html, re.DOTALL))
    proc = subprocess.run(["node", "--check", "-"], input=js, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_audio_guard_poll_interval_default_and_env_override(monkeypatch: Any) -> None:
    from src.adapters.audio_output_guard import (
        DEFAULT_POLL_INTERVAL_SEC,
        resolve_audio_guard_poll_interval,
    )

    monkeypatch.delenv("AUDIO_GUARD_POLL_SEC", raising=False)
    guard_default = AudioOutputGuard(is_playing_provider=lambda: False, on_disconnect=lambda _r: None)
    assert DEFAULT_POLL_INTERVAL_SEC == 0.4
    assert guard_default.poll_interval_sec == 0.4
    assert resolve_audio_guard_poll_interval({}) == 0.4

    monkeypatch.setenv("AUDIO_GUARD_POLL_SEC", "0.25")
    guard_custom = AudioOutputGuard(is_playing_provider=lambda: False, on_disconnect=lambda _r: None)
    assert guard_custom.poll_interval_sec == 0.25

    for bad in ("", "abc", "0", "-1.5", "nan", "inf"):
        monkeypatch.setenv("AUDIO_GUARD_POLL_SEC", bad)
        assert resolve_audio_guard_poll_interval() == 0.4


def test_mpv_error_auto_stops_clear_last_stop_reason(tmp_path: Path) -> None:
    from src.adapters.mpv_player import MAX_CONSECUTIVE_MPV_ERRORS

    player, _commands = _make_mock_mpv(tmp_path)

    # 1. Stream resolution failure stop clears prior disconnect reason
    player.stop(reason=DISCONNECT_STOP_REASON)
    assert player.get_state()["last_stop_reason"] == DISCONNECT_STOP_REASON

    class _FailingResolver:
        def is_available(self) -> bool:
            return True

        def invalidate(self, _video_id: str) -> None:
            return None

        def resolve(self, _video_id: str, *, force_refresh: bool = False) -> CachedAudioStream:
            raise RuntimeError("offline")

    player.audio_resolver = _FailingResolver()  # type: ignore[assignment]
    player._active = True
    player._user_stopped = False
    player._last_stop_reason = DISCONNECT_STOP_REASON
    gen = player._load_generation
    assert (
        player._load_track_internal(
            "s1",
            {"track_id": "t1", "video_id": "fail1234567", "artist": "A", "title": "T"},
            expected_gen=gen,
        )
        is False
    )
    assert player.get_state()["stopped"] is True
    assert player.get_state()["last_stop_reason"] is None

    # 2. Stall recovery consecutive-error stop clears last_stop_reason
    player._active = True
    player._user_stopped = False
    player._paused = False
    player._last_stop_reason = DISCONNECT_STOP_REASON
    player._consecutive_errors = MAX_CONSECUTIVE_MPV_ERRORS - 1
    player._stall_retries_by_video["stallvid12"] = 1
    player._handle_stall_recovery(
        player._load_generation,
        "s1",
        {"track_id": "t2", "video_id": "stallvid12", "artist": "A", "title": "T"},
        12.0,
    )
    assert player.get_state()["stopped"] is True
    assert player.get_state()["last_stop_reason"] is None

    # 3. Error retry consecutive-error stop clears last_stop_reason
    player._active = True
    player._user_stopped = False
    player._paused = False
    player._last_stop_reason = DISCONNECT_STOP_REASON
    player._consecutive_errors = MAX_CONSECUTIVE_MPV_ERRORS - 1
    player._retried_error_vids.add("errvid1234")
    player._handle_error_retry(
        player._load_generation,
        "s1",
        {"track_id": "t3", "video_id": "errvid1234", "artist": "A", "title": "T"},
        5.0,
    )
    assert player.get_state()["stopped"] is True
    assert player.get_state()["last_stop_reason"] is None

