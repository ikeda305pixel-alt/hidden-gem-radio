"""Audio Becoming Noisy Guard: auto-stop playback when external audio disconnects.

Pure standard-library implementation compatible with Termux (Android / Python 3.14 / ARM64).
Supports:
  1. `termux-audio-info` (Termux:API JSON output)
  2. `pactl` fallback (`pactl get-default-sink` / `pactl list short sinks`)
  3. Injectable `probe_fn` for unit tests
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

DISCONNECT_STOP_REASON = "audio_output_disconnected"
DEFAULT_POLL_INTERVAL_SEC = 0.4
TERMUX_API_INSTALL_HINT = (
    "外部オーディオ切断時の自動停止を使うには pkg install termux-api と Termux:API アプリが必要です"
)

_DISABLED_ENV_VALUES = frozenset({"0", "false", "no", "off"})
_TRUTHY_STR_VALUES = frozenset({"1", "true", "on", "yes", "connected"})

_TERMUX_EXTERNAL_BOOL_KEYS = (
    "BLUETOOTH_A2DP_IS_ON",
    "WIREDHEADSET_IS_CONNECTED",
    "BLUETOOTH_SCO_IS_ON",
    "BLUETOOTH_LE_AUDIO_IS_ON",
    "BLE_AUDIO_IS_ON",
    "USB_HEADSET_IS_CONNECTED",
    "USB_AUDIO_IS_CONNECTED",
)

_TERMUX_KEY_TOKEN_RE = re.compile(
    r"(?:BLUETOOTH|A2DP|SCO|BLE|WIRED|HEADSET|HEADPHONE|EARPHONE|USB_AUDIO|USB_HEADSET)",
    re.IGNORECASE,
)
_TERMUX_STATUS_SUFFIX_RE = re.compile(r"(?:_IS_ON|_IS_CONNECTED|_CONNECTED)$", re.IGNORECASE)

_TERMUX_DEVICE_FIELDS = (
    "AUDIO_DEVICE",
    "OUTPUT_DEVICE",
    "ACTIVE_DEVICE",
    "DEVICES",
    "DEVICE_NAME",
    "OUTPUT_DEVICES",
)

_EXTERNAL_DEVICE_TOKEN_RE = re.compile(
    r"(?:bluetooth|a2dp|sco|ble|wired|headset|headphone|earphone|usb|car|aux|hdmi)",
    re.IGNORECASE,
)

_PACTL_EXTERNAL_SINK_RE = re.compile(
    r"(?:bluez|bluetooth|a2dp|headset|headphone|usb|hdmi|airplay|raop|car|handsfree)",
    re.IGNORECASE,
)

_INTERNAL_ONLY_RE = re.compile(
    r"(?:^speaker$|built[\s_\-]*in[\s_\-]*speaker|internal[\s_\-]*speaker|earpiece|phone[\s_\-]*speaker)",
    re.IGNORECASE,
)


def is_audio_disconnect_guard_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True unless AUTO_STOP_ON_AUDIO_DISCONNECT is explicitly disabled."""
    source = os.environ if env is None else env
    raw = str(source.get("AUTO_STOP_ON_AUDIO_DISCONNECT", "1")).strip().lower()
    return raw not in _DISABLED_ENV_VALUES


@dataclass(frozen=True)
class AudioOutputSnapshot:
    """Normalized snapshot of the current audio output routing state."""

    external_connected: bool
    device_kind: str
    source: str
    detail: str = ""


def _is_explicit_truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STR_VALUES
    return False


def _classify_device_kind(text: str) -> str:
    low = text.lower()
    if any(tok in low for tok in ("bluetooth", "a2dp", "bluez", "sco", "ble", "handsfree")):
        return "bluetooth"
    if any(tok in low for tok in ("wired", "headset", "headphone", "earphone", "aux")):
        return "wired"
    if "usb" in low:
        return "usb"
    if "hdmi" in low:
        return "hdmi"
    if "airplay" in low or "raop" in low:
        return "network"
    if "car" in low:
        return "car"
    return "external"


def _extract_device_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        clean = value.strip()
        return [clean] if clean else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                clean = item.strip()
                if clean:
                    out.append(clean)
            elif isinstance(item, dict):
                for sub_key in ("name", "type", "device", "kind", "label", "address"):
                    sub_val = item.get(sub_key)
                    if isinstance(sub_val, str) and sub_val.strip():
                        out.append(sub_val.strip())
        return out
    return []


def parse_termux_audio_info(payload: dict[str, Any]) -> AudioOutputSnapshot:
    """Parse JSON payload from `termux-audio-info` into an AudioOutputSnapshot."""
    if not isinstance(payload, dict):
        raise TypeError("termux-audio-info payload must be a JSON object")

    upper_map = {str(k).upper(): v for k, v in payload.items()}
    active_keys: list[str] = []

    for key in _TERMUX_EXTERNAL_BOOL_KEYS:
        if key in upper_map and _is_explicit_truthy_flag(upper_map[key]):
            active_keys.append(key)

    for key, val in upper_map.items():
        if key in active_keys:
            continue
        if (
            _TERMUX_KEY_TOKEN_RE.search(key)
            and _TERMUX_STATUS_SUFFIX_RE.search(key)
            and _is_explicit_truthy_flag(val)
        ):
            active_keys.append(key)

    if active_keys:
        joined = ",".join(active_keys)
        return AudioOutputSnapshot(
            external_connected=True,
            device_kind=_classify_device_kind(joined),
            source="termux-audio-info",
            detail=joined,
        )

    for field in _TERMUX_DEVICE_FIELDS:
        if field not in upper_map:
            continue
        for entry in _extract_device_strings(upper_map[field]):
            if _INTERNAL_ONLY_RE.search(entry):
                continue
            if _EXTERNAL_DEVICE_TOKEN_RE.search(entry):
                return AudioOutputSnapshot(
                    external_connected=True,
                    device_kind=_classify_device_kind(entry),
                    source="termux-audio-info",
                    detail=f"{field}={entry}",
                )

    return AudioOutputSnapshot(
        external_connected=False,
        device_kind="speaker",
        source="termux-audio-info",
        detail="speaker",
    )


def parse_pactl_sinks(default_sink: str, short_sinks: str = "") -> AudioOutputSnapshot:
    """Parse `pactl get-default-sink` (and optional `pactl list short sinks`) output."""
    sink_name = (default_sink or "").strip()
    if sink_name:
        if _PACTL_EXTERNAL_SINK_RE.search(sink_name):
            return AudioOutputSnapshot(
                external_connected=True,
                device_kind=_classify_device_kind(sink_name),
                source="pactl",
                detail=sink_name,
            )
        return AudioOutputSnapshot(
            external_connected=False,
            device_kind="speaker",
            source="pactl",
            detail=sink_name,
        )

    for line in (short_sinks or "").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        state = parts[-1].upper()
        if state != "RUNNING":
            continue
        candidate = parts[1]
        if _PACTL_EXTERNAL_SINK_RE.search(candidate):
            return AudioOutputSnapshot(
                external_connected=True,
                device_kind=_classify_device_kind(candidate),
                source="pactl",
                detail=candidate,
            )

    return AudioOutputSnapshot(
        external_connected=False,
        device_kind="speaker",
        source="pactl",
        detail="default",
    )


def _default_run_command(cmd: list[str], timeout_sec: float) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    return int(proc.returncode), proc.stdout or ""


def resolve_audio_guard_poll_interval(env: Mapping[str, str] | None = None) -> float:
    """Resolve poll interval from AUDIO_GUARD_POLL_SEC env var, falling back safely to 0.4s."""
    source = os.environ if env is None else env
    raw = str(source.get("AUDIO_GUARD_POLL_SEC", "")).strip()
    if not raw:
        return DEFAULT_POLL_INTERVAL_SEC
    try:
        val = float(raw)
    except ValueError:
        return DEFAULT_POLL_INTERVAL_SEC
    if not math.isfinite(val) or val <= 0:
        return DEFAULT_POLL_INTERVAL_SEC
    return max(0.05, val)


def _normalize_poll_interval(poll_interval_sec: float | None) -> float:
    if poll_interval_sec is None:
        return resolve_audio_guard_poll_interval()
    try:
        val = float(poll_interval_sec)
    except (TypeError, ValueError):
        return DEFAULT_POLL_INTERVAL_SEC
    if not math.isfinite(val) or val <= 0:
        return DEFAULT_POLL_INTERVAL_SEC
    return max(0.05, val)


class AudioOutputGuard:
    """Lightweight edge-triggered watcher stopping playback on external audio disconnect."""

    def __init__(
        self,
        *,
        is_playing_provider: Callable[[], bool],
        on_disconnect: Callable[[str], Any],
        enabled: bool | None = None,
        poll_interval_sec: float | None = None,
        command_timeout_sec: float = 1.5,
        which_fn: Callable[[str], str | None] = shutil.which,
        runner_fn: Callable[[list[str], float], tuple[int, str]] | None = None,
        probe_fn: Callable[[], AudioOutputSnapshot | None] | None = None,
    ) -> None:
        self._is_playing_provider = is_playing_provider
        self._on_disconnect = on_disconnect
        self.enabled = is_audio_disconnect_guard_enabled() if enabled is None else bool(enabled)
        self.poll_interval_sec = _normalize_poll_interval(poll_interval_sec)
        self.command_timeout_sec = max(0.1, float(command_timeout_sec))
        self._which = which_fn
        self._runner = runner_fn or _default_run_command
        self._probe_fn = probe_fn

        self._lock = threading.Lock()
        self._was_playing = False
        self._had_external_output = False
        self._last_snapshot: AudioOutputSnapshot | None = None
        self._last_stop_reason: str | None = None
        self._hint_logged = False

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def backend_name(self) -> str:
        if self._probe_fn is not None:
            return "custom"
        if self._which("termux-audio-info"):
            return "termux-audio-info"
        if self._which("pactl"):
            return "pactl"
        return "none"

    @property
    def last_stop_reason(self) -> str | None:
        with self._lock:
            return self._last_stop_reason

    def probe(self) -> AudioOutputSnapshot | None:
        """Probe current audio output safely; returns None if unavailable or on error."""
        try:
            if self._probe_fn is not None:
                return self._probe_fn()
            if self._which("termux-audio-info"):
                code, out = self._runner(["termux-audio-info"], self.command_timeout_sec)
                if code != 0 or not out.strip():
                    return None
                payload = json.loads(out)
                return parse_termux_audio_info(payload)
            if self._which("pactl"):
                code_def, out_def = self._runner(["pactl", "get-default-sink"], self.command_timeout_sec)
                default_sink = out_def.strip() if code_def == 0 else ""
                short_sinks = ""
                if not default_sink:
                    code_short, out_short = self._runner(
                        ["pactl", "list", "short", "sinks"], self.command_timeout_sec
                    )
                    if code_short == 0:
                        short_sinks = out_short
                    elif code_def != 0:
                        return None
                return parse_pactl_sinks(default_sink, short_sinks)
        except Exception as exc:  # noqa: BLE001
            logger.debug("AudioOutputGuard probe failed safely: %s", exc)
            return None
        return None

    def _safe_is_playing(self) -> bool:
        try:
            return bool(self._is_playing_provider())
        except Exception:  # noqa: BLE001
            return False

    def poll_once(self) -> bool:
        """Execute a single edge-triggered check. Returns True if disconnect stop fired."""
        if not self.enabled:
            return False

        if not self._safe_is_playing():
            with self._lock:
                self._was_playing = False
                self._had_external_output = False
            return False

        snap = self.probe()
        if snap is None:
            return False

        should_stop = False
        prev_kind = ""
        with self._lock:
            if not self._was_playing:
                self._was_playing = True
                self._had_external_output = snap.external_connected
                self._last_snapshot = snap
                return False

            if self._had_external_output and not snap.external_connected:
                prev_kind = self._last_snapshot.device_kind if self._last_snapshot else "external"
                self._had_external_output = False
                self._was_playing = False
                self._last_snapshot = snap
                self._last_stop_reason = DISCONNECT_STOP_REASON
                should_stop = True
            else:
                self._had_external_output = snap.external_connected
                self._last_snapshot = snap

        if should_stop:
            logger.warning(
                "External audio disconnected (%s -> %s via %s); stopping playback immediately.",
                prev_kind,
                snap.device_kind,
                snap.source,
            )
            with suppress(Exception):
                self._on_disconnect(DISCONNECT_STOP_REASON)
            return True

        return False

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._safe_is_playing():
                self.poll_once()
                self._wake_event.clear()
                self._stop_event.wait(timeout=self.poll_interval_sec)
            else:
                with self._lock:
                    self._was_playing = False
                    self._had_external_output = False
                self._wake_event.wait(timeout=2.0)
                self._wake_event.clear()

    def start(self) -> bool:
        """Start background guard thread when enabled and a probe backend is available."""
        if not self.enabled:
            return False
        if self._probe_fn is None and not self._which("termux-audio-info") and not self._hint_logged:
            self._hint_logged = True
            logger.info(TERMUX_API_INSTALL_HINT)
        if self.backend_name == "none":
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._wake_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="AudioOutputGuard",
                daemon=True,
            )
            self._thread.start()
            return True

    def notify_playback_started(self) -> None:
        """Wake the idle guard thread immediately when playback starts or resumes."""
        self._wake_event.set()

    def stop(self) -> None:
        """Stop the background guard thread cleanly without leaking resources."""
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
            self._was_playing = False
            self._had_external_output = False
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
