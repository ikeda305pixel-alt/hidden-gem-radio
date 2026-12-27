"""Stage 2 Precision Scoring & Stage 3 Re-Ranking with Per-Station 3-Layer Stable MIR Learning.

Per-station completely isolated 3-layer effective preference synthesis:
    W_effective[s] = 0.75 * W_calibrated_anchor[s] + 0.20 * W_slow_learned[s] + 0.05 * W_session_mood[s]

Bounded slow learning rule (prevents single-click drift or cross-station bleed):
  - GOOD: +1.0, BAD: -1.0, COMPLETE (>=70%): +0.35, EARLY_SKIP (<15s): -0.40
  - lr = 0.03, per-step change clipped to [-0.02, +0.02], L2 pull toward calibrated anchor.

Stage 3 Re-Ranking:
  - Enforces 5-track recent artist cooldown (no duplicate artist in last 5 tracks).
  - Balances 80% Exploitation (high-score semi-classics / hidden gems) + 20% Exploration (co-occurring cult/chic gems).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import pickle
import re
import shutil
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from mabwiser.mab import MAB, LearningPolicy

from src.db import RadioDatabase
from src.models import (
    LEGACY_STATION_ID_MAP,
    RankedCandidate,
    StationConfig,
    TrackEntity,
    normalize_artist,
)
from src.recommender.audio_mir import (
    MIR_DIM,
    AudioMIRExtractor,
    summarize_4_layers,
)
from src.recommender.calibrate_profile import default_station_profile_vectors
from src.recommender.theory_features import (
    THEORY_AXIS_KEYS,
    AudioTheorySignal,
    TheoryFeatureExtractor,
)

logger = logging.getLogger(__name__)

_OOV_TAG_BUCKETS = 8
_DECADE_BUCKETS = 6  # <1990, 1990s, 2000s, 2010s, 2020s+, unknown
_VIEW_BUCKETS = 5    # <10k, 10k-50k, 50k-200k, 200k-500k, >=500k/unknown
_TIME_BUCKETS = 4    # morning, afternoon, evening, late_night
_WATCH_PLAYLIST_SOURCES = {"watch_playlist", "ytmusic_watch_playlist", "related_artist_deep_cut"}
THEORY_CONTEXT_DIM = 10

# 3-layer stable synthesis coefficients
ALPHA_ANCHOR = 0.75
ALPHA_SLOW = 0.20
ALPHA_SESSION = 0.05

# Bounded slow-learning hyperparameters
SLOW_LR = 0.03
SLOW_STEP_CLIP = 0.02
SLOW_L2_ANCHOR = 0.02

# Fast & Furious Drive tuning constants
FAST_FURIOUS_NEGATIVE_STYLE_RE = re.compile(
    r"\b(?:salsa|merengue|bachata|cumbia|mariachi|chicano\s+oldies|oldies|hardstyle|drill)\b",
    re.IGNORECASE,
)
_FAST_FURIOUS_LATIN_STYLE_RE = re.compile(
    r"(?:\b(?:ozuna|j\s*balvin|pitbull|don\s*omar|daddy\s*yankee|maluma|bad\s*bunny|"
    r"nicky\s*jam|farruko|anuel|rauw|karol\s*g|becky\s*g|wisin|yandel|feid|sech|"
    r"mamacita|ay\s*vamos|oye|hey\s*ma|bandoleros|danza\s*kuduro|con\s*calma|"
    r"reggaeton|dembow|latin|urbano|perreo)\b|[áéíóúñ¿¡])",
    re.IGNORECASE,
)


# Generalized per-station negative style keywords (synced with config/music_theory_profile.yaml)
DEFAULT_STATION_NEGATIVE_STYLES: dict[str, tuple[str, ...]] = {
    "pes_passion_groove": (
        "heavy metal", "death metal", "hardstyle", "drill", "dubstep", "gabber", "enka", "lullaby", "chicano oldies",
    ),
    "parisian_chic_disco": (
        "heavy metal", "death metal", "hardstyle", "drill", "dubstep", "screamo", "gangsta rap", "enka", "mariachi",
    ),
    "us_hiphop_bouncy": (
        "hardstyle", "heavy metal", "death metal", "drill", "lullaby", "ambient", "classical", "enka", "opera",
        "salsa", "mariachi", "chicano oldies",
    ),
    "japan_hiphop_street": (
        "enka", "lullaby", "idol", "anime opening", "hardstyle", "heavy metal", "death metal", "classical", "mariachi",
    ),
    "edm_dance_party": (
        "ukg", "uk garage", "2-step", "speed garage", "bassline", "lo-fi", "lofi", "boom bap",
        "acoustic ballad", "ballad", "drill", "heavy metal", "death metal", "enka", "lullaby", "tropical house",
    ),
    "ukg_bass_bounce": (
        "big room", "hardstyle", "trance", "dubstep", "riddim", "lo-fi", "lofi",
        "acoustic ballad", "ballad", "heavy metal", "enka", "salsa", "mariachi", "tropical house",
    ),
    "melodic_rap_alt": (
        "hardstyle", "salsa", "merengue", "bachata", "cumbia", "mariachi", "enka",
        "happy hardcore", "gabber", "classical",
    ),
    "jpop_citypop_groove": (
        "heavy metal", "death metal", "hardstyle", "drill", "dubstep", "screamo", "enka", "gabber",
        "chicano oldies", "ballad", "バラード",
    ),
    "old_school_hiphop": (
        "hyperpop", "rage trap", "drill", "hardstyle", "dubstep", "edm", "big room", "trance",
        "salsa", "mariachi", "enka", "lullaby", "ballad", "ambient",
    ),
    "lofi_jazz_sampling": (
        "hardstyle", "dubstep", "big room", "edm", "drill", "heavy metal", "death metal",
        "screamo", "gabber", "happy hardcore", "riddim", "ballad", "バラード", "ambient", "sleep music",
    ),
    "fast_furious_drive": (
        "salsa", "merengue", "bachata", "cumbia", "mariachi", "chicano oldies", "oldies", "hardstyle", "drill",
    ),
    "modern_country_crossover": (
        "classic country", "traditional country", "honky tonk", "bluegrass", "country ballad",
        "oldies", "gospel", "acoustic lullaby", "slow country", "unplugged ballad",
    ),
}

# Modern Country Crossover tuning constants
MODERN_COUNTRY_NEGATIVE_STYLE_RE = re.compile(
    r"\b(?:classic\s+country|traditional\s+country|honky\s+tonk|bluegrass|country\s+ballad|"
    r"oldies|gospel|acoustic\s+lullaby|slow\s+country|unplugged\s+ballad)\b",
    re.IGNORECASE,
)
_MODERN_COUNTRY_EDM_STYLE_RE = re.compile(
    r"\b(?:avicii|vigiland|pitbull|kesha|ke\$ha|marshmello|diplo|dasha|"
    r"kane\s+brown|walker\s+hayes|sam\s+hunt|thomas\s+wesley|"
    r"wake\s+me\s+up|hey\s+brother|timber|friday\s+night|miles\s+on\s+it|austin|"
    r"fancy\s+like|body\s+like\s+a\s+back\s+road|"
    r"country\s*edm|country\s*pop|folktronica|4\s*on\s*the\s*floor|house|dance)\b",
    re.IGNORECASE,
)
_MODERN_COUNTRY_TRAP_STYLE_RE = re.compile(
    r"\b(?:lil\s+nas\s+x|billy\s+ray\s+cyrus|blanco\s+brown|shaboozey|breland|"
    r"post\s+malone|morgan\s+wallen|bebe\s+rexha|florida\s+georgia\s+line|nelly|"
    r"old\s+town\s+road|the\s+git\s+up|a\s+bar\s+song|tipsy|my\s+truck|meant\s+to\s+be|cruise|"
    r"country\s*trap|trailer\s*trap|808|hip\s*hop|rap|trap|banjo)\b",
    re.IGNORECASE,
)

# Real-device GOOD/BAD calibration (~100 feedback samples): beatless ballads vs groove+hook winners
_PURE_BALLAD_META_RE = re.compile(
    r"(?:\b(?:piano\s+ballad|acoustic\s+ballad|slow\s+ballad|power\s+ballad|ballad|"
    r"sono\s+solo\s+parole|duvet)\b|(?:バラード|ラブバラード|泣ける曲))",
    re.IGNORECASE,
)
STATION_GOOD_AFFINITY_RE: dict[str, re.Pattern[str]] = {
    "us_hiphop_bouncy": re.compile(
        r"\b(?:connor\s+price|nic\s+d|shotgun\s+willy|bbno|kyle|bouncy\s+rap|bounce)\b",
        re.IGNORECASE,
    ),
    "fast_furious_drive": re.compile(
        r"\b(?:delinquent\s+habits|teriyaki\s+boyz|g-?eazy|dembow|reggaeton|street\s+drive)\b",
        re.IGNORECASE,
    ),
    "edm_dance_party": re.compile(
        r"\b(?:chris\s+lake|riton|justice|tech\s+house|french\s+electro|bass\s+house|avicii|calvin\s+harris)\b",
        re.IGNORECASE,
    ),
    "ukg_bass_bounce": re.compile(
        r"\b(?:mph|notion|sammy\s+virji|interplanetary\s+criminal|conducta|oppidan|2-?step|speed\s+garage|uk\s+garage|ukg)\b",
        re.IGNORECASE,
    ),
    "jpop_citypop_groove": re.compile(
        r"(?:\b(?:vaundy|sirup|sakanaction|hybs|suchmos|kroi|nulbarich|city\s*pop|funk)\b|サカナクション)",
        re.IGNORECASE,
    ),
    "lofi_jazz_sampling": re.compile(
        r"\b(?:nujabes|saib\.?|j\s*dilla|uyama\s+hiroto|haruka\s+nakamura|jazz\s*hop|jazzy\s+beats?)\b",
        re.IGNORECASE,
    ),
    "old_school_hiphop": re.compile(
        r"\b(?:fugees|pharoahe\s+monch|raekwon|pharcyde|mobb\s+deep|gang\s+starr|tribe\s+called\s+quest|boom\s+bap)\b",
        re.IGNORECASE,
    ),
    "modern_country_crossover": re.compile(
        r"\b(?:country\s*edm|country\s*trap|folktronica|stomp\s*(?:&|and)?\s*clap|"
        r"shaboozey|blanco\s+brown|morgan\s+wallen|kane\s+brown|breland|dasha|"
        r"florida\s+georgia\s+line|walker\s+hayes|sam\s+hunt|bailey\s+zimmerman|"
        r"wake\s+me\s+up|hey\s+brother|old\s+town\s+road|the\s+git\s+up|timber|friday\s+night)\b",
        re.IGNORECASE,
    ),
}
STATION_SOFT_PENALTY_RE: dict[str, re.Pattern[str]] = {
    "edm_dance_party": re.compile(
        r"\b(?:steve\s+aoki|sam\s+feldt|cheat\s+codes|tropical\s+house|future\s+bass\s+pop)\b",
        re.IGNORECASE,
    ),
    "ukg_bass_bounce": re.compile(
        r"\b(?:steve\s+aoki|sam\s+feldt|cheat\s+codes|tropical\s+house)\b",
        re.IGNORECASE,
    ),
    "jpop_citypop_groove": re.compile(
        r"\b(?:lemon|however|slow\s+ballad|love\s+ballad)\b",
        re.IGNORECASE,
    ),
    "lofi_jazz_sampling": re.compile(
        r"\b(?:sono\s+solo\s+parole|duvet|butter|sleep\s+music|rain\s+sounds)\b",
        re.IGNORECASE,
    ),
    "old_school_hiphop": re.compile(
        r"\b(?:butter|slow\s+ballad|mumble\s+rap)\b",
        re.IGNORECASE,
    ),
}


def score_station_good_bad_calibration(
    station_id: str,
    meta_text: str,
    *,
    has_mir_vector: bool = False,
    mir_vec: np.ndarray | None = None,
    t5_score: float | None = None,
    already_neg_hit: bool = False,
) -> float:
    """Apply real-device GOOD/BAD calibration adjustment (beatless ballad penalty + groove/hook boost + station affinity)."""
    adj = 0.0
    if not already_neg_hit and _PURE_BALLAD_META_RE.search(meta_text):
        adj -= 0.28
    if has_mir_vector and mir_vec is not None and len(mir_vec) >= 8:
        a2_clarity = float(mir_vec[1])
        a4_bass = float(mir_vec[3])
        b4_hpr = float(mir_vec[7])
        if a2_clarity < 0.38 and a4_bass < 0.32 and b4_hpr > 0.72:
            adj -= 0.24
    if (
        mir_vec is not None
        and len(mir_vec) >= 4
        and t5_score is not None
        and float(mir_vec[1]) >= 0.70
        and float(mir_vec[3]) >= 0.55
        and float(t5_score) >= 0.78
    ):
        adj += 0.08
    good_re = STATION_GOOD_AFFINITY_RE.get(station_id)
    if good_re is not None and good_re.search(meta_text):
        adj += 0.16
    soft_re = STATION_SOFT_PENALTY_RE.get(station_id)
    if soft_re is not None and soft_re.search(meta_text):
        adj -= 0.28
    return adj

_NEG_STYLE_REGEX_CACHE: dict[tuple[str, ...], re.Pattern[str]] = {}


def _compile_negative_style_regex(keywords: list[str] | tuple[str, ...]) -> re.Pattern[str] | None:
    cleaned = tuple(dict.fromkeys(str(k).strip().lower() for k in keywords if str(k).strip()))
    if not cleaned:
        return None
    cached = _NEG_STYLE_REGEX_CACHE.get(cleaned)
    if cached is not None:
        return cached
    parts: list[str] = []
    for kw in cleaned:
        if all(ord(ch) < 128 for ch in kw):
            escaped = r"\s+".join(re.escape(tok) for tok in kw.split())
            parts.append(rf"\b{escaped}\b")
        else:
            parts.append(re.escape(kw))
    compiled = re.compile("(?:" + "|".join(parts) + ")", re.IGNORECASE)
    _NEG_STYLE_REGEX_CACHE[cleaned] = compiled
    return compiled


def get_station_negative_style_regex(
    station_id: str,
    station_config: StationConfig | None = None,
) -> re.Pattern[str] | None:
    """Return compiled negative-style regex for a station (config keywords override defaults)."""
    if station_config is not None and station_config.negative_style_keywords:
        return _compile_negative_style_regex(station_config.negative_style_keywords)
    default_kws = DEFAULT_STATION_NEGATIVE_STYLES.get(station_id)
    if not default_kws:
        return None
    return _compile_negative_style_regex(default_kws)


def score_fast_furious_bpm(bpm: float | None) -> float:
    """BPM sweet-spot adjustment for fast_furious_drive (90-108 peak, <=116 tolerance)."""
    if bpm is None or bpm <= 0.0:
        return 0.0
    val = float(bpm)
    if 90.0 <= val <= 108.0:
        return 0.22
    if 108.0 < val <= 116.0:
        return 0.06
    if 82.0 <= val < 90.0:
        return 0.02
    if 116.0 < val <= 120.0:
        return -0.08
    if val > 132.0:
        return -0.34
    if val > 120.0:
        return -0.26
    return -0.26


def score_modern_country_bpm(bpm: float | None) -> float:
    """Dual BPM sweet-spot adjustment for modern_country_crossover (94-106 trap, 122-136 EDM, 66-70 half-time)."""
    if bpm is None or bpm <= 0.0:
        return 0.0
    val = float(bpm)
    if 66.0 <= val <= 70.0:
        eff = val * 2.0
        return 0.22 if 122.0 <= eff <= 136.0 else 0.10
    if (94.0 <= val <= 106.0) or (122.0 <= val <= 136.0):
        return 0.22
    if (
        (88.0 <= val < 94.0)
        or (106.0 < val <= 112.0)
        or (116.0 <= val < 122.0)
        or (136.0 < val <= 142.0)
    ):
        return 0.06
    if (80.0 <= val < 88.0) or (112.0 < val < 116.0):
        return 0.0
    if val < 80.0:
        return -0.28
    return -0.22


def score_station_bpm(
    station_id: str,
    bpm: float | None,
    station_config: StationConfig | None = None,
) -> float:
    """Generalized per-station BPM zone fit adjustment (preserves exact fast_furious_drive & dual-peak country curves)."""
    if station_id == "fast_furious_drive":
        return score_fast_furious_bpm(bpm)
    if station_id == "modern_country_crossover":
        return score_modern_country_bpm(bpm)
    if bpm is None or bpm <= 0.0 or station_config is None or not station_config.bpm_zones:
        return 0.0
    val = float(bpm)
    min_dist: float | None = None
    for zone in station_config.bpm_zones:
        parts = str(zone).strip().split("-", 1)
        if len(parts) != 2:
            continue
        try:
            lo = float(parts[0].strip())
            hi = float(parts[1].strip())
        except ValueError:
            continue
        if lo > hi:
            lo, hi = hi, lo
        if lo <= val <= hi:
            return 0.10
        dist = min(abs(val - lo), abs(val - hi))
        if min_dist is None or dist < min_dist:
            min_dist = dist
    if min_dist is None:
        return 0.0
    if min_dist <= 8.0:
        return 0.02
    if min_dist > 15.0:
        return -0.14
    return 0.0


def classify_fast_furious_style(
    artist: str,
    title: str = "",
    tags: list[str] | None = None,
    seed_artist: str | None = None,
) -> str:
    """Classify a fast_furious_drive track/seed as 'latin' or 'street' for 5:5 balancing."""
    text = " ".join([artist or "", title or "", " ".join(tags or []), seed_artist or ""])
    return "latin" if _FAST_FURIOUS_LATIN_STYLE_RE.search(text) else "street"


def classify_modern_country_style(
    artist: str,
    title: str = "",
    tags: list[str] | None = None,
    seed_artist: str | None = None,
    bpm: float | None = None,
) -> str:
    """Classify a modern_country_crossover track/seed as 'edm' or 'trap' for dual-pocket balancing."""
    text = " ".join([artist or "", title or "", " ".join(tags or []), seed_artist or ""])
    edm_hit = bool(_MODERN_COUNTRY_EDM_STYLE_RE.search(text))
    trap_hit = bool(_MODERN_COUNTRY_TRAP_STYLE_RE.search(text))
    if edm_hit and not trap_hit:
        return "edm"
    if trap_hit and not edm_hit:
        return "trap"
    if bpm is not None and bpm > 0.0:
        val = float(bpm)
        if 118.0 <= val <= 135.0:
            return "edm"
        if (88.0 <= val <= 112.0) or (66.0 <= val <= 70.0):
            return "trap"
    return "trap" if trap_hit else "edm"


def _hash_bucket(text: str, num_buckets: int) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4).hexdigest()
    return int(digest, 16) % num_buckets


def _hidden_level(view_count: int | None, max_popularity_views: int) -> str:
    if view_count is None:
        return "発掘"
    if 300_000 <= view_count <= 50_000_000:
        return "S (名曲スイートスポット)"
    ratio = view_count / max(1, max_popularity_views)
    if view_count < 100_000:
        return "C (極小・要検証)"
    if view_count < 300_000 or ratio <= 0.25:
        return "A (隠れ名曲)"
    if view_count <= 500_000_000:
        return "B (準定番)"
    return "C (超定番)"


def _sigmoid(x: float) -> float:
    clipped = max(-10.0, min(10.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clipped))


class ContextualBanditRecommender:
    """Per-station 3-layer stable MIR + MABWiser LinUCB scorer and Stage 3 re-ranker."""

    def __init__(
        self,
        station_id: str,
        seed_tags: list[str],
        exploration_rate: float = 1.0,
        model_path: Path | str | None = None,
        seed: int = 42,
        station_config: StationConfig | None = None,
        theory_extractor: TheoryFeatureExtractor | None = None,
        mir_extractor: AudioMIRExtractor | None = None,
        db: RadioDatabase | None = None,
    ) -> None:
        self.station_id = station_id
        self.seed_tags = [t.strip().lower() for t in seed_tags if t and t.strip()]
        self.tag_vocab = list(dict.fromkeys(self.seed_tags))
        self.exploration_rate = float(max(0.05, exploration_rate))
        self.model_path = Path(model_path) if model_path else Path(f"data/bandit_{station_id}.pkl")
        self.seed = int(seed)
        self.station_config = station_config
        self.theory_extractor = theory_extractor or TheoryFeatureExtractor()
        self.db = db
        self.mir_extractor = mir_extractor or AudioMIRExtractor(db=db)
        self._lock = threading.Lock()

        # Per-station completely isolated 16-dim 3-layer profile state
        default_centroid, default_axis_w = default_station_profile_vectors(station_id)
        self._w_anchor = default_centroid.copy()
        self._axis_weights = default_axis_w.copy()
        self._w_slow = default_centroid.copy()
        self._w_session = default_centroid.copy()
        self._calibrated_from_db = False
        self._profile_updated_at = 0.0
        self._sample_counts: dict[str, int] = {}
        self._load_calibrated_profile_locked()

        # Primary tag/metadata LinUCB model (preserves backward compatibility)
        self._mab = MAB(
            arms=["play"],
            learning_policy=LearningPolicy.LinUCB(alpha=self.exploration_rate),
            seed=self.seed,
        )
        # 10-dimensional Theory DNA LinUCB model
        self._theory_mab = MAB(
            arms=["play"],
            learning_policy=LearningPolicy.LinUCB(alpha=self.exploration_rate),
            seed=self.seed,
        )
        self._n_updates = 0
        self._theory_n_updates = 0
        self._load_if_exists()

    def _load_calibrated_profile_locked(self, *, preserve_slow_if_loaded: bool = False) -> None:
        if self.db is None:
            return
        prof = self.db.get_station_profile(self.station_id)
        if not prof:
            return
        centroid = prof.get("centroid") or []
        axis_w = prof.get("axis_weights") or []
        slow_w = prof.get("slow_weights") or []
        updated_at = float(prof.get("updated_at") or 0.0)
        if len(centroid) == MIR_DIM and len(axis_w) == MIR_DIM:
            self._w_anchor = np.asarray(centroid, dtype=np.float64)
            self._axis_weights = np.asarray(axis_w, dtype=np.float64)
            if not preserve_slow_if_loaded:
                self._w_slow = (
                    np.asarray(slow_w, dtype=np.float64)
                    if len(slow_w) == MIR_DIM
                    else self._w_anchor.copy()
                )
                self._w_session = self._w_anchor.copy()
            self._calibrated_from_db = True
            self._profile_updated_at = updated_at
            self._sample_counts = dict(prof.get("sample_counts") or {})

    def _sync_external_profile_locked(self) -> None:
        """Detect external CLI calibrate_profile updates via updated_at and reload anchor/axis_weights."""
        if self.db is None:
            return
        prof = self.db.get_station_profile(self.station_id)
        if not prof:
            return
        updated_at = float(prof.get("updated_at") or 0.0)
        if updated_at > self._profile_updated_at + 1e-6:
            # Reload calibrated anchor & consistency weights while preserving online-learned slow_weights
            self._load_calibrated_profile_locked(preserve_slow_if_loaded=self._calibrated_from_db)

    def reload_calibrated_profile(self) -> None:
        """Reload calibrated anchor & consistency axis weights from SQLite without losing slow state."""
        with self._lock:
            self._load_calibrated_profile_locked()

    def get_effective_weights(self) -> np.ndarray:
        """Return W_effective[s] = 0.75 * W_anchor + 0.20 * W_slow + 0.05 * W_session."""
        with self._lock:
            return (
                ALPHA_ANCHOR * self._w_anchor
                + ALPHA_SLOW * self._w_slow
                + ALPHA_SESSION * self._w_session
            ).copy()

    def get_slow_weights(self) -> np.ndarray:
        with self._lock:
            return self._w_slow.copy()

    def get_calibrated_anchor(self) -> np.ndarray:
        with self._lock:
            return self._w_anchor.copy()

    def get_axis_weights(self) -> np.ndarray:
        with self._lock:
            return self._axis_weights.copy()

    @property
    def n_updates(self) -> int:
        with self._lock:
            return self._n_updates

    @property
    def theory_n_updates(self) -> int:
        with self._lock:
            return self._theory_n_updates

    @property
    def feature_dim(self) -> int:
        return (
            len(self.tag_vocab)
            + _OOV_TAG_BUCKETS
            + _DECADE_BUCKETS
            + _VIEW_BUCKETS
            + _TIME_BUCKETS
            + 1  # is_new_artist
            + 1  # is_watch_playlist_source
            + 1  # intercept bias
        )

    @staticmethod
    def compute_reward(
        event_type: str,
        listen_seconds: float | None = None,
        duration_seconds: float | None = None,
    ) -> float:
        """Map feedback event & listening progress to scalar bandit reward in [0.0, 1.0]."""
        ev = (event_type or "").strip().upper()
        if ev == "GOOD":
            return 1.0
        if ev == "COMPLETE":
            return 0.7
        if ev == "MID_SKIP":
            return 0.3
        if ev in {"BAD", "EARLY_SKIP"}:
            return 0.0

        # Derive from listening duration for generic SKIP / ENDED events
        if listen_seconds is not None and listen_seconds < 15.0:
            return 0.0
        if (
            listen_seconds is not None
            and duration_seconds is not None
            and duration_seconds > 0
            and (listen_seconds / duration_seconds) >= 0.7
        ):
            return 0.7
        if ev == "ENDED":
            return 0.7
        return 0.3

    @staticmethod
    def compute_theory_reward(
        event_type: str,
        listen_seconds: float | None = None,
        duration_seconds: float | None = None,
    ) -> float:
        """Signed reward for Theory DNA / MIR online learning:
        GOOD=+1.0, BAD=-1.0, COMPLETE (>=70%)=+0.35, EARLY_SKIP (<15s)=-0.40.
        """
        ev = (event_type or "").strip().upper()
        if ev == "GOOD":
            return 1.0
        if ev == "BAD":
            return -1.0
        if ev == "EARLY_SKIP":
            return -0.40
        if ev == "COMPLETE":
            return 0.35
        if ev == "MID_SKIP":
            return 0.0

        if listen_seconds is not None and listen_seconds < 15.0:
            return -0.40
        if (
            listen_seconds is not None
            and duration_seconds is not None
            and duration_seconds > 0
            and (listen_seconds / duration_seconds) >= 0.70
        ):
            return 0.35
        if ev == "ENDED":
            return 0.35
        return 0.0

    def featurize(
        self,
        track: TrackEntity,
        *,
        is_new_artist: bool,
        hour: int | None = None,
    ) -> np.ndarray:
        """Build legacy tag/metadata context vector for backward-compatible LinUCB."""
        vec = np.zeros(self.feature_dim, dtype=np.float64)
        offset = 0

        vocab_index = {tag: i for i, tag in enumerate(self.tag_vocab)}
        for tag in track.tags:
            norm_tag = tag.strip().lower()
            if not norm_tag:
                continue
            if norm_tag in vocab_index:
                vec[offset + vocab_index[norm_tag]] = 1.0
            else:
                bucket = _hash_bucket(norm_tag, _OOV_TAG_BUCKETS)
                vec[offset + len(self.tag_vocab) + bucket] = 1.0
        offset += len(self.tag_vocab) + _OOV_TAG_BUCKETS

        year = track.release_year
        if year is None:
            dec_idx = 5
        elif year < 1990:
            dec_idx = 0
        elif year < 2000:
            dec_idx = 1
        elif year < 2010:
            dec_idx = 2
        elif year < 2020:
            dec_idx = 3
        else:
            dec_idx = 4
        vec[offset + dec_idx] = 1.0
        offset += _DECADE_BUCKETS

        views = track.view_count
        if views is None or views < 0:
            view_idx = 4
        else:
            log_v = math.log10(views + 1.0)
            if log_v < 4.0:
                view_idx = 0
            elif log_v < 4.7:
                view_idx = 1
            elif log_v < 5.3:
                view_idx = 2
            elif log_v < 5.7:
                view_idx = 3
            else:
                view_idx = 4
        vec[offset + view_idx] = 1.0
        offset += _VIEW_BUCKETS

        h = datetime.now().hour if hour is None else int(hour) % 24
        if 5 <= h < 11:
            tod_idx = 0
        elif 11 <= h < 17:
            tod_idx = 1
        elif 17 <= h < 23:
            tod_idx = 2
        else:
            tod_idx = 3
        vec[offset + tod_idx] = 1.0
        offset += _TIME_BUCKETS

        vec[offset] = 1.0 if is_new_artist else 0.0
        vec[offset + 1] = 1.0 if track.source in _WATCH_PLAYLIST_SOURCES else 0.0
        vec[offset + 2] = 1.0
        return vec

    def featurize_theory(
        self,
        track: TrackEntity,
        *,
        max_popularity_views: int = 500_000_000,
        hour: int | None = None,
        audio_signal: AudioTheorySignal | None = None,
    ) -> np.ndarray:
        """Build 10-dimensional Theory DNA context vector."""
        cap = (
            self.station_config.max_popularity_views
            if self.station_config is not None
            else max_popularity_views
        )
        return self.theory_extractor.extract_vector(
            track,
            station=self.station_config,
            max_popularity_views=cap,
            hour=hour,
            audio_signal=audio_signal,
        )

    def featurize_mir(
        self,
        track: TrackEntity,
        *,
        allow_network: bool = False,
    ) -> tuple[np.ndarray, float | None]:
        """Extract 16-dimensional real MIR + co-occurrence + sweetspot + cult-chic vector."""
        vec16, est_bpm, _src = self.mir_extractor.extract_16d_vector(track, allow_network=allow_network)
        return vec16, est_bpm

    def update(
        self,
        track: TrackEntity,
        *,
        event_type: str,
        listen_seconds: float | None = None,
        duration_seconds: float | None = None,
        is_new_artist: bool = True,
        hour: int | None = None,
        audio_signal: AudioTheorySignal | None = None,
    ) -> float:
        """Thread-safely update per-station bounded 3-layer MIR weights and LinUCB with atomic save & rollback."""
        reward = self.compute_reward(event_type, listen_seconds, duration_seconds)
        signed_reward = self.compute_theory_reward(event_type, listen_seconds, duration_seconds)
        context = self.featurize(track, is_new_artist=is_new_artist, hour=hour).reshape(1, -1)
        theory_context = self.featurize_theory(track, hour=hour, audio_signal=audio_signal).reshape(1, -1)
        mir_vec, _bpm = self.featurize_mir(track, allow_network=False)

        with self._lock:
            # Reload externally calibrated centroid/axis_weights if CLI calibrate_profile updated SQLite
            self._sync_external_profile_locked()

            prev_n_updates = self._n_updates
            prev_theory_n_updates = self._theory_n_updates
            prev_mab_snapshot = pickle.dumps(self._mab)
            prev_theory_snapshot = pickle.dumps(self._theory_mab)
            prev_slow = self._w_slow.copy()
            prev_session = self._w_session.copy()
            prev_disk_bytes = self.model_path.read_bytes() if self.model_path.exists() else None
            saved_to_disk = False
            try:
                if self._n_updates == 0:
                    self._mab.fit(decisions=["play"], rewards=[reward], contexts=context)
                else:
                    self._mab.partial_fit(decisions=["play"], rewards=[reward], contexts=context)

                if self._theory_n_updates == 0:
                    self._theory_mab.fit(decisions=["play"], rewards=[signed_reward], contexts=theory_context)
                else:
                    self._theory_mab.partial_fit(decisions=["play"], rewards=[signed_reward], contexts=theory_context)

                # Bounded per-station 3-layer MIR slow update (lr=0.03, clip ±0.02, L2 pull to calibrated anchor)
                if abs(signed_reward) > 1e-9:
                    raw_step = (
                        SLOW_LR * signed_reward * (mir_vec - self._w_slow)
                        - SLOW_L2_ANCHOR * (self._w_slow - self._w_anchor)
                    )
                    clipped_step = np.clip(raw_step, -SLOW_STEP_CLIP, SLOW_STEP_CLIP)
                    self._w_slow = np.clip(self._w_slow + clipped_step, 0.0, 1.0)

                    session_step = np.clip(
                        0.06 * signed_reward * (mir_vec - self._w_session),
                        -SLOW_STEP_CLIP,
                        SLOW_STEP_CLIP,
                    )
                    self._w_session = np.clip(self._w_session + session_step, 0.0, 1.0)

                self._n_updates += 1
                self._theory_n_updates += 1
                self._save_locked()
                saved_to_disk = True

                # Always persist slow_weights to SQLite (even before calibration) using a partial update
                # so externally calibrated centroid & axis_weights are NEVER overwritten!
                if self.db is not None:
                    self.db.update_station_slow_weights(
                        station_id=self.station_id,
                        slow_weights=[round(float(x), 5) for x in self._w_slow],
                        default_centroid=[round(float(x), 5) for x in self._w_anchor],
                        default_axis_weights=[round(float(x), 5) for x in self._axis_weights],
                    )
            except Exception:
                self._n_updates = prev_n_updates
                self._theory_n_updates = prev_theory_n_updates
                self._mab = pickle.loads(prev_mab_snapshot)
                self._theory_mab = pickle.loads(prev_theory_snapshot)
                self._w_slow = prev_slow
                self._w_session = prev_session
                if saved_to_disk:
                    try:
                        if prev_disk_bytes is not None:
                            self.model_path.write_bytes(prev_disk_bytes)
                        elif self.model_path.exists():
                            self.model_path.unlink()
                    except OSError:
                        pass
                raise
        return reward

    def get_learned_theory_profile(self) -> dict[str, Any]:
        """Return 5-axis summary + 4-layer real MIR calibrated preference profile for this station."""
        prior = self.theory_extractor.get_station_prior_vector(self.station_config)
        with self._lock:
            t_updates = self._theory_n_updates
            w_eff = (
                ALPHA_ANCHOR * self._w_anchor
                + ALPHA_SLOW * self._w_slow
                + ALPHA_SESSION * self._w_session
            ).copy()
            calibrated = self._calibrated_from_db
            sample_counts = dict(self._sample_counts)
            beta: np.ndarray | None = None
            if t_updates > 0:
                model = self._theory_mab._imp.arm_to_model.get("play")
                if model is not None and getattr(model, "beta", None) is not None and len(model.beta) >= 5:
                    beta = np.array(model.beta[:5], dtype=np.float64)

        learn_blend = min(0.85, t_updates / (t_updates + 6.0)) if t_updates > 0 else 0.0
        axes_out: list[dict[str, Any]] = []
        scores_map: dict[str, float] = {}

        for idx, ax in enumerate(THEORY_AXIS_KEYS):
            meta = self.theory_extractor.axes_meta.get(ax, {})
            prior_val = float(prior[ax])
            if beta is not None:
                raw_w = float(beta[idx])
                learned_val = _sigmoid(raw_w * 2.2)
                blended = (1.0 - learn_blend) * prior_val + learn_blend * learned_val
            else:
                raw_w = 0.0
                blended = prior_val

            score = round(float(max(0.0, min(1.0, blended))), 3)
            scores_map[ax] = score
            axes_out.append(
                {
                    "axis": ax,
                    "key": meta.get("key", ax.lower()),
                    "label_ja": meta.get("label_ja", ax),
                    "label_en": meta.get("label_en", ax),
                    "score": score,
                    "prior": round(prior_val, 3),
                    "learned_weight": round(raw_w, 4),
                }
            )

        layers_dict = summarize_4_layers(w_eff)
        return {
            "station_id": self.station_id,
            "updates": t_updates,
            "calibrated": calibrated,
            "sample_counts": sample_counts,
            "scores": scores_map,
            "axes": axes_out,
            "layers": list(layers_dict.values()),
            "effective_mir_vector": [round(float(x), 4) for x in w_eff],
        }

    def _score_mir_precision(
        self,
        mir_matrix: np.ndarray,
        w_effective: np.ndarray,
        axis_weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stage 2 Precision Scoring: weighted 16-dim acoustic similarity + scene/sweetspot quality."""
        aw = np.maximum(0.1, axis_weights)
        aw_norm = aw / float(np.sum(aw))

        # 1. Weighted closeness across all 16 MIR dims (especially acoustic A1..C4)
        l1_dist = np.sum(np.abs(mir_matrix - w_effective[None, :]) * aw_norm[None, :], axis=1)
        closeness = np.clip(1.0 - l1_dist * 1.45, 0.0, 1.0)

        # 2. Weighted cosine similarity on 12-dim acoustic core (A1..C4)
        sqrt_a = np.sqrt(aw[:12])
        a_cand = mir_matrix[:, :12] * sqrt_a[None, :]
        a_tgt = w_effective[:12] * sqrt_a
        denom = np.maximum(1e-9, np.linalg.norm(a_cand, axis=1) * float(np.linalg.norm(a_tgt)))
        acoustic_cos = np.clip(np.dot(a_cand, a_tgt) / denom, 0.0, 1.0)

        # 3. Stage 1 co-occurrence + Deezer rank + YouTube 300k-50M sweetspot + PES/Emily cult-chic similarity
        d1_cooc = mir_matrix[:, 12]
        d2_rank = mir_matrix[:, 13]
        d3_views = mir_matrix[:, 14]
        d4_cult = mir_matrix[:, 15]

        exploit = (
            0.35 * closeness
            + 0.25 * acoustic_cos
            + 0.16 * d1_cooc
            + 0.10 * d2_rank
            + 0.14 * d3_views
        )
        # Exploration crossover affinity prioritizes co-occurring PES/Emily cult-chic gems
        crossover_explore = 0.45 * d1_cooc + 0.35 * d4_cult + 0.20 * d3_views
        return exploit, crossover_explore

    def rank_candidates(
        self,
        candidates: list[TrackEntity],
        *,
        seen_artists: set[str],
        max_popularity_views: int = 500_000_000,
        hour: int | None = None,
        limit: int = 3,
        recent_artists: list[str] | None = None,
        recent_mir_vectors: list[list[float]] | None = None,
        recent_seed_artists: list[str] | None = None,
    ) -> list[RankedCandidate]:
        """Stage 2 Precision Scoring + Stage 3 Re-Ranking (artist cooldown + MMR + seed diversity + 30-40% explore)."""
        if not candidates:
            return []
        if self.station_id == "modern_country_crossover":
            from src.models import has_modern_country_anchor

            candidates = [
                tr
                for tr in candidates
                if has_modern_country_anchor(title=tr.title, artist=tr.artist, tags=tr.tags)
            ]
            if not candidates:
                return []

        X = np.vstack(
            [
                self.featurize(
                    track,
                    is_new_artist=(normalize_artist(track.artist) not in seen_artists),
                    hour=hour,
                )
                for track in candidates
            ]
        )
        X_theory = np.vstack(
            [
                self.featurize_theory(
                    track,
                    max_popularity_views=max_popularity_views,
                    hour=hour,
                )
                for track in candidates
            ]
        )
        mir_results = [self.featurize_mir(track, allow_network=False) for track in candidates]
        X_mir = np.vstack([pair[0] for pair in mir_results])
        measured_bpms = [pair[1] for pair in mir_results]

        has_theory_station = bool(self.station_config and self.station_config.target_theory_vector)
        target_prior = self.theory_extractor.get_station_prior_vector(self.station_config)
        target_vec5 = np.array([target_prior[ax] for ax in THEORY_AXIS_KEYS], dtype=np.float64)

        with self._lock:
            self._sync_external_profile_locked()
            n_updates = self._n_updates
            theory_updates = self._theory_n_updates
            w_eff = (
                ALPHA_ANCHOR * self._w_anchor
                + ALPHA_SLOW * self._w_slow
                + ALPHA_SESSION * self._w_session
            ).copy()
            axis_w = self._axis_weights.copy()
            has_calibrated = self._calibrated_from_db

            if n_updates == 0:
                base_explore = self.exploration_rate * np.linalg.norm(X, axis=1)
                tag_overlap = np.array(
                    [len(set(t.tags) & set(self.seed_tags)) * 0.05 for t in candidates],
                    dtype=np.float64,
                )
                base_exploit = tag_overlap
                base_total = base_exploit + base_explore
            else:
                raw_exp = self._mab.predict_expectations(contexts=X)
                exp_list = [raw_exp] if isinstance(raw_exp, dict) else list(raw_exp)
                base_total = np.array([float(item["play"]) for item in exp_list], dtype=np.float64)
                lin_model = self._mab._imp.arm_to_model["play"]
                base_exploit = np.dot(X, lin_model.beta)
                base_explore = np.maximum(0.0, base_total - base_exploit)

            if theory_updates == 0:
                t_norms = np.linalg.norm(X_theory[:, :5], axis=1) * (np.linalg.norm(target_vec5) + 1e-9)
                cosine = np.dot(X_theory[:, :5], target_vec5) / np.maximum(1e-9, t_norms)
                t6_bonus = 0.25 * X_theory[:, 5] + 0.25 * X_theory[:, 6] + 0.10 * X_theory[:, 7]
                theory_exploit = 0.60 * cosine + t6_bonus
                theory_explore = self.exploration_rate * 0.35 * np.linalg.norm(X_theory, axis=1)
                theory_total = theory_exploit + theory_explore
            else:
                raw_t = self._theory_mab.predict_expectations(contexts=X_theory)
                t_list = [raw_t] if isinstance(raw_t, dict) else list(raw_t)
                theory_total = np.array([float(item["play"]) for item in t_list], dtype=np.float64)
                t_model = self._theory_mab._imp.arm_to_model["play"]
                theory_exploit = np.dot(X_theory, t_model.beta)
                theory_explore = np.maximum(0.0, theory_total - theory_exploit)

        mir_exploit, mir_crossover = self._score_mir_precision(X_mir, w_eff, axis_w)
        mir_total = mir_exploit + 0.15 * self.exploration_rate * mir_crossover

        # Blend weights: calibrated/MIR stations lean heavily on real 16-dim MIR + theory;
        # legacy tag-only stations preserve tag LinUCB dominance for backward compatibility.
        if has_theory_station or has_calibrated:
            w_mir = 0.50
            w_theory = 0.35
            w_base = 0.15
        else:
            w_mir = 0.10
            w_theory = 0.10
            w_base = 0.80

        exploit_scores = w_base * base_exploit + w_theory * theory_exploit + w_mir * mir_exploit
        explore_scores = w_base * base_explore + w_theory * theory_explore + w_mir * mir_crossover
        total_scores = w_base * base_total + w_theory * theory_total + w_mir * mir_total

        # Stage 3 MMR Diversity Penalty against recent 5 played 16-dim MIR vectors:
        # mmr = 0.75 * relevance - 0.25 * max_sim_to_recent_5
        recent_vecs: list[np.ndarray] = []
        for rv in (recent_mir_vectors or [])[:5]:
            arr = np.asarray(rv, dtype=np.float64).ravel()
            if arr.shape[0] >= MIR_DIM:
                arr = arr[:MIR_DIM]
            elif arr.shape[0] >= 12:
                arr = np.pad(arr, (0, MIR_DIM - arr.shape[0]), constant_values=0.5)
            else:
                continue
            norm = float(np.linalg.norm(arr))
            if norm > 1e-9:
                recent_vecs.append(arr / norm)

        if recent_vecs:
            cand_norms = np.maximum(1e-9, np.linalg.norm(X_mir, axis=1, keepdims=True))
            X_mir_unit = X_mir / cand_norms
            recent_mat = np.vstack(recent_vecs)  # shape: (R, 16)
            sim_mat = np.clip(X_mir_unit @ recent_mat.T, 0.0, 1.0)
            max_sim = np.max(sim_mat, axis=1)
            total_scores = 0.75 * total_scores - 0.25 * max_sim

        # Unverified-MIR / Low-View Single-Seed Penalty:
        # Never let unmeasured fallback vectors (BPM unmeasured & no Deezer/MIR cache) masquerade as top Exploit picks.
        for idx, track in enumerate(candidates):
            is_unverified_mir = (
                measured_bpms[idx] is None
                and not track.mir_vector
                and track.deezer_id is None
            )
            if is_unverified_mir:
                total_scores[idx] -= 0.22
                if (
                    track.cooccurrence_count < 2
                    and track.view_count is not None
                    and track.view_count < 50_000
                ):
                    total_scores[idx] -= 0.18

        # Generalized per-station BPM zone fit & negative-style penalty (exact curve preserved for fast_furious_drive)
        neg_re = get_station_negative_style_regex(self.station_id, self.station_config)
        is_mc_cross = self.station_id == "modern_country_crossover"
        if is_mc_cross:
            from src.models import has_modern_country_anchor, is_pure_edm_drift
        for idx, track in enumerate(candidates):
            eff_bpm = measured_bpms[idx] if measured_bpms[idx] is not None else track.deezer_bpm
            bpm_adj = score_station_bpm(self.station_id, eff_bpm, self.station_config)
            mc_drift_adj = 0.0
            if is_mc_cross:
                if is_pure_edm_drift(title=track.title, artist=track.artist, tags=track.tags):
                    bpm_adj = min(0.0, bpm_adj)
                    mc_drift_adj = -0.65
                elif has_modern_country_anchor(title=track.title, artist=track.artist, tags=track.tags):
                    mc_drift_adj = 0.35
            if bpm_adj != 0.0:
                total_scores[idx] += bpm_adj
                exploit_scores[idx] += bpm_adj
            if mc_drift_adj != 0.0:
                total_scores[idx] += mc_drift_adj
                exploit_scores[idx] += mc_drift_adj
            meta_text = " ".join(
                [
                    track.title or "",
                    track.artist or "",
                    " ".join(track.tags or []),
                    track.discovery_route or "",
                    track.seed_artist or "",
                ]
            )
            neg_hit = False
            if neg_re is not None and neg_re.search(meta_text):
                total_scores[idx] -= 0.45
                exploit_scores[idx] -= 0.45
                neg_hit = True
            gb_adj = score_station_good_bad_calibration(
                self.station_id,
                meta_text,
                has_mir_vector=bool(track.mir_vector),
                mir_vec=X_mir[idx],
                t5_score=float(X_theory[idx, 4]),
                already_neg_hit=neg_hit,
            )
            if gb_adj != 0.0:
                total_scores[idx] += gb_adj
                exploit_scores[idx] += gb_adj

        # Stage 3 Consecutive-Seed Penalty: strongly penalize candidates sharing seed_artist
        # with the recent 2-3 played tracks to prevent single-seed loops.
        recent_seed_list = [
            normalize_artist(s) for s in (recent_seed_artists or [])[:3] if normalize_artist(s)
        ]
        recent_seed_counts: dict[str, int] = {}
        for s_norm in recent_seed_list:
            recent_seed_counts[s_norm] = recent_seed_counts.get(s_norm, 0) + 1
        if recent_seed_counts:
            for idx, track in enumerate(candidates):
                cand_seed = normalize_artist(track.seed_artist or "")
                if cand_seed and cand_seed in recent_seed_counts:
                    repeats = recent_seed_counts[cand_seed]
                    penalty = 0.35 + 0.15 * min(2, repeats - 1)
                    total_scores[idx] -= penalty

        scored: list[tuple[RankedCandidate, float]] = []
        seed_tag_set = set(self.seed_tags)
        for idx, track in enumerate(candidates):
            exploit = float(exploit_scores[idx])
            explore = float(explore_scores[idx])
            total = float(total_scores[idx])
            mode = "活用" if (n_updates > 0 and exploit >= explore) else "探索"
            matched = [t for t in track.tags if t in seed_tag_set]
            if not matched and track.tags:
                matched = track.tags[:3]
            t_vec = X_theory[idx]
            m_vec = X_mir[idx]
            explanation = self.theory_extractor.build_explanation(
                t_vec,
                station=self.station_config,
                track=track,
            )
            layers = summarize_4_layers(m_vec, centroid=w_eff)
            sweetspot = float(0.65 * m_vec[14] + 0.35 * m_vec[13])
            rc = RankedCandidate(
                track=track,
                score=total,
                exploit_score=exploit,
                explore_bonus=explore,
                mode=mode,
                hidden_level=_hidden_level(track.view_count, max_popularity_views),
                matched_tags=matched,
                theory_vector=t_vec.tolist(),
                theory_explanation=explanation,
                mir_vector=m_vec.tolist(),
                mir_layers=layers,
                measured_bpm=measured_bpms[idx],
                sweetspot_score=sweetspot,
            )
            scored.append((rc, float(mir_crossover[idx])))

        # Stage 3 Re-Ranking:
        # 1. Recent 5-track artist cooldown (avoid repeating any artist in recent_artists[:5] or current batch)
        recent_set = {normalize_artist(a) for a in (recent_artists or [])[:5] if a}
        recent_seed_set = set(recent_seed_counts.keys())

        exploit_pool = sorted(scored, key=lambda pair: pair[0].score, reverse=True)
        # Exploration pool: strongly prefers distinct / non-recent seeds, co-occurring & under-explored clusters
        explore_pool = sorted(
            scored,
            key=lambda pair: (
                normalize_artist(pair[0].track.seed_artist or "") not in recent_seed_set,
                pair[0].track.cooccurrence_count >= 2,
                pair[1],
                pair[0].explore_bonus,
                pair[0].score,
            ),
            reverse=True,
        )

        selected: list[RankedCandidate] = []
        used_track_ids: set[str] = set()
        used_artists: set[str] = set(recent_set)
        used_batch_seeds: set[str] = set()
        batch_seed_counts: dict[str, int] = {}
        last_seed: str = recent_seed_list[0] if recent_seed_list else ""

        is_ff_drive = self.station_id == "fast_furious_drive"
        is_mc_cross = self.station_id == "modern_country_crossover"
        style_balancing_active = is_ff_drive or is_mc_cross
        style_pair: tuple[str, str] = ("street", "latin") if is_ff_drive else ("edm", "trap")
        style_by_tid: dict[str, str] = {}
        has_both_styles = False
        batch_style_counts: dict[str, int] = {style_pair[0]: 0, style_pair[1]: 0}
        style_cap = (
            max(1, math.ceil(limit / 2.0))
            if is_ff_drive
            else max(1, math.ceil(limit * 0.6))
        )
        if is_ff_drive:
            for cand, _ in scored:
                style_by_tid[cand.track.track_id] = classify_fast_furious_style(
                    cand.track.artist,
                    cand.track.title,
                    cand.track.tags,
                    cand.track.seed_artist,
                )
            unique_styles = set(style_by_tid.values())
            has_both_styles = style_pair[0] in unique_styles and style_pair[1] in unique_styles
        elif is_mc_cross:
            for cand, _ in scored:
                eff_bpm = cand.measured_bpm if cand.measured_bpm is not None else cand.track.deezer_bpm
                style_by_tid[cand.track.track_id] = classify_modern_country_style(
                    cand.track.artist,
                    cand.track.title,
                    cand.track.tags,
                    cand.track.seed_artist,
                    bpm=eff_bpm,
                )
            unique_styles = set(style_by_tid.values())
            has_both_styles = style_pair[0] in unique_styles and style_pair[1] in unique_styles

        available_seeds = {
            normalize_artist(c.track.seed_artist or "")
            for c, _ in scored
            if normalize_artist(c.track.seed_artist or "")
        }
        max_per_seed_in_batch = (
            max(1, math.ceil(limit / float(len(available_seeds))))
            if len(available_seeds) >= 2
            else limit
        )

        def _pick_from(
            pool: list[tuple[RankedCandidate, float]],
            *,
            allow_recent_artist: bool,
            prefer_distinct_seed: bool = False,
            avoid_last_seed: bool = False,
            enforce_seed_cap: bool = False,
            preferred_style: str | None = None,
            enforce_style_cap: bool = False,
        ) -> RankedCandidate | None:
            best_cand: RankedCandidate | None = None
            best_seed_count: int | None = None
            for cand, _cross in pool:
                if cand.track.track_id in used_track_ids:
                    continue
                a_norm = normalize_artist(cand.track.artist)
                if not allow_recent_artist and a_norm in used_artists:
                    continue
                if style_balancing_active and (preferred_style is not None or enforce_style_cap):
                    c_style = style_by_tid.get(cand.track.track_id, style_pair[0])
                    if preferred_style is not None and c_style != preferred_style:
                        continue
                    if enforce_style_cap and batch_style_counts.get(c_style, 0) >= style_cap:
                        continue
                s_norm = normalize_artist(cand.track.seed_artist or "")
                if prefer_distinct_seed and s_norm and (s_norm in used_batch_seeds or s_norm in recent_seed_set):
                    continue
                if avoid_last_seed and s_norm and last_seed and s_norm == last_seed:
                    continue
                s_count = batch_seed_counts.get(s_norm, 0) if s_norm else 0
                if enforce_seed_cap and s_norm and s_count >= max_per_seed_in_batch:
                    continue
                if enforce_seed_cap and s_norm:
                    if best_seed_count is None or s_count < best_seed_count:
                        best_cand = cand
                        best_seed_count = s_count
                        if s_count == 0:
                            break
                    continue
                best_cand = cand
                break
            if best_cand is None:
                return None
            used_track_ids.add(best_cand.track.track_id)
            used_artists.add(normalize_artist(best_cand.track.artist))
            s_norm = normalize_artist(best_cand.track.seed_artist or "")
            if s_norm:
                used_batch_seeds.add(s_norm)
                batch_seed_counts[s_norm] = batch_seed_counts.get(s_norm, 0) + 1
            if style_balancing_active:
                c_style = style_by_tid.get(best_cand.track.track_id, style_pair[0])
                batch_style_counts[c_style] = batch_style_counts.get(c_style, 0) + 1
            return best_cand

        # Reserve 30-40% forced Explore slots per batch (e.g. 1/3=33%, 2/5=40%, 4/10=40%)
        explore_slots: set[int] = set()
        if limit >= 3:
            target_explore = max(1, round(limit * 0.35))
            # Distribute explore slots evenly toward the latter portion of each 3-track cycle
            step = limit / float(target_explore)
            for k in range(target_explore):
                slot_idx = min(limit - 1, max(0, math.floor((k + 1) * step) - 1))
                explore_slots.add(slot_idx)

        for slot in range(limit):
            is_explore_slot = slot in explore_slots
            primary_pool = explore_pool if is_explore_slot else exploit_pool
            secondary_pool = exploit_pool if is_explore_slot else explore_pool

            chosen: RankedCandidate | None = None
            if style_balancing_active and has_both_styles:
                target_style = (
                    style_pair[0]
                    if batch_style_counts[style_pair[0]] <= batch_style_counts[style_pair[1]]
                    else style_pair[1]
                )
                chosen = _pick_from(
                    primary_pool,
                    allow_recent_artist=False,
                    prefer_distinct_seed=True,
                    avoid_last_seed=True,
                    preferred_style=target_style,
                    enforce_style_cap=True,
                )
                if chosen is None:
                    chosen = _pick_from(
                        primary_pool,
                        allow_recent_artist=False,
                        avoid_last_seed=True,
                        preferred_style=target_style,
                        enforce_style_cap=True,
                    )
                if chosen is None:
                    chosen = _pick_from(
                        primary_pool,
                        allow_recent_artist=False,
                        preferred_style=target_style,
                        enforce_style_cap=True,
                    )
                if chosen is None:
                    chosen = _pick_from(
                        primary_pool,
                        allow_recent_artist=False,
                        enforce_style_cap=True,
                    )

            if chosen is None:
                chosen = _pick_from(
                    primary_pool,
                    allow_recent_artist=False,
                    prefer_distinct_seed=True,
                    avoid_last_seed=True,
                )
            if chosen is None:
                chosen = _pick_from(
                    primary_pool,
                    allow_recent_artist=False,
                    prefer_distinct_seed=False,
                    avoid_last_seed=True,
                    enforce_seed_cap=True,
                )
            if chosen is None:
                chosen = _pick_from(
                    primary_pool,
                    allow_recent_artist=False,
                    prefer_distinct_seed=False,
                    avoid_last_seed=True,
                )
            if chosen is None:
                chosen = _pick_from(
                    primary_pool,
                    allow_recent_artist=False,
                    prefer_distinct_seed=False,
                )
            if chosen is None:
                chosen = _pick_from(secondary_pool, allow_recent_artist=False, prefer_distinct_seed=False)
            if chosen is None:
                # Only relax artist cooldown when all remaining unique candidates belong to recent artists
                chosen = _pick_from(primary_pool, allow_recent_artist=True, prefer_distinct_seed=False)
            if chosen is None:
                break
            if is_explore_slot:
                chosen.mode = "探索"
            elif explore_slots and (has_theory_station or has_calibrated):
                chosen.mode = "活用"
            chosen_seed = normalize_artist(chosen.track.seed_artist or "")
            if chosen_seed:
                last_seed = chosen_seed
            selected.append(chosen)

        return selected[:limit]

    def _apply_exploration_rate_locked(self) -> None:
        """Apply current YAML exploration_rate (alpha) to both loaded MABWiser LinUCB internals."""
        for mab in (self._mab, self._theory_mab):
            mab._imp.alpha = self.exploration_rate
            for model in mab._imp.arm_to_model.values():
                if hasattr(model, "alpha"):
                    model.alpha = self.exploration_rate

    def _save_locked(self) -> None:
        """Atomically persist bandit & 3-layer MIR state via unique NamedTemporaryFile + os.replace."""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        state: dict[str, Any] = {
            "station_id": self.station_id,
            "tag_vocab": self.tag_vocab,
            "feature_dim": self.feature_dim,
            "theory_dim": THEORY_CONTEXT_DIM,
            "mir_dim": MIR_DIM,
            "alpha": self.exploration_rate,
            "exploration_rate": self.exploration_rate,
            "n_updates": self._n_updates,
            "theory_n_updates": self._theory_n_updates,
            "mab": self._mab,
            "theory_mab": self._theory_mab,
            "w_slow": self._w_slow.tolist(),
        }
        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.model_path.parent,
                prefix=f".{self.model_path.stem}_",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_name = fh.name
                pickle.dump(state, fh)
                fh.flush()
            os.replace(tmp_name, self.model_path)
            tmp_name = None
        finally:
            if tmp_name and os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def _load_if_exists(self) -> None:
        if not self.model_path.exists():
            # Auto-migrate legacy pickle filename (e.g. bandit_indie_groove_hooks.pkl -> bandit_indie_groove_cult.pkl)
            for old_id, new_id in LEGACY_STATION_ID_MAP.items():
                if new_id == self.station_id:
                    legacy_path = self.model_path.parent / f"bandit_{old_id}.pkl"
                    if legacy_path.exists():
                        try:
                            shutil.copy2(legacy_path, self.model_path)
                            logger.info("Migrated legacy bandit pickle %s -> %s", legacy_path, self.model_path)
                            break
                        except OSError as exc:
                            logger.warning("Failed to migrate legacy pickle %s: %s", legacy_path, exc)
            if not self.model_path.exists():
                return
        with self._lock:
            try:
                with self.model_path.open("rb") as fh:
                    state = pickle.load(fh)
                saved_mab = state.get("mab") if isinstance(state, dict) else None
                saved_dim = state.get("feature_dim") if isinstance(state, dict) else None
                if saved_dim is None:
                    saved_dim = getattr(getattr(saved_mab, "_imp", None), "num_features", None)
                dim_matches = saved_dim is not None and int(saved_dim) == self.feature_dim
                if (
                    isinstance(state, dict)
                    and state.get("tag_vocab") == self.tag_vocab
                    and dim_matches
                    and isinstance(saved_mab, MAB)
                ):
                    self._mab = saved_mab
                    self._n_updates = int(state.get("n_updates", 0))

                    saved_theory_mab = state.get("theory_mab")
                    saved_theory_dim = state.get("theory_dim")
                    if saved_theory_dim is None and saved_theory_mab is not None:
                        saved_theory_dim = getattr(getattr(saved_theory_mab, "_imp", None), "num_features", None)
                    if (
                        isinstance(saved_theory_mab, MAB)
                        and saved_theory_dim is not None
                        and int(saved_theory_dim) == THEORY_CONTEXT_DIM
                    ):
                        self._theory_mab = saved_theory_mab
                        self._theory_n_updates = int(state.get("theory_n_updates", 0))

                    saved_slow = state.get("w_slow")
                    if isinstance(saved_slow, list) and len(saved_slow) == MIR_DIM and not self._calibrated_from_db:
                        self._w_slow = np.asarray(saved_slow, dtype=np.float64)

                    self._apply_exploration_rate_locked()
                else:
                    backup_path = self.model_path.with_suffix(".pkl.bak")
                    shutil.copy2(self.model_path, backup_path)
                    logger.warning(
                        "Bandit tag_vocab/feature_dim changed for station %s; backed up old weights to %s and starting fresh",
                        self.station_id,
                        backup_path,
                    )
            except (OSError, pickle.UnpicklingError, ValueError, TypeError, AttributeError, EOFError) as exc:
                logger.warning("Failed to load bandit weights from %s (%s); starting fresh", self.model_path, exc)
