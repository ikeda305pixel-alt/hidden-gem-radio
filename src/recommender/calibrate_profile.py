"""Automated 3-source measured baseline calibration for each station (YouTube 45% + Spotify 35% + PES/Emily 20%).

Computes per-station:
  - centroid[station] (16-dim): weighted acoustic/MIR + scene mean across real songs
  - axis_weights[station] (16-dim): consistency weights (lower variance -> higher weight)
  - __cult_chic_anchor__ (12-dim A1..C4): measured centroid of PES 2011 + Emily in Paris anchors

CLI:
    python -m src.recommender.calibrate_profile
    python -m src.recommender.calibrate_profile --takeout data/watch-history.json --offline
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.adapters.deezer import DeezerClient
from src.db import RadioDatabase
from src.models import StationConfig, TrackEntity, load_stations_yaml
from src.recommender.audio_mir import (
    DEFAULT_CULT_CHIC_A1_C4,
    MIR_DIM,
    AudioMIRExtractor,
)
from src.recommender.theory_features import DEFAULT_THEORY_PROFILE_PATH

logger = logging.getLogger(__name__)

# Source blend ratios required by specification
WEIGHT_YOUTUBE = 0.45
WEIGHT_SPOTIFY = 0.35
WEIGHT_CULT_ANCHORS = 0.20

# Deterministic acoustic anchor offsets for offline fallback calibration when Deezer/ffmpeg are unavailable
_STATION_OFFLINE_PRIORS: dict[str, list[float]] = {
    "pes_passion_groove": [
        0.52, 0.72, 0.64, 0.48, 0.60, 0.68, 0.60, 0.68, 0.48, 0.24, 0.68, 0.64, 0.70, 0.82, 0.88, 0.88,
    ],
    "parisian_chic_disco": [
        0.48, 0.70, 0.62, 0.46, 0.62, 0.70, 0.56, 0.72, 0.44, 0.20, 0.62, 0.62, 0.70, 0.82, 0.86, 0.90,
    ],
    "us_hiphop_bouncy": [
        0.52, 0.78, 0.76, 0.78, 0.44, 0.48, 0.46, 0.46, 0.44, 0.28, 0.78, 0.62, 0.65, 0.80, 0.90, 0.55,
    ],
    "japan_hiphop_street": [
        0.48, 0.72, 0.66, 0.72, 0.38, 0.54, 0.50, 0.52, 0.40, 0.26, 0.74, 0.66, 0.65, 0.76, 0.88, 0.60,
    ],
    "edm_dance_party": [
        0.56, 0.88, 0.72, 0.74, 0.58, 0.56, 0.54, 0.54, 0.58, 0.36, 0.86, 0.58, 0.68, 0.84, 0.92, 0.64,
    ],
    "ukg_bass_bounce": [
        0.60, 0.92, 0.88, 0.82, 0.52, 0.54, 0.50, 0.52, 0.54, 0.32, 0.82, 0.62, 0.70, 0.82, 0.90, 0.66,
    ],
    "melodic_rap_alt": [
        0.64, 0.66, 0.54, 0.56, 0.54, 0.58, 0.58, 0.64, 0.48, 0.24, 0.72, 0.70, 0.65, 0.80, 0.90, 0.62,
    ],
    "jpop_citypop_groove": [
        0.48, 0.68, 0.60, 0.46, 0.62, 0.68, 0.60, 0.70, 0.44, 0.20, 0.64, 0.68, 0.68, 0.80, 0.86, 0.74,
    ],
    "old_school_hiphop": [
        0.42, 0.74, 0.84, 0.76, 0.56, 0.62, 0.58, 0.58, 0.50, 0.24, 0.72, 0.68, 0.68, 0.82, 0.90, 0.62,
    ],
    "lofi_jazz_sampling": [
        0.34, 0.58, 0.74, 0.60, 0.76, 0.84, 0.78, 0.82, 0.36, 0.18, 0.54, 0.78, 0.70, 0.78, 0.88, 0.74,
    ],
    "fast_furious_drive": [
        0.33, 0.88, 0.93, 0.87, 0.48, 0.50, 0.52, 0.46, 0.54, 0.28, 0.88, 0.68, 0.70, 0.84, 0.90, 0.66,
    ],
    "modern_country_crossover": [
        0.56, 0.90, 0.84, 0.82, 0.62, 0.50, 0.64, 0.54, 0.58, 0.26, 0.88, 0.76, 0.68, 0.82, 0.90, 0.64,
    ],
}

_STATION_OFFLINE_AXIS_WEIGHTS: dict[str, list[float]] = {
    "pes_passion_groove": [
        1.18, 1.24, 1.26, 1.18, 1.04, 1.06, 1.08, 1.02, 1.14, 1.02, 1.12, 1.12, 1.24, 1.22, 1.26, 1.48,
    ],
    "parisian_chic_disco": [
        1.12, 1.14, 1.18, 1.12, 1.18, 1.28, 1.22, 1.28, 0.98, 0.92, 0.96, 0.98, 1.24, 1.24, 1.26, 1.54,
    ],
    "us_hiphop_bouncy": [
        1.26, 1.36, 1.40, 1.42, 0.80, 0.82, 0.84, 0.82, 1.10, 1.12, 1.30, 1.28, 0.90, 0.88, 0.90, 0.84,
    ],
    "japan_hiphop_street": [
        1.14, 1.24, 1.22, 1.28, 1.16, 1.06, 1.04, 1.06, 1.16, 1.12, 1.36, 1.48, 0.92, 0.88, 0.90, 0.82,
    ],
    "edm_dance_party": [
        1.26, 1.44, 1.12, 1.32, 1.00, 0.94, 0.94, 0.96, 1.32, 1.24, 1.46, 1.26, 0.90, 0.88, 0.88, 0.78,
    ],
    "ukg_bass_bounce": [
        1.36, 1.44, 1.56, 1.50, 0.88, 0.88, 0.86, 0.90, 1.16, 1.14, 1.24, 1.18, 0.96, 0.94, 0.94, 0.92,
    ],
    "melodic_rap_alt": [
        1.04, 1.06, 0.96, 1.02, 1.32, 1.16, 1.18, 1.22, 1.22, 1.10, 1.38, 1.50, 0.90, 0.88, 0.90, 0.84,
    ],
    "jpop_citypop_groove": [
        1.12, 1.16, 1.20, 1.16, 1.30, 1.36, 1.36, 1.34, 1.06, 0.98, 1.10, 1.26, 1.04, 1.02, 1.04, 1.06,
    ],
    "old_school_hiphop": [
        1.34, 1.36, 1.48, 1.34, 1.08, 1.16, 1.12, 1.12, 1.10, 1.04, 1.18, 1.24, 0.92, 0.88, 0.88, 0.84,
    ],
    "lofi_jazz_sampling": [
        1.08, 0.98, 1.14, 0.96, 1.36, 1.48, 1.40, 1.44, 0.90, 0.86, 0.88, 1.04, 1.10, 1.08, 1.08, 1.14,
    ],
    "fast_furious_drive": [
        1.30, 1.42, 1.48, 1.40, 0.98, 0.90, 0.94, 0.98, 1.22, 1.20, 1.32, 1.26, 0.92, 0.90, 0.90, 0.88,
    ],
    "modern_country_crossover": [
        1.26, 1.44, 1.38, 1.32, 1.14, 0.96, 1.16, 1.14, 1.30, 1.20, 1.38, 1.32, 0.92, 0.90, 0.90, 0.88,
    ],
}


def default_station_profile_vectors(station_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Return sensible 16-dim default (centroid, axis_weights) before first calibration."""
    prior = _STATION_OFFLINE_PRIORS.get(station_id)
    if prior is None:
        centroid = np.full(MIR_DIM, 0.55, dtype=np.float64)
    else:
        centroid = np.array(prior, dtype=np.float64)
    raw_axis_w = _STATION_OFFLINE_AXIS_WEIGHTS.get(station_id)
    if raw_axis_w is None:
        axis_weights = np.ones(MIR_DIM, dtype=np.float64)
    else:
        arr = np.array(raw_axis_w, dtype=np.float64)
        axis_weights = arr / max(1e-9, float(np.mean(arr)))
    return centroid, axis_weights


def _parse_seed_pair(seed_str: str) -> tuple[str, str]:
    text = str(seed_str or "").strip()
    if " - " in text:
        left, right = text.split(" - ", 1)
        return left.strip(), right.strip()
    return text, ""


def _compute_weighted_mean_and_consistency(
    vectors: list[np.ndarray],
    weights: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted mean centroid and inverse-variance consistency axis_weights (mean ~ 1.0)."""
    mat = np.vstack(vectors).astype(np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        w = np.ones(len(vectors), dtype=np.float64) / max(1, len(vectors))
    else:
        w = w / w_sum

    centroid = np.sum(mat * w[:, None], axis=0)
    var = np.sum(((mat - centroid[None, :]) ** 2) * w[:, None], axis=0)
    std = np.sqrt(np.maximum(0.0, var))

    # Tighter variance -> stronger consistency weight; normalize mean to 1.0 and clip to [0.45, 2.0]
    raw_axis_w = 1.0 / (std + 0.15)
    norm_axis_w = raw_axis_w / max(1e-9, float(np.mean(raw_axis_w)))
    axis_weights = np.clip(norm_axis_w, 0.45, 2.0)
    return centroid, axis_weights


def _collect_youtube_station_top_tracks(
    takeout_records: list[dict[str, Any]],
    *,
    reference_time: datetime | None = None,
    max_per_station: int = 30,
    max_tracks_per_artist: int = 2,
) -> dict[str, list[tuple[str, str, float]]]:
    """Group watch history records by station and return top (artist, title, weight) capped at 2 tracks/artist."""
    from src.digger.history_importer import (
        classify_entry_to_station,
        compute_recency_frequency_weight,
        fast_furious_priority_multiplier,
        modern_country_priority_multiplier,
    )
    from src.models import normalize_artist

    now = reference_time or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    per_station: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for rec in takeout_records:
        artist = str(rec.get("artist") or "").strip()
        title = str(rec.get("title") or "").strip()
        if not artist or not title:
            continue
        st_id = classify_entry_to_station(artist, title)
        key = (normalize_artist(artist) or artist.lower(), title.lower())
        bucket = per_station.setdefault(st_id, {})

        played_raw = str(rec.get("played_at") or rec.get("time") or "").strip()
        days_ago = 30.0
        if played_raw:
            try:
                ts = played_raw[:-1] + "+00:00" if played_raw.endswith("Z") else played_raw
                dt = datetime.fromisoformat(ts)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                days_ago = max(0.0, (now - dt).total_seconds() / 86400.0)
            except ValueError:
                days_ago = 30.0

        inc = 3 if rec.get("source") == "ytmusic_liked" else 1
        if key not in bucket:
            bucket[key] = {"artist": artist, "title": title, "count": inc, "min_days": days_ago}
        else:
            bucket[key]["count"] += inc
            bucket[key]["min_days"] = min(bucket[key]["min_days"], days_ago)

    cap = max(1, int(max_tracks_per_artist))
    result: dict[str, list[tuple[str, str, float]]] = {}
    for st_id, entries in per_station.items():
        scored = [
            (
                str(item["artist"]),
                str(item["title"]),
                compute_recency_frequency_weight(int(item["count"]), float(item["min_days"]))
                * (
                    fast_furious_priority_multiplier(str(item["artist"]), str(item["title"]))
                    if st_id == "fast_furious_drive"
                    else (
                        modern_country_priority_multiplier(str(item["artist"]), str(item["title"]))
                        if st_id == "modern_country_crossover"
                        else 1.0
                    )
                ),
            )
            for item in entries.values()
        ]
        scored.sort(key=lambda x: x[2], reverse=True)
        capped: list[tuple[str, str, float]] = []
        artist_seen: dict[str, int] = {}
        for art, ttl, w in scored:
            a_norm = normalize_artist(art) or art.lower()
            if artist_seen.get(a_norm, 0) >= cap:
                continue
            artist_seen[a_norm] = artist_seen.get(a_norm, 0) + 1
            capped.append((art, ttl, w))
            if len(capped) >= max_per_station:
                break
        result[st_id] = capped
    return result


def calibrate_all_stations(
    db: RadioDatabase,
    *,
    stations: list[StationConfig] | None = None,
    stations_path: Path | str | None = None,
    profile_path: Path | str = DEFAULT_THEORY_PROFILE_PATH,
    takeout_path: Path | str | None = Path("data/watch-history.json"),
    takeout_records: list[dict[str, Any]] | None = None,
    mir_extractor: AudioMIRExtractor | None = None,
    allow_network: bool = True,
    max_youtube_per_station: int = 15,
    max_spotify_per_station: int = 20,
    reference_time: datetime | None = None,
) -> dict[str, Any]:
    """Calibrate 16-dim centroids & axis_weights from YouTube (45%) + Spotify (35%) + PES/Emily (20%)."""
    from src.digger.history_importer import (
        default_theory_stations,
        parse_takeout_watch_history,
    )
    if stations is None:
        profile_stations = default_theory_stations(profile_path=profile_path)
        profile_by_id = {s.station_id: s for s in profile_stations}
        if stations_path and Path(stations_path).exists():
            loaded = load_stations_yaml(Path(stations_path))
            # Enrich legacy stations.yaml entries with full Spotify/PES/Emily anchors from music_theory_profile.yaml
            for st in loaded:
                ref_st = profile_by_id.get(st.station_id)
                if ref_st is not None:
                    if not st.pes_anchors and ref_st.pes_anchors:
                        st.pes_anchors = list(ref_st.pes_anchors)
                    if not st.emily_anchors and ref_st.emily_anchors:
                        st.emily_anchors = list(ref_st.emily_anchors)
                    if not st.negative_style_keywords and ref_st.negative_style_keywords:
                        st.negative_style_keywords = list(ref_st.negative_style_keywords)
                    if len(st.spotify_anchor_seeds) < len(ref_st.spotify_anchor_seeds):
                        st.spotify_anchor_seeds = list(
                            dict.fromkeys([*st.spotify_anchor_seeds, *ref_st.spotify_anchor_seeds])
                        )
            stations = loaded
        else:
            stations = profile_stations
    if not stations:
        stations = default_theory_stations(profile_path=profile_path)

    deezer_client: DeezerClient | None = None
    owns_deezer = False
    if mir_extractor is None:
        deezer_client = DeezerClient(db=db) if allow_network else None
        owns_deezer = deezer_client is not None
        extractor = AudioMIRExtractor(db=db, deezer_client=deezer_client)
    else:
        extractor = mir_extractor

    effective_allow_network = bool(allow_network)

    def _check_network_circuit() -> bool:
        nonlocal effective_allow_network
        if effective_allow_network and extractor.deezer is not None and extractor.deezer.is_circuit_open:
            logger.warning(
                "Deezer consecutive network failures reached threshold; switching calibration to offline fallback."
            )
            effective_allow_network = False
        return effective_allow_network

    try:
        # 1. Calibrate shared PES 2011 / Emily in Paris 12-dim acoustic centroid (__cult_chic_anchor__)
        all_cult_seeds: list[str] = []
        for st in stations:
            all_cult_seeds.extend(st.pes_anchors)
            all_cult_seeds.extend(st.emily_anchors)
        all_cult_seeds = list(dict.fromkeys(all_cult_seeds))

        logger.info("Calibrating PES/Emily cult-chic anchor (%d seeds, online=%s)", len(all_cult_seeds), effective_allow_network)
        cult_a1_c4_vecs: list[np.ndarray] = []
        for seed in all_cult_seeds:
            artist, title = _parse_seed_pair(seed)
            if not artist:
                continue
            vec12, _bpm, _meta, src = extractor.extract_a1_c4_for_track(
                artist,
                title,
                allow_network=_check_network_circuit(),
            )
            if src in {"mir_pcm", "deezer_metadata", "cache"} or not effective_allow_network:
                cult_a1_c4_vecs.append(vec12)

        if cult_a1_c4_vecs:
            cult_anchor_12 = np.mean(np.vstack(cult_a1_c4_vecs), axis=0)
        else:
            cult_anchor_12 = DEFAULT_CULT_CHIC_A1_C4.copy()

        extractor.set_cult_chic_anchor(cult_anchor_12)
        db.upsert_station_profile(
            station_id="__cult_chic_anchor__",
            centroid=[round(float(x), 5) for x in np.pad(cult_anchor_12, (0, 4), constant_values=0.8)],
            axis_weights=[1.0] * MIR_DIM,
            slow_weights=[round(float(x), 5) for x in np.pad(cult_anchor_12, (0, 4), constant_values=0.8)],
            sample_counts={"cult_chic_tracks": len(cult_a1_c4_vecs)},
        )

        # 2. Load YouTube watch history records (up to max_youtube_per_station top-weighted tracks per station)
        records = list(takeout_records) if takeout_records is not None else []
        if not records and takeout_path and Path(takeout_path).exists():
            records = parse_takeout_watch_history(takeout_path)
        yt_by_station = _collect_youtube_station_top_tracks(
            records,
            reference_time=reference_time,
            max_per_station=max_youtube_per_station,
        )

        def _extract_group(
            items: list[tuple[str, str, float]],
            source_blend: float,
            bucket_key: str,
            counts: dict[str, int],
            source_vecs: list[np.ndarray],
            source_weights: list[float],
            artist_cap_tracker: dict[str, int],
            max_per_artist: int = 2,
        ) -> None:
            from src.models import normalize_artist

            group_vecs: list[np.ndarray] = []
            group_raw_w: list[float] = []
            for artist, title, item_w in items:
                if not artist:
                    continue
                a_norm = normalize_artist(artist) or artist.lower()
                if artist_cap_tracker.get(a_norm, 0) >= max_per_artist:
                    continue
                artist_cap_tracker[a_norm] = artist_cap_tracker.get(a_norm, 0) + 1
                dummy = TrackEntity.build(
                    artist=artist,
                    title=title or artist,
                    cooccurrence_count=2,
                    view_count=5_000_000,
                )
                vec16, _bpm, _src = extractor.extract_16d_vector(
                    dummy,
                    allow_network=_check_network_circuit(),
                )
                group_vecs.append(vec16)
                group_raw_w.append(max(1e-4, float(item_w)))

            if not group_vecs:
                return
            counts[bucket_key] = len(group_vecs)
            w_total = sum(group_raw_w)
            for v, rw in zip(group_vecs, group_raw_w, strict=True):
                source_vecs.append(v)
                source_weights.append(source_blend * (rw / w_total))

        # 3. Calibrate each station independently
        summary_stations: dict[str, Any] = {}
        for st_idx, st in enumerate(stations, start=1):
            logger.info("[%d/%d] Calibrating station: %s", st_idx, len(stations), st.station_id)
            source_vecs: list[np.ndarray] = []
            source_weights: list[float] = []
            counts = {"youtube": 0, "spotify": 0, "cult_anchors": 0}
            station_artist_cap: dict[str, int] = {}

            # Source 1: YouTube history top tracks (45%)
            yt_items = yt_by_station.get(st.station_id, [])
            if yt_items:
                _extract_group(
                    yt_items, WEIGHT_YOUTUBE, "youtube", counts, source_vecs, source_weights, station_artist_cap
                )

            # Source 2: Spotify curated favorites (35%)
            from src.digger.history_importer import (
                fast_furious_priority_multiplier,
                modern_country_priority_multiplier,
            )

            sp_items = []
            for seed in st.spotify_anchor_seeds[:max_spotify_per_station]:
                sp_art, sp_title = _parse_seed_pair(seed)
                sp_w = (
                    fast_furious_priority_multiplier(sp_art, sp_title)
                    if st.station_id == "fast_furious_drive"
                    else (
                        modern_country_priority_multiplier(sp_art, sp_title)
                        if st.station_id == "modern_country_crossover"
                        else 1.0
                    )
                )
                sp_items.append((sp_art, sp_title, sp_w))
            if sp_items:
                _extract_group(
                    sp_items, WEIGHT_SPOTIFY, "spotify", counts, source_vecs, source_weights, station_artist_cap
                )

            # Source 3: PES 2011 / Emily in Paris anchors (20%)
            cult_list = [*st.pes_anchors, *st.emily_anchors]
            cult_items = [(*_parse_seed_pair(seed), 1.0) for seed in cult_list]
            if cult_items:
                _extract_group(
                    cult_items, WEIGHT_CULT_ANCHORS, "cult_anchors", counts, source_vecs, source_weights, station_artist_cap
                )

            if source_vecs:
                centroid, axis_weights = _compute_weighted_mean_and_consistency(source_vecs, source_weights)
            else:
                centroid, axis_weights = default_station_profile_vectors(st.station_id)

            # Preserve existing slow_weights if already learned, otherwise initialize to calibrated anchor
            existing = db.get_station_profile(st.station_id)
            slow_weights = (
                existing["slow_weights"]
                if existing and len(existing.get("slow_weights", [])) == MIR_DIM
                else [round(float(x), 5) for x in centroid]
            )

            db.upsert_station_profile(
                station_id=st.station_id,
                centroid=[round(float(x), 5) for x in centroid],
                axis_weights=[round(float(x), 5) for x in axis_weights],
                slow_weights=slow_weights,
                sample_counts=counts,
            )
            summary_stations[st.station_id] = {
                "sample_counts": counts,
                "centroid": [round(float(x), 4) for x in centroid],
                "axis_weights": [round(float(x), 4) for x in axis_weights],
            }

        return {
            "status": "ok",
            "cult_chic_tracks": len(cult_a1_c4_vecs),
            "stations": summary_stations,
        }
    finally:
        if owns_deezer and deezer_client is not None:
            deezer_client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate 16-dim MIR station centroids & consistency weights from YouTube + Spotify + PES/Emily."
    )
    parser.add_argument("--db", default="data/radio.db", help="SQLite DB path")
    parser.add_argument("--stations", default="config/stations.yaml", help="stations.yaml path (optional)")
    parser.add_argument("--takeout", default="data/watch-history.json", help="Google Takeout watch-history.json path")
    parser.add_argument("--offline", action="store_true", help="Skip live Deezer/preview network calls")
    args = parser.parse_args(argv)

    db = RadioDatabase(args.db)
    result = calibrate_all_stations(
        db,
        stations_path=args.stations,
        takeout_path=args.takeout,
        allow_network=not args.offline,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
