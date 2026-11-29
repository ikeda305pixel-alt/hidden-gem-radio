#!/usr/bin/env python3
"""Deterministic, offline (<5s) selection quality evaluator for Hidden Gem Radio.

Measures 5 sub-metrics across both `tune` and `holdout` slices using real production code:
  1. noise_f1   (0.25): Rejects JP English-named idols, amateur covers, utattemita, low-view UGC
                        while keeping official ATV tracks (Live Forever, Piano Man, official remixes).
  2. ndcg5      (0.25): Ranks real-MIR + co-occurring gems above unverified-MIR / low-view single-seed tracks.
  3. routing_f1 (0.20): 8-station macro-F1 (especially EDM vs UKG and Western vs Japanese).
  4. diversity  (0.20): 10-track batch unique-seed ratio, zero consecutive same-seed, and 30-40% explore ratio.
  5. credit_f1  (0.10): Combined-credit exclusion recall vs indivisible band / innocent artist preservation.

Outputs a single-line JSON object to stdout. Zero network I/O.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.youtube import YouTubeMusicAdapter, is_slop_or_unofficial
from src.db import RadioDatabase
from src.digger.history_importer import classify_entry_to_station
from src.digger.pool import CandidatePoolDigger
from src.models import StationConfig, TrackEntity, split_artist_credits
from src.recommender.bandit import ContextualBanditRecommender

WEIGHTS = {
    "noise_f1": 0.25,
    "ndcg5": 0.25,
    "routing_f1": 0.20,
    "diversity": 0.20,
    "credit_f1": 0.10,
}

ALL_8_STATIONS = (
    "pes_passion_groove",
    "parisian_chic_disco",
    "us_hiphop_bouncy",
    "japan_hiphop_street",
    "edm_dance_party",
    "ukg_bass_bounce",
    "melodic_rap_alt",
    "jpop_citypop_groove",
)


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 1.0


def _dcg(rels: list[int]) -> float:
    return sum(((2**rel) - 1) / math.log2(idx + 2) for idx, rel in enumerate(rels))


def _ndcg_at_k(ranked_rels: list[int], ideal_rels: list[int], k: int = 5) -> float:
    idcg = _dcg(sorted(ideal_rels, reverse=True)[:k])
    if idcg <= 0.0:
        return 1.0
    return _dcg(ranked_rels[:k]) / idcg


class _OfflineYTClient:
    """Zero-network ytmusicapi stub for deterministic offline evaluation."""

    def __init__(
        self,
        seed_resolutions: dict[str, dict[str, Any]],
        watch_tracks_by_vid: dict[str, list[dict[str, Any]]],
    ) -> None:
        self._seed_resolutions = seed_resolutions
        self._watch_tracks = watch_tracks_by_vid

    def search(self, query: str, filter: str = "songs", limit: int = 5) -> list[dict[str, Any]]:
        _ = (filter, limit)
        q_low = query.lower()
        for key, item in self._seed_resolutions.items():
            if key.lower() in q_low:
                return [item]
        return []

    def get_watch_playlist(self, videoId: str, radio: bool = True, limit: int = 25) -> dict[str, Any]:
        _ = (radio, limit)
        return {"tracks": list(self._watch_tracks.get(videoId, []))}

    def get_artist(self, browseId: str) -> dict[str, Any]:
        _ = browseId
        return {}


# ---------------------------------------------------------------------------
# 1. NOISE F1 (Tune & Holdout)
# ---------------------------------------------------------------------------
def _eval_noise_slice(slice_name: str) -> float:
    """Evaluate noise rejection (positive=reject, negative=keep) across YT filter + western_only pool."""
    if slice_name == "tune":
        # (item_dict, should_reject)
        items: list[tuple[dict[str, Any], bool]] = [
            # Official ATV / valid tracks that MUST be kept (should_reject=False)
            (
                {
                    "videoId": "t_keep_1",
                    "title": "Live Forever",
                    "artists": [{"name": "Oasis", "id": "UC_oasis"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "4:36",
                    "views": "85M",
                },
                False,
            ),
            (
                {
                    "videoId": "t_keep_2",
                    "title": "Piano Man",
                    "artists": [{"name": "Billy Joel", "id": "UC_bjoel"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "5:39",
                    "views": "120M",
                },
                False,
            ),
            (
                {
                    "videoId": "t_keep_3",
                    "title": "The Days (NOTION Remix)",
                    "artists": [{"name": "Chrystal", "id": "UC_chry"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:53",
                    "views": "18M",
                },
                False,
            ),
            (
                {
                    "videoId": "t_keep_4",
                    "title": "Lisztomania",
                    "artists": [{"name": "Phoenix", "id": "UC_phx"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "4:02",
                    "views": "42M",
                },
                False,
            ),
            (
                {
                    "videoId": "t_keep_5",
                    "title": "Live Your Life",
                    "artists": [{"name": "T.I.", "id": "UC_ti"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "5:39",
                    "views": "90M",
                },
                False,
            ),
            (
                {
                    "videoId": "t_keep_6",
                    "title": "Daga Da",
                    "artists": [{"name": "Sammy Virji", "id": "UC_sv"}],
                    "videoType": "MUSIC_VIDEO_TYPE_OMV",
                    "length": "3:15",
                    "views": "4.2M",
                },
                False,
            ),
            (
                {
                    "videoId": "t_keep_7",
                    "title": "Vanille Fraise",
                    "artists": [{"name": "L'Imperatrice", "id": "UC_limp"}],
                    "videoType": "MUSIC_VIDEO_TYPE_UGC",
                    "length": "3:44",
                    "views": "6.5M",
                },
                False,
            ),
            # Noise / slop / amateur / JP idol on western_only that MUST be rejected (should_reject=True)
            (
                {
                    "videoId": "t_rej_1",
                    "title": "D.D.",
                    "artists": [{"name": "Snow Man", "id": "UC_snowman"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:52",
                    "views": "12M",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_2",
                    "title": "Boom Pow Love",
                    "artists": [{"name": "SixTONES", "id": "UC_sixtones"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:28",
                    "views": "5.4M",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_3",
                    "title": "Make You Happy",
                    "artists": [{"name": "NiziU", "id": "UC_niziu"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:06",
                    "views": "45M",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_4",
                    "title": "Mainstream",
                    "artists": [{"name": "BE:FIRST", "id": "UC_befirst"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:40",
                    "views": "15M",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_5",
                    "title": "Midnight City (Fingerstyle Guitar Tribute)",
                    "artists": [{"name": "Bedroom Guitarist", "id": "UC_bg"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:45",
                    "views": "850K",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_6",
                    "title": "Blinding Lights (Speed Up Version)",
                    "artists": [{"name": "Fast Tunes", "id": "UC_ft"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "2:45",
                    "views": "1.2M",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_7",
                    "title": "Stay With Me 弾き語り",
                    "artists": [{"name": "Acoustic Guy", "id": "UC_ag"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:30",
                    "views": "320K",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_8",
                    "title": "Summer Vibes (Music Box Lullaby)",
                    "artists": [{"name": "Lullaby Studio", "id": "UC_ls"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:12",
                    "views": "400K",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_9",
                    "title": "Deep Groove Session",
                    "artists": [{"name": "Unknown Uploader", "id": "UC_uu"}],
                    "videoType": "MUSIC_VIDEO_TYPE_UGC",
                    "length": "3:20",
                    "views": "18K",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_10",
                    "title": "Random Bedroom Track",
                    "artists": [{"name": "Bedroom Producer", "id": "UC_bp"}],
                    "videoType": "MUSIC_VIDEO_TYPE_UGC",
                    "length": "3:10",
                    "views": None,
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_11",
                    "title": "Sweet Disposition (Vocal Cover)",
                    "artists": [{"name": "Indie Singer", "id": "UC_is"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:50",
                    "views": "250K",
                },
                True,
            ),
            (
                {
                    "videoId": "t_rej_12",
                    "title": "歌ってみた Electric Love",
                    "artists": [{"name": "Utaite Chan", "id": "UC_uc"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:40",
                    "views": "900K",
                },
                True,
            ),
        ]
    else:
        # Holdout slice: unseen artists, unseen titles, unseen slop phrasings
        items = [
            (
                {
                    "videoId": "h_keep_1",
                    "title": "Live to Tell",
                    "artists": [{"name": "Madonna", "id": "UC_mad"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "5:51",
                    "views": "32M",
                },
                False,
            ),
            (
                {
                    "videoId": "h_keep_2",
                    "title": "Piano in the Dark",
                    "artists": [{"name": "Brenda Russell", "id": "UC_br"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "5:19",
                    "views": "14M",
                },
                False,
            ),
            (
                {
                    "videoId": "h_keep_3",
                    "title": "Latch (Club Remix)",
                    "artists": [{"name": "Disclosure", "id": "UC_disc"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "4:16",
                    "views": "28M",
                },
                False,
            ),
            (
                {
                    "videoId": "h_keep_4",
                    "title": "Tieduprightnow",
                    "artists": [{"name": "Parcels", "id": "UC_prc"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "4:10",
                    "views": "25M",
                },
                False,
            ),
            (
                {
                    "videoId": "h_keep_5",
                    "title": "Glue",
                    "artists": [{"name": "Bicep", "id": "UC_bcp"}],
                    "videoType": "MUSIC_VIDEO_TYPE_OMV",
                    "length": "4:29",
                    "views": "35M",
                },
                False,
            ),
            (
                {
                    "videoId": "h_keep_6",
                    "title": "Digital Love",
                    "artists": [{"name": "Daft Punk", "id": "UC_dp"}],
                    "videoType": "MUSIC_VIDEO_TYPE_UGC",
                    "length": "4:58",
                    "views": "22M",
                },
                False,
            ),
            # Reject cases
            (
                {
                    "videoId": "h_rej_1",
                    "title": "SuperCali",
                    "artists": [{"name": "JO1", "id": "UC_jo1"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:02",
                    "views": "9.1M",
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_2",
                    "title": "FANFARE",
                    "artists": [{"name": "INI", "id": "UC_ini"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:14",
                    "views": "8.2M",
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_3",
                    "title": "Watashi no Ichiban Kawaii Tokoro",
                    "artists": [{"name": "FRUITS ZIPPER", "id": "UC_fz"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "4:01",
                    "views": "21M",
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_4",
                    "title": "GOAT",
                    "artists": [{"name": "Number_i", "id": "UC_numi"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "2:55",
                    "views": "30M",
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_5",
                    "title": "Get Lucky (Unplugged Session)",
                    "artists": [{"name": "Cafe Covers", "id": "UC_cc"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:33",
                    "views": "640K",
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_6",
                    "title": "Levels (Sped-Up Edit)",
                    "artists": [{"name": "Hyper Night", "id": "UC_hn"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "2:30",
                    "views": "910K",
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_7",
                    "title": "Midnight Pretenders (Orgel / Music Box)",
                    "artists": [{"name": "Orgel Collection", "id": "UC_oc"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:40",
                    "views": "520K",
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_8",
                    "title": "One More Time (Mashup Remix)",
                    "artists": [{"name": "DJ Bootleg", "id": "UC_db"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:55",
                    "views": "700K",
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_9",
                    "title": "Unknown Club Cut",
                    "artists": [{"name": "Small Channel", "id": "UC_sc"}],
                    "videoType": "MUSIC_VIDEO_TYPE_UGC",
                    "length": "3:25",
                    "views": "25K",
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_10",
                    "title": "No Views UGC Track",
                    "artists": [{"name": "Mystery Uploader", "id": "UC_mu"}],
                    "videoType": "MUSIC_VIDEO_TYPE_UGC",
                    "length": "3:18",
                    "views": None,
                },
                True,
            ),
            (
                {
                    "videoId": "h_rej_11",
                    "title": "Electric Feel (Tribute Band Version)",
                    "artists": [{"name": "Retro Tribute", "id": "UC_rt"}],
                    "videoType": "MUSIC_VIDEO_TYPE_ATV",
                    "length": "3:49",
                    "views": "410K",
                },
                True,
            ),
        ]

    seed_item = {
        "videoId": "seed_western_001",
        "title": "Girlfriend",
        "artists": [{"name": "Phoenix", "id": "UC_seed_phx"}],
        "videoType": "MUSIC_VIDEO_TYPE_ATV",
        "duration_seconds": 204,
        "views": "15M",
    }
    raw_items = [pair[0] for pair in items]
    stub_yt = _OfflineYTClient(
        seed_resolutions={"phoenix": seed_item},
        watch_tracks_by_vid={"seed_western_001": raw_items},
    )
    adapter = YouTubeMusicAdapter(client=stub_yt, check_embeddable=False)

    station = StationConfig(
        station_id="pes_passion_groove",
        name="PES",
        seed_tags=["indie pop"],
        seed_artists=["Phoenix"],
        max_popularity_views=500_000_000,
        exploration_rate=1.0,
        region_policy="western_only",
        spotify_anchor_seeds=["Phoenix - Girlfriend"],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        db = RadioDatabase(Path(tmpdir) / "eval_noise.db")
        digger = CandidatePoolDigger(db=db, yt_adapter=adapter)
        digger.dig_station(
            station,
            target_pool_size=50,
            max_seeds=2,
            max_tracks_per_seed=50,
            max_tracks_per_artist_in_pool=5,
            known_familiar_artists=set(),
        )
        kept_rows = db.get_eligible_candidates(station.station_id, station.max_popularity_views)
        kept_vids = {tr.video_id for tr in kept_rows}

    # Also sanity-check direct is_slop_or_unofficial for non-JP ATV keep items
    tp = fp = fn = 0
    for item, should_reject in items:
        vid = item["videoId"]
        rejected = (vid not in kept_vids) or is_slop_or_unofficial(item, allow_verified_watch_ugc=True)
        if should_reject and rejected:
            tp += 1
        elif (not should_reject) and rejected:
            fp += 1
        elif should_reject and (not rejected):
            fn += 1
    return _f1(tp, fp, fn)


# ---------------------------------------------------------------------------
# 2. NDCG@5 (Tune & Holdout)
# ---------------------------------------------------------------------------
def _make_mir_vec(base: list[float], d1: float, d2: float, d3: float, d4: float) -> list[float]:
    return [*base[:12], d1, d2, d3, d4]


def _eval_ndcg5_slice(slice_name: str) -> float:
    """Evaluate NDCG@5 of ContextualBanditRecommender.rank_candidates."""
    if slice_name == "tune":
        stations = [
            StationConfig(
                station_id="pes_passion_groove",
                name="PES",
                seed_tags=["indie pop", "indietronica", "funk pop"],
                seed_artists=["Phoenix", "Royel Otis", "Oberhofer"],
                max_popularity_views=500_000_000,
                exploration_rate=1.0,
                region_policy="western_only",
                target_theory_vector={"T1": 0.88, "T2": 0.86, "T3": 0.85, "T4": 0.82, "T5": 0.88},
                bpm_zones=["108-130"],
            ),
            StationConfig(
                station_id="ukg_bass_bounce",
                name="UKG",
                seed_tags=["uk garage", "2-step", "speed garage"],
                seed_artists=["Sammy Virji", "Interplanetary Criminal", "Conducta"],
                max_popularity_views=500_000_000,
                exploration_rate=1.0,
                region_policy="western_only",
                target_theory_vector={"T1": 0.72, "T2": 0.92, "T3": 0.84, "T4": 0.68, "T5": 0.90},
                bpm_zones=["128-140"],
            ),
        ]
    else:
        stations = [
            StationConfig(
                station_id="parisian_chic_disco",
                name="Parisian",
                seed_tags=["nu-disco", "french pop", "french house"],
                seed_artists=["L'Imperatrice", "Kid Francescoli", "French 79"],
                max_popularity_views=500_000_000,
                exploration_rate=1.0,
                region_policy="western_only",
                target_theory_vector={"T1": 0.90, "T2": 0.84, "T3": 0.84, "T4": 0.78, "T5": 0.84},
                bpm_zones=["102-124"],
            ),
            StationConfig(
                station_id="edm_dance_party",
                name="EDM",
                seed_tags=["melodic progressive house", "festival dance", "dance pop"],
                seed_artists=["Avicii", "Calvin Harris", "Alesso"],
                max_popularity_views=500_000_000,
                exploration_rate=0.9,
                region_policy="western_only",
                target_theory_vector={"T1": 0.76, "T2": 0.88, "T3": 0.86, "T4": 0.72, "T5": 0.86},
                bpm_zones=["122-132"],
            ),
        ]

    ndcg_scores: list[float] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for st_idx, st in enumerate(stations):
            bandit = ContextualBanditRecommender(
                station_id=st.station_id,
                seed_tags=st.seed_tags,
                exploration_rate=st.exploration_rate,
                model_path=Path(tmpdir) / f"{st.station_id}.pkl",
                station_config=st,
            )
            w_eff = bandit.get_effective_weights()
            anchor12 = [float(x) for x in w_eff[:12]]
            far12 = [max(0.05, min(0.95, 1.0 - x)) for x in anchor12]

            # Build 12 candidates with distinct seeds/artists and graded relevance 3, 2, 1, 0
            # Crucially, give unverified-MIR rel=0 tracks matching seed_tags and high tag overlap
            # to test whether ranking properly demotes unverified/low-view single-seed tracks!
            candidates_with_rel: list[tuple[TrackEntity, int]] = []
            seeds = ["SeedAlpha", "SeedBeta", "SeedGamma", "SeedDelta", "SeedEpsilon", "SeedZeta"]

            # 3 x rel=3: measured MIR close to centroid + cooccurrence >= 2 + sweetspot views
            for i in range(3):
                tr = TrackEntity.build(
                    artist=f"GemArtist_{st_idx}_{i}",
                    title=f"Verified Cooc Gem {i}",
                    tags=[],  # Watch playlist tracks carry no tags in production
                    release_year=2021,
                    view_count=1_200_000 + i * 500_000,
                    duration_seconds=215,
                    video_id=f"vid_r3_{st_idx}_{i}",
                    seed_artist=seeds[i],
                    cooccurrence_count=3 if i == 0 else 2,
                    deezer_id=1000 + i,
                    deezer_bpm=122.0 + i,
                    deezer_rank=720_000,
                    mir_vector=_make_mir_vec(anchor12, 0.92, 0.82, 0.90, 0.80),
                )
                candidates_with_rel.append((tr, 3))

            # 3 x rel=2: measured MIR reasonably close + single-seed + solid views
            for i in range(3):
                perturbed = [max(0.05, min(0.95, v + (0.06 if j % 2 == 0 else -0.06))) for j, v in enumerate(anchor12)]
                tr = TrackEntity.build(
                    artist=f"SolidArtist_{st_idx}_{i}",
                    title=f"Measured Single Seed {i}",
                    tags=[],
                    release_year=2020,
                    view_count=650_000 + i * 200_000,
                    duration_seconds=205,
                    video_id=f"vid_r2_{st_idx}_{i}",
                    seed_artist=seeds[(i + 3) % len(seeds)],
                    cooccurrence_count=1,
                    deezer_id=2000 + i,
                    deezer_bpm=120.0 + i,
                    deezer_rank=540_000,
                    mir_vector=_make_mir_vec(perturbed, 0.35, 0.65, 0.78, 0.42),
                )
                candidates_with_rel.append((tr, 2))

            # 2 x rel=1: measured MIR far from station centroid
            for i in range(2):
                tr = TrackEntity.build(
                    artist=f"OffVibeArtist_{st_idx}_{i}",
                    title=f"Off Centroid Track {i}",
                    tags=st.seed_tags[:1],
                    release_year=2018,
                    view_count=300_000,
                    duration_seconds=230,
                    video_id=f"vid_r1_{st_idx}_{i}",
                    seed_artist=seeds[i % len(seeds)],
                    cooccurrence_count=1,
                    deezer_id=3000 + i,
                    deezer_bpm=88.0,
                    deezer_rank=350_000,
                    mir_vector=_make_mir_vec(far12, 0.35, 0.40, 0.50, 0.30),
                )
                candidates_with_rel.append((tr, 1))

            # 4 x rel=0: unverified MIR (no mir_vector, no deezer_id, no deezer_bpm), single-seed, low views
            for i in range(4):
                tr = TrackEntity.build(
                    artist=f"UnverifiedArtist_{st_idx}_{i}",
                    title=f"Low View Unverified {i}",
                    tags=list(st.seed_tags),  # tempting tag overlap trap
                    release_year=2023,
                    view_count=15_000 + i * 8_000,
                    duration_seconds=195,
                    video_id=f"vid_r0_{st_idx}_{i}",
                    seed_artist=seeds[(i + 2) % len(seeds)],
                    cooccurrence_count=1,
                    deezer_id=None,
                    deezer_bpm=None,
                    deezer_rank=None,
                    mir_vector=[],
                )
                candidates_with_rel.append((tr, 0))

            rel_by_vid = {tr.video_id: rel for tr, rel in candidates_with_rel}
            cands = [tr for tr, _ in candidates_with_rel]
            ranked = bandit.rank_candidates(
                cands,
                seen_artists=set(),
                max_popularity_views=st.max_popularity_views,
                hour=20,
                limit=5,
            )
            ranked_rels = [rel_by_vid[r.track.video_id] for r in ranked]
            ideal_rels = [rel for _, rel in candidates_with_rel]
            ndcg_scores.append(_ndcg_at_k(ranked_rels, ideal_rels, k=5))

    return sum(ndcg_scores) / max(1, len(ndcg_scores))


# ---------------------------------------------------------------------------
# 3. ROUTING F1 (8 stations, Tune & Holdout)
# ---------------------------------------------------------------------------
def _eval_routing_slice(slice_name: str) -> float:
    """Evaluate 8-station macro-F1 using classify_entry_to_station."""
    if slice_name == "tune":
        cases: list[tuple[str, str, list[str], str]] = [
            # pes_passion_groove
            ("Phoenix", "Lisztomania", [], "pes_passion_groove"),
            ("Royel Otis", "Oysters In My Pocket", [], "pes_passion_groove"),
            ("Two Door Cinema Club", "What You Know", [], "pes_passion_groove"),
            # parisian_chic_disco
            ("L'Imperatrice", "Agitations Tropicales", [], "parisian_chic_disco"),
            ("French 79", "Hometown", [], "parisian_chic_disco"),
            ("Parcels", "Overnight", [], "parisian_chic_disco"),
            # us_hiphop_bouncy
            ("bbno$", "edamame", [], "us_hiphop_bouncy"),
            ("Kendrick Lamar", "Not Like Us", [], "us_hiphop_bouncy"),
            ("Anderson .Paak", "Come Down", [], "us_hiphop_bouncy"),
            # japan_hiphop_street
            ("BAD HOP", "Kawasaki Drift", [], "japan_hiphop_street"),
            ("Awich", "GILA GILA", [], "japan_hiphop_street"),
            ("Daichi Yamamoto", "Paradise", ["japanese hip hop"], "japan_hiphop_street"),
            # edm_dance_party
            ("Avicii", "Wake Me Up", [], "edm_dance_party"),
            ("Calvin Harris", "Summer", [], "edm_dance_party"),
            ("Eric Prydz", "Opus", ["progressive house"], "edm_dance_party"),
            # ukg_bass_bounce (key confusion boundary with edm_dance_party)
            ("Sammy Virji", "If U Need It", [], "ukg_bass_bounce"),
            ("Chrystal", "The Days (NOTION Remix)", [], "ukg_bass_bounce"),
            ("Silva Bumpa", "Feel Da Bass", [], "ukg_bass_bounce"),
            ("Main Phase", "Smoke", [], "ukg_bass_bounce"),
            ("Bklava", "Only For Tonight", [], "ukg_bass_bounce"),
            # melodic_rap_alt
            ("Juice WRLD", "Lucid Dreams", [], "melodic_rap_alt"),
            ("Post Malone", "Circles", [], "melodic_rap_alt"),
            ("Tate McRae", "greedy", [], "melodic_rap_alt"),
            # jpop_citypop_groove (key confusion boundary with Western stations for Romanized JP)
            ("Fujii Kaze", "Shinunoga E-Wa", [], "jpop_citypop_groove"),
            ("Yorushika", "Say It.", [], "jpop_citypop_groove"),
            ("ZUTOMAYO", "Byoushinwo Kamu", [], "jpop_citypop_groove"),
            ("Aimer", "Zankyosanka", [], "jpop_citypop_groove"),
        ]
    else:
        cases = [
            # pes_passion_groove
            ("Oberhofer", "Away Frm U", [], "pes_passion_groove"),
            ("Vampire Weekend", "A-Punk", [], "pes_passion_groove"),
            ("Foster The People", "Helena Beat", [], "pes_passion_groove"),
            # parisian_chic_disco
            ("Kid Francescoli", "Moon", [], "parisian_chic_disco"),
            ("Polo & Pan", "Canopee", [], "parisian_chic_disco"),
            ("Bon Entendeur", "Le temps est bon", [], "parisian_chic_disco"),
            # us_hiphop_bouncy
            ("J. Cole", "Middle Child", [], "us_hiphop_bouncy"),
            ("KYLE", "iSpy", [], "us_hiphop_bouncy"),
            ("Denzel Curry", "Walkin", [], "us_hiphop_bouncy"),
            # japan_hiphop_street
            ("ZORN", "My Life", [], "japan_hiphop_street"),
            ("JJJ", "HPN", [], "japan_hiphop_street"),
            ("Kvi Baba", "TOMBI", ["j-rap"], "japan_hiphop_street"),
            # edm_dance_party
            ("Martin Garrix", "Animals", [], "edm_dance_party"),
            ("Swedish House Mafia", "Don't You Worry Child", [], "edm_dance_party"),
            ("Deadmau5", "Strobe", ["progressive house"], "edm_dance_party"),
            # ukg_bass_bounce
            ("Interplanetary Criminal", "B.O.T.A.", [], "ukg_bass_bounce"),
            ("Conducta", "Whippet", [], "ukg_bass_bounce"),
            ("Soul Mass Transit System", "Keep On", [], "ukg_bass_bounce"),
            ("Piri & Tommy", "on & on", [], "ukg_bass_bounce"),
            ("DJ Q", "U Wot", [], "ukg_bass_bounce"),
            # melodic_rap_alt
            ("The Kid LAROI", "WITHOUT YOU", [], "melodic_rap_alt"),
            ("Billie Eilish", "bad guy", [], "melodic_rap_alt"),
            ("d4vd", "Romantic Homicide", [], "melodic_rap_alt"),
            # jpop_citypop_groove
            ("Tatsuro Yamashita", "Ride On Time", [], "jpop_citypop_groove"),
            ("Eve", "Kaikai Kitan", [], "jpop_citypop_groove"),
            ("LiSA", "Gurenge", [], "jpop_citypop_groove"),
            ("Casiopea", "Mint Jams", [], "jpop_citypop_groove"),
        ]

    preds = [classify_entry_to_station(a, t, tags) for a, t, tags, _ in cases]
    golds = [expected for _, _, _, expected in cases]

    f1s: list[float] = []
    for st_id in ALL_8_STATIONS:
        tp = sum(1 for p, g in zip(preds, golds, strict=True) if p == st_id and g == st_id)
        fp = sum(1 for p, g in zip(preds, golds, strict=True) if p == st_id and g != st_id)
        fn = sum(1 for p, g in zip(preds, golds, strict=True) if p != st_id and g == st_id)
        f1s.append(_f1(tp, fp, fn))
    return sum(f1s) / len(f1s)


# ---------------------------------------------------------------------------
# 4. DIVERSITY (10-track batch, Tune & Holdout)
# ---------------------------------------------------------------------------
def _eval_diversity_slice(slice_name: str) -> float:
    """Evaluate 10-track batch diversity: unique seed ratio, 0 consecutive same-seed, 30-40% explore."""
    if slice_name == "tune":
        configs = [
            ("pes_passion_groove", ["Phoenix", "Royel Otis", "Oberhofer", "Vampire Weekend", "Foster The People"], ["Phoenix"]),
            ("ukg_bass_bounce", ["Sammy Virji", "Conducta", "Interplanetary Criminal", "Oppidan", "MPH"], ["Sammy Virji"]),
        ]
    else:
        configs = [
            ("parisian_chic_disco", ["L'Imperatrice", "Kid Francescoli", "French 79", "Parcels", "Metronomy"], ["L'Imperatrice"]),
            ("edm_dance_party", ["Avicii", "Calvin Harris", "Alesso", "Kygo", "Zedd"], ["Avicii"]),
        ]

    scores: list[float] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for st_id, seeds, recent_seeds in configs:
            st = StationConfig(
                station_id=st_id,
                name=st_id,
                seed_tags=["indie pop", "electronic"],
                seed_artists=list(seeds),
                max_popularity_views=500_000_000,
                exploration_rate=1.0,
                region_policy="western_only",
                target_theory_vector={"T1": 0.85, "T2": 0.85, "T3": 0.85, "T4": 0.80, "T5": 0.85},
            )
            bandit = ContextualBanditRecommender(
                station_id=st.station_id,
                seed_tags=st.seed_tags,
                exploration_rate=st.exploration_rate,
                model_path=Path(tmpdir) / f"div_{st_id}.pkl",
                station_config=st,
            )
            w_eff = bandit.get_effective_weights()
            anchor12 = [float(x) for x in w_eff[:12]]

            # Create 20 candidates across 5 seeds (4 tracks per seed), where seeds[1] is a strong
            # dominant seed (highest co-occurrence & views) to stress-test consecutive-seed & monopoly guards.
            candidates: list[TrackEntity] = []
            for s_idx, seed in enumerate(seeds):
                for j in range(4):
                    is_dominant = s_idx == 1
                    cooc = 3 if is_dominant else (2 if j == 0 else 1)
                    d1 = 0.95 if is_dominant else (0.78 if j == 0 else 0.55)
                    d3 = 0.92 if is_dominant else 0.78
                    vec = _make_mir_vec(anchor12, d1, 0.75, d3, 0.72)
                    candidates.append(
                        TrackEntity.build(
                            artist=f"{st_id}_Artist_{s_idx}_{j}",
                            title=f"Track_{s_idx}_{j}",
                            tags=[],
                            release_year=2021,
                            view_count=1_500_000 + s_idx * 100_000 + j * 50_000,
                            duration_seconds=210,
                            video_id=f"div_{st_id}_{s_idx}_{j}",
                            seed_artist=seed,
                            cooccurrence_count=cooc,
                            deezer_id=5000 + s_idx * 10 + j,
                            deezer_bpm=124.0,
                            deezer_rank=680_000,
                            mir_vector=vec,
                        )
                    )

            batch = bandit.rank_candidates(
                candidates,
                seen_artists=set(),
                max_popularity_views=st.max_popularity_views,
                hour=20,
                limit=10,
                recent_seed_artists=recent_seeds,
            )
            if len(batch) < 2:
                scores.append(0.0)
                continue

            batch_seeds = [(r.track.seed_artist or "").strip().lower() for r in batch]
            unique_seed_ratio = len(set(batch_seeds)) / float(min(len(batch), len(seeds)))
            consec_same = sum(1 for a, b in itertools.pairwise(batch_seeds) if a and a == b)
            no_consec_score = 1.0 - (consec_same / float(len(batch) - 1))

            explore_ratio = sum(1 for r in batch if r.mode == "探索") / float(len(batch))
            if 0.30 <= explore_ratio <= 0.40:
                explore_score = 1.0
            else:
                dist = min(abs(explore_ratio - 0.30), abs(explore_ratio - 0.40))
                explore_score = max(0.0, 1.0 - dist / 0.30)

            # Also reward balanced seed cap (max 2 tracks per seed when 5 seeds x 2 = 10 slots)
            max_per_seed = max(batch_seeds.count(s) for s in set(batch_seeds))
            balance_score = 1.0 if max_per_seed <= 2 else max(0.0, 1.0 - (max_per_seed - 2) * 0.25)

            scores.append(
                0.30 * unique_seed_ratio
                + 0.35 * no_consec_score
                + 0.20 * explore_score
                + 0.15 * balance_score
            )

    return sum(scores) / max(1, len(scores))


# ---------------------------------------------------------------------------
# 5. CREDIT F1 (Combined-credit exclusion vs indivisible band preservation)
# ---------------------------------------------------------------------------
def _eval_credit_slice(slice_name: str) -> float:
    """Evaluate combined-credit splitting exclusion vs normal/indivisible artist preservation."""
    if slice_name == "tune":
        familiar_artists = {
            "Chrystal & NOTION",
            "Calvin Harris feat. Rihanna",
            "Fred again.. x Baby Keem",
            "Earth, Wind & Fire",
            "Above & Beyond",
            "Florence + The Machine",
        }
        # (candidate_artist, should_be_excluded)
        candidates_spec = [
            ("NOTION", True),
            ("Rihanna", True),
            ("Baby Keem", True),
            ("Chrystal", True),
            ("Earth, Wind & Fire", True),
            ("Above & Beyond", True),
            # Innocent normal artists sharing a word with indivisible band names -> MUST NOT be excluded
            ("Fire", False),
            ("Wind", False),
            ("Beyond", False),
            ("Machine", False),
            ("The Temper Trap", False),
            ("Parcels", False),
        ]
    else:
        familiar_artists = {
            "Disclosure ft. Eliza Rose",
            "French 79 & Kid Francescoli",
            "Skrillex, Fred again.. & Flowdan",
            "Chase & Status",
            "Simon & Garfunkel",
            "Hall & Oates",
            "Mumford & Sons",
        }
        candidates_spec = [
            ("Eliza Rose", True),
            ("Kid Francescoli", True),
            ("Flowdan", True),
            ("Disclosure", True),
            ("Chase & Status", True),
            ("Simon & Garfunkel", True),
            # Innocent normal artists sharing a word with indivisible band names -> MUST NOT be excluded
            ("Status", False),
            ("Simon", False),
            ("Hall", False),
            ("Sons", False),
            ("Metronomy", False),
            ("Bicep", False),
        ]

    # Exercise split_artist_credits directly (sanity) + full CandidatePoolDigger.dig_station
    _ = [split_artist_credits(a) for a in familiar_artists]

    seed_item = {
        "videoId": "seed_credit_001",
        "title": "Girlfriend",
        "artists": [{"name": "Phoenix", "id": "UC_seed_phx"}],
        "videoType": "MUSIC_VIDEO_TYPE_ATV",
        "duration_seconds": 204,
        "views": "15M",
    }
    watch_items = [
        {
            "videoId": f"cred_{idx}",
            "title": f"Original Song {idx}",
            "artists": [{"name": artist_name, "id": f"UC_cred_{idx}"}],
            "videoType": "MUSIC_VIDEO_TYPE_ATV",
            "length": "3:30",
            "views": "2M",
        }
        for idx, (artist_name, _) in enumerate(candidates_spec)
    ]
    stub_yt = _OfflineYTClient(
        seed_resolutions={"phoenix": seed_item},
        watch_tracks_by_vid={"seed_credit_001": watch_items},
    )
    adapter = YouTubeMusicAdapter(client=stub_yt, check_embeddable=False)
    station = StationConfig(
        station_id="pes_passion_groove",
        name="PES",
        seed_tags=["indie pop"],
        seed_artists=["Phoenix"],
        max_popularity_views=500_000_000,
        exploration_rate=1.0,
        region_policy="western_only",
        spotify_anchor_seeds=["Phoenix - Girlfriend"],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        db = RadioDatabase(Path(tmpdir) / "eval_credit.db")
        digger = CandidatePoolDigger(db=db, yt_adapter=adapter)
        digger.dig_station(
            station,
            target_pool_size=50,
            max_seeds=2,
            max_tracks_per_seed=50,
            max_tracks_per_artist_in_pool=5,
            known_familiar_artists=familiar_artists,
        )
        kept_rows = db.get_eligible_candidates(station.station_id, station.max_popularity_views)
        kept_vids = {tr.video_id for tr in kept_rows}

    tp = fp = fn = 0
    for idx, (_artist_name, should_exclude) in enumerate(candidates_spec):
        excluded = f"cred_{idx}" not in kept_vids
        if should_exclude and excluded:
            tp += 1
        elif (not should_exclude) and excluded:
            fp += 1
        elif should_exclude and (not excluded):
            fn += 1
    return _f1(tp, fp, fn)


def _evaluate_slice(slice_name: str) -> dict[str, float]:
    noise_f1 = _eval_noise_slice(slice_name)
    ndcg5 = _eval_ndcg5_slice(slice_name)
    routing_f1 = _eval_routing_slice(slice_name)
    diversity = _eval_diversity_slice(slice_name)
    credit_f1 = _eval_credit_slice(slice_name)
    score = (
        WEIGHTS["noise_f1"] * noise_f1
        + WEIGHTS["ndcg5"] * ndcg5
        + WEIGHTS["routing_f1"] * routing_f1
        + WEIGHTS["diversity"] * diversity
        + WEIGHTS["credit_f1"] * credit_f1
    )
    return {
        "score": round(score, 6),
        "noise_f1": round(noise_f1, 6),
        "ndcg5": round(ndcg5, 6),
        "routing_f1": round(routing_f1, 6),
        "diversity": round(diversity, 6),
        "credit_f1": round(credit_f1, 6),
    }


def main() -> int:
    t0 = time.perf_counter()
    tune = _evaluate_slice("tune")
    holdout = _evaluate_slice("holdout")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    result = {
        "selection_score": tune["score"],
        "holdout_score": holdout["score"],
        "noise_f1": tune["noise_f1"],
        "ndcg5": tune["ndcg5"],
        "routing_f1": tune["routing_f1"],
        "diversity": tune["diversity"],
        "credit_f1": tune["credit_f1"],
        "holdout_metrics": {
            "noise_f1": holdout["noise_f1"],
            "ndcg5": holdout["ndcg5"],
            "routing_f1": holdout["routing_f1"],
            "diversity": holdout["diversity"],
            "credit_f1": holdout["credit_f1"],
        },
        "elapsed_ms": elapsed_ms,
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
