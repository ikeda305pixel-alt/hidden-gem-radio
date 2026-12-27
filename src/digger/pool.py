"""Stage 1 Candidate Generation: Collaborative Co-occurrence Graph & Official Official-Audio-Only Digger.

Completely eliminates generic genre-keyword searches from primary discovery.
Expands each station strictly from its own:
  1. YouTube watch-history weighted seeds
  2. Spotify curated anchor tracks
  3. PES 2011 / Emily in Paris curated anchors

via:
  - ytmusic.get_watch_playlist(videoId=..., radio=True, limit=25)
  - ytmusic.get_artist(browseId) -> related real artists -> songs #3..#15 deep cuts

Tracks appearing across multiple distinct seeds receive elevated `cooccurrence_count` and
human-readable `discovery_route` (e.g., `共起2シード: bbno$ × KYLE 関連`).

CLI:
    python -m src.digger.pool --reset-tracks
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from typing import Any

from src.adapters.deezer import DeezerClient
from src.adapters.youtube import YouTubeMusicAdapter
from src.db import RadioDatabase
from src.digger.listenbrainz import ListenBrainzClient
from src.models import (
    StationConfig,
    TrackEntity,
    normalize_artist,
    split_artist_credits,
)
from src.recommender.audio_mir import AudioMIRExtractor

logger = logging.getLogger(__name__)

# Indivisible band/duo names containing &, +, ,, or / that must NOT be split into unrelated solo tokens
_INDIVISIBLE_BAND_NAMES: frozenset[str] = frozenset(
    {
        "earth wind fire",
        "above beyond",
        "florence the machine",
        "chase status",
        "simon garfunkel",
        "hall oates",
        "mumford sons",
        "belle sebastian",
        "kool the gang",
        "sly the family stone",
        "polo pan",
        "ac dc",
        "brooks dunn",
        "dan shay",
        "angus julia stone",
        "crosby stills nash",
        "bob marley the wailers",
        "tom petty the heartbreakers",
        "nick cave the bad seeds",
        "echo the bunnymen",
        "siouxsie the banshees",
        "fitz and the tantrums",
        "of monsters and men",
    }
)
_EXPLICIT_COLLAB_RE = re.compile(
    r"(?:\b(?:feat|ft|vs)\.?(?=\s|$)|\b(?:featuring|with)\b|\s+x\s+|×)",
    re.IGNORECASE,
)


def _expand_artist_exclusion_tokens(raw_artist: str) -> set[str]:
    """Expand artist string into exclusion tokens while keeping indivisible band/duo names intact."""
    tokens: set[str] = set()
    full_norm = normalize_artist(raw_artist)
    if full_norm:
        tokens.add(full_norm)
    if full_norm in _INDIVISIBLE_BAND_NAMES and not _EXPLICIT_COLLAB_RE.search(raw_artist or ""):
        return tokens
    for tok in split_artist_credits(raw_artist):
        if tok:
            tokens.add(tok)
    return tokens


def _parse_anchor(anchor: str) -> tuple[str, str]:
    text = str(anchor or "").strip()
    if " - " in text:
        left, right = text.split(" - ", 1)
        return left.strip(), right.strip()
    return text, ""


def _format_discovery_route(sources: list[str], cooccurrence_count: int) -> str:
    short_names: list[str] = []
    seen_norm: set[str] = set()
    for raw in sources:
        cleaned = raw.replace(" 関連アーティスト", "").replace(" 関連", "").strip()
        norm = normalize_artist(cleaned) or cleaned.lower()
        if cleaned and norm not in seen_norm:
            seen_norm.add(norm)
            short_names.append(cleaned)

    if cooccurrence_count >= 2 and len(short_names) >= 2:
        joined = " × ".join(short_names[:3])
        return f"共起{cooccurrence_count}シード: {joined} 関連"
    if short_names:
        return f"{short_names[0]} 関連"
    return "協調グラフ発掘"


class CandidatePoolDigger:
    """Stage 1 Collaborative Graph Digger: official songs only, multi-seed co-occurrence, zero AI slop."""

    def __init__(
        self,
        db: RadioDatabase,
        yt_adapter: YouTubeMusicAdapter | None = None,
        lb_client: ListenBrainzClient | None = None,
        deezer_client: DeezerClient | None = None,
        mir_extractor: AudioMIRExtractor | None = None,
        enable_mir_enrichment: bool = False,
        max_mir_tracks_per_dig: int = 15,
    ) -> None:
        self.db = db
        self.yt = yt_adapter or YouTubeMusicAdapter()
        # Kept only as optional constructor arg for legacy callers; never used for generic genre-tag blasting
        self.lb = lb_client
        self.deezer = deezer_client
        self.mir_extractor = mir_extractor
        self.enable_mir_enrichment = enable_mir_enrichment
        self.max_mir_tracks_per_dig = max(0, int(max_mir_tracks_per_dig))

    def _build_station_seed_plan(
        self,
        station: StationConfig,
        max_seeds: int = 8,
    ) -> list[tuple[str, str, str, str | None]]:
        """Build ordered list of (artist, title, seed_label, archetype) exclusively from this station's seeds."""
        plan: list[tuple[str, str, str, str | None]] = []
        seen_keys: set[tuple[str, str]] = set()
        default_arch = station.theory_archetypes[0] if station.theory_archetypes else None

        is_mc_cross = station.station_id == "modern_country_crossover"
        _non_native_mc = frozenset(
            {
                "avicii", "pitbull", "vigiland", "marshmello", "diplo",
                "post malone", "lil nas x", "bebe rexha", "nelly", "kesha", "ke$ha", "ke ha",
            }
        )

        def _add(artist: str, title: str, label: str, arch: str | None) -> bool:
            a = artist.strip()
            t = title.strip()
            if not a:
                return False
            if is_mc_cross:
                credits = split_artist_credits(a)
                primary = credits[0] if credits else normalize_artist(a)
                if primary in _non_native_mc:
                    return False
            k = (a.lower(), t.lower())
            if k in seen_keys:
                return False
            seen_keys.add(k)
            plan.append((a, t, label.strip() or a, arch))
            return True

        # 1. Highest-weight YouTube watch history seeds for this station
        accepted_weighted = 0
        for item in sorted(
            station.weighted_seeds,
            key=lambda x: float(x.get("weight", 0.0)),
            reverse=True,
        ):
            w_artist = str(item.get("artist") or "").strip()
            w_title = str(item.get("top_title") or item.get("title") or "").strip()
            if _add(w_artist, w_title, w_artist, default_arch):
                accepted_weighted += 1
                if accepted_weighted >= 4:
                    break

        # 2. Curated Spotify anchor tracks (2-pass primary-artist diversification so 1 artist never monopolizes [:6])
        chosen_anchors: list[tuple[int, str, str]] = []
        deferred_anchors: list[tuple[int, str, str]] = []
        seen_primary_artists: set[str] = {
            (split_artist_credits(row[0])[0] if split_artist_credits(row[0]) else normalize_artist(row[0]))
            for row in plan
            if row[0]
        }
        for idx, anchor in enumerate(station.spotify_anchor_seeds):
            a, t = _parse_anchor(anchor)
            if not a:
                continue
            tokens = split_artist_credits(a)
            primary = tokens[0] if tokens else normalize_artist(a)
            if is_mc_cross and primary in _non_native_mc:
                continue
            if primary and primary not in seen_primary_artists and len(chosen_anchors) < 6:
                seen_primary_artists.add(primary)
                chosen_anchors.append((idx, a, t))
            else:
                deferred_anchors.append((idx, a, t))
        for item in deferred_anchors:
            if len(chosen_anchors) >= 6:
                break
            chosen_anchors.append(item)
        for idx, a, t in chosen_anchors:
            arch = (
                station.theory_archetypes[idx % len(station.theory_archetypes)]
                if station.theory_archetypes
                else None
            )
            _add(a, t, a, arch)

        # 3. PES 2011 & Emily in Paris anchors for this station (cult/chic crossover seeds)
        for anchor in [*station.pes_anchors[:2], *station.emily_anchors[:2]]:
            a, t = _parse_anchor(anchor)
            _add(a, t, a, default_arch)

        # 4. Fallback to explicit station seed_artists if no song anchors exist (e.g. minimal unit-test station)
        if not plan:
            for artist in station.seed_artists[:4]:
                _add(artist, "", artist, default_arch)

        if station.station_id == "fast_furious_drive" and len(plan) >= 2:
            from src.recommender.bandit import classify_fast_furious_style

            street_rows: list[tuple[str, str, str, str | None]] = []
            latin_rows: list[tuple[str, str, str, str | None]] = []
            for row in plan:
                if classify_fast_furious_style(row[0], row[1]) == "latin":
                    latin_rows.append(row)
                else:
                    street_rows.append(row)
            if street_rows and latin_rows:
                interleaved: list[tuple[str, str, str, str | None]] = []
                i = j = 0
                while i < len(street_rows) or j < len(latin_rows):
                    if i < len(street_rows):
                        interleaved.append(street_rows[i])
                        i += 1
                    if j < len(latin_rows):
                        interleaved.append(latin_rows[j])
                        j += 1
                plan = interleaved

        if station.station_id == "modern_country_crossover" and len(plan) >= 2:
            from src.recommender.bandit import classify_modern_country_style

            edm_rows: list[tuple[str, str, str, str | None]] = []
            trap_rows: list[tuple[str, str, str, str | None]] = []
            for row in plan:
                if classify_modern_country_style(row[0], row[1]) == "trap":
                    trap_rows.append(row)
                else:
                    edm_rows.append(row)
            if edm_rows and trap_rows:
                interleaved: list[tuple[str, str, str, str | None]] = []
                i = j = 0
                while i < len(edm_rows) or j < len(trap_rows):
                    if i < len(edm_rows):
                        interleaved.append(edm_rows[i])
                        i += 1
                    if j < len(trap_rows):
                        interleaved.append(trap_rows[j])
                        j += 1
                plan = interleaved

        return plan[:max_seeds]

    def dig_station(
        self,
        station: StationConfig,
        target_pool_size: int = 60,
        max_lb_resolves: int = 16,
        known_video_ids: set[str] | None = None,
        known_track_keys: set[str] | None = None,
        known_familiar_artists: set[str] | None = None,
        max_seeds: int = 8,
        max_alt_searches_per_dig: int = 12,
        max_tracks_per_artist_in_pool: int = 2,
        max_tracks_per_seed: int | None = None,
        min_single_seed_views: int | None = None,
    ) -> dict[str, Any]:
        """Run Stage 1 Collaborative Co-occurrence Graph digging strictly within station's own seed graph."""
        from src.models import has_modern_country_anchor, is_japanese_music_entity

        _ = max_lb_resolves  # Preserved for signature compatibility
        is_mc_cross = station.station_id == "modern_country_crossover"
        pure_edm_main_dig_artists = frozenset({"avicii", "pitbull", "vigiland", "marshmello"})
        blocked_artists = self.db.get_blocked_artists_30d()
        blacklisted_vids = set(self.db.get_blacklisted_video_ids())
        known_vids = set(known_video_ids or set())
        skip_keys = set(known_track_keys or set())

        # Expand combined credits (e.g. "Chrystal & NOTION" -> {"chrystal", "notion"}) while keeping indivisible bands intact
        familiar_artists: set[str] = set()
        for raw_a in known_familiar_artists or set():
            familiar_artists.update(_expand_artist_exclusion_tokens(raw_a))

        is_western_only = station.region_policy == "western_only"
        allow_inst = (station.station_id == "lofi_jazz_sampling") or any(
            "instrumental" in t or "lo-fi" in t or "lofi" in t for t in station.seed_tags
        )
        if is_western_only:
            purger = getattr(self.db, "purge_japanese_unheard_for_station", None)
            if callable(purger):
                purger(station.station_id)
        if is_mc_cross:
            mc_purger = getattr(self.db, "purge_non_country_unheard_for_modern_country", None) or getattr(
                self.db, "purge_pure_edm_drift_for_modern_country", None
            )
            if callable(mc_purger):
                mc_purger(station.station_id)
        embed_check_enabled = bool(getattr(self.yt, "embed_check_enabled", False))
        pool_artist_cap = max(1, int(max_tracks_per_artist_in_pool))
        pool_artist_counts = self.db.count_unheard_by_artist(
            station.station_id,
            station.max_popularity_views,
        )

        seed_plan = self._build_station_seed_plan(station, max_seeds=max_seeds)
        if is_western_only:
            seed_plan = [
                row
                for row in seed_plan
                if not is_japanese_music_entity(row[0], row[1])
            ]

        # Seed-artist self-exclusion (including split collab credits like "Chrystal & NOTION" -> "notion")
        seed_artist_tokens: set[str] = set()
        for q_artist, _q_title, seed_label, _q_arch in seed_plan:
            for raw_seed_name in (q_artist, seed_label):
                seed_artist_tokens.update(_expand_artist_exclusion_tokens(raw_seed_name))

        # Resolve official seed songs (and artist browseIds) via filter="songs"
        resolved_seeds: list[tuple[str, str, str | None, str | None]] = []
        seen_seed_vids: set[str] = set()
        for q_artist, q_title, seed_label, q_arch in seed_plan:
            resolve_title = q_title
            if is_mc_cross and not resolve_title:
                low_art = q_artist.lower()
                if "diplo" in low_art:
                    resolve_title = "Thomas Wesley country"
                elif "post malone" in low_art:
                    resolve_title = "F-1 Trillion country"
                else:
                    resolve_title = "country crossover"
            res = self.yt.resolve_track(q_artist, resolve_title)
            if not res or not res.platform_track_id:
                continue
            if res.platform_track_id in seen_seed_vids:
                continue
            seen_seed_vids.add(res.platform_track_id)
            resolved_seeds.append((res.platform_track_id, seed_label, res.artist_browse_id, q_arch))

        # Aggregate candidates across distinct seed artists (prevents same-artist self-co-occurrence)
        graph_candidates: dict[str, TrackEntity] = {}
        seed_hit_sets: dict[str, set[str]] = {}
        source_labels: dict[str, list[str]] = {}
        primary_seed_for_vid: dict[str, str] = {}
        seen_artist_browse_ids: set[str] = set()

        skipped_popular = 0
        skipped_blocked = 0
        skipped_known = 0
        skipped_region_mismatch = 0
        skipped_familiar_artist = 0
        skipped_artist_cap = 0
        skipped_seed_cap = 0
        skipped_low_views = 0

        from src.models import has_japanese_metadata, is_blocked_noise_metadata

        def _ingest(tracks: list[TrackEntity], seed_artist_key: str, label: str) -> None:
            nonlocal skipped_popular, skipped_blocked, skipped_known, skipped_region_mismatch, skipped_familiar_artist
            for tr in tracks:
                if not tr.video_id:
                    continue
                if tr.video_id in known_vids or tr.video_id in seen_seed_vids or tr.canonical_key in skip_keys:
                    skipped_known += 1
                    continue
                # If already blacklisted (e.g. legacy yt_error_150), only retain when embed_check_enabled
                # so the replacement pass below can rescue it via OMV / Official Lyric Video.
                if tr.video_id in blacklisted_vids and not embed_check_enabled:
                    skipped_known += 1
                    continue
                if is_blocked_noise_metadata(
                    title=tr.title,
                    artist=tr.artist,
                    extra_texts=[*tr.tags],
                ):
                    skipped_blocked += 1
                    continue
                if is_mc_cross and not has_modern_country_anchor(
                    title=tr.title,
                    artist=tr.artist,
                    tags=tr.tags,
                ):
                    skipped_region_mismatch += 1
                    continue
                artist_tokens = _expand_artist_exclusion_tokens(tr.artist)
                if artist_tokens & blocked_artists:
                    skipped_blocked += 1
                    continue
                if is_western_only and (
                    is_japanese_music_entity(tr.artist, tr.title)
                    or has_japanese_metadata(
                        title=tr.title,
                        artist=tr.artist,
                        extra_texts=[*tr.tags],
                    )
                ):
                    skipped_region_mismatch += 1
                    continue
                if artist_tokens & (familiar_artists | seed_artist_tokens):
                    skipped_familiar_artist += 1
                    continue
                if tr.view_count is not None and tr.view_count > station.max_popularity_views:
                    skipped_popular += 1
                    continue

                dedup_key = tr.video_id
                if dedup_key not in graph_candidates:
                    graph_candidates[dedup_key] = tr
                    seed_hit_sets[dedup_key] = {seed_artist_key}
                    source_labels[dedup_key] = [label]
                    primary_seed_for_vid[dedup_key] = seed_artist_key
                else:
                    seed_hit_sets[dedup_key].add(seed_artist_key)
                    if label not in source_labels[dedup_key]:
                        source_labels[dedup_key].append(label)
                    existing = graph_candidates[dedup_key]
                    if existing.view_count is None and tr.view_count is not None:
                        existing.view_count = tr.view_count
                    if existing.duration_seconds is None and tr.duration_seconds is not None:
                        existing.duration_seconds = tr.duration_seconds

        for seed_vid, seed_label, artist_browse_id, seed_arch in resolved_seeds:
            # Unify co-occurrence key by normalized seed artist so 2 songs by the same artist never self-co-occur
            artist_key = f"artist:{normalize_artist(seed_label) or seed_label.lower()}"

            # 1. Watch Playlist Radio neighborhood (tighter window on western_only to avoid JP radio drift)
            watch_limit = 12 if is_western_only else 25
            try:
                related = self.yt.get_related_tracks(
                    seed_vid,
                    limit=watch_limit,
                    seed_artist=seed_label,
                    seed_archetype=seed_arch,
                    reject_japanese_context=is_western_only,
                    allow_instrumental=allow_inst,
                )
            except TypeError:
                related = self.yt.get_related_tracks(
                    seed_vid,
                    limit=watch_limit,
                    seed_artist=seed_label,
                    seed_archetype=seed_arch,
                )
            _ingest(related, artist_key, f"{seed_label} 関連")

            # 2. Related real artists -> deep cuts (songs #3..#15), deduplicated per artist_browse_id
            skip_pure_edm_deep_cuts = is_mc_cross and any(
                tok in pure_edm_main_dig_artists for tok in split_artist_credits(seed_label)
            )
            if artist_browse_id and artist_browse_id not in seen_artist_browse_ids and not skip_pure_edm_deep_cuts:
                seen_artist_browse_ids.add(artist_browse_id)
                try:
                    deep_cuts = self.yt.get_artist_related_deep_cuts(
                        artist_browse_id,
                        seed_label=seed_label,
                        seed_archetype=seed_arch,
                        max_related_artists=3,
                        reject_japanese_context=is_western_only,
                        allow_instrumental=allow_inst,
                    )
                except TypeError:
                    deep_cuts = self.yt.get_artist_related_deep_cuts(
                        artist_browse_id,
                        seed_label=seed_label,
                        seed_archetype=seed_arch,
                        max_related_artists=3,
                    )
                _ingest(deep_cuts, artist_key, f"{seed_label} 関連アーティスト")

        # 3. Country-fusion anchored discovery queries (modern_country_crossover)
        if is_mc_cross and station.discovery_queries:
            query_finder = getattr(self.yt, "search_tracks_by_query", None)
            if callable(query_finder):
                default_arch = station.theory_archetypes[0] if station.theory_archetypes else None
                for q in station.discovery_queries[:6]:
                    q_clean = str(q or "").strip()
                    if not q_clean:
                        continue
                    try:
                        found = query_finder(
                            q_clean,
                            limit=12,
                            seed_label=q_clean,
                            seed_archetype=default_arch,
                            reject_japanese_context=is_western_only,
                            allow_instrumental=allow_inst,
                        )
                    except TypeError:
                        found = query_finder(q_clean, limit=12)
                    _ingest(found, f"query:{q_clean.lower()}", f"クエリ:{q_clean}")

        # Prioritize multi-seed co-occurring gems first, then round-robin across distinct seeds
        # so no single seed dominates the candidate pool.
        cooc_items = sorted(
            [kv for kv in graph_candidates.items() if len(seed_hit_sets[kv[0]]) >= 2],
            key=lambda kv: (len(seed_hit_sets[kv[0]]), kv[1].view_count or 0),
            reverse=True,
        )
        single_seed_buckets: dict[str, list[tuple[str, TrackEntity]]] = {}
        for vid_key, tr in graph_candidates.items():
            if len(seed_hit_sets[vid_key]) >= 2:
                continue
            s_key = primary_seed_for_vid.get(vid_key, "artist:unknown")
            single_seed_buckets.setdefault(s_key, []).append((vid_key, tr))
        for bucket in single_seed_buckets.values():
            bucket.sort(key=lambda kv: kv[1].view_count or 0, reverse=True)

        round_robin_items: list[tuple[str, TrackEntity]] = []
        bucket_keys = list(single_seed_buckets.keys())
        round_idx = 0
        while True:
            progressed = False
            for s_key in bucket_keys:
                bucket = single_seed_buckets[s_key]
                if round_idx < len(bucket):
                    round_robin_items.append(bucket[round_idx])
                    progressed = True
            if not progressed:
                break
            round_idx += 1

        ranked_graph = [*cooc_items, *round_robin_items]

        seed_counter = getattr(self.db, "count_unheard_by_seed", None)
        seed_added_counts: dict[str, int] = (
            dict(seed_counter(station.station_id, station.max_popularity_views))
            if callable(seed_counter)
            else {}
        )

        # Enforce per-seed pool cap (max 25% of target_pool_size or max 10 tracks) whenever multiple seeds exist
        # or caller explicitly specifies max_tracks_per_seed.
        distinct_seed_keys = {primary_seed_for_vid[k] for k in graph_candidates} | set(seed_added_counts.keys())
        enforce_seed_cap = (max_tracks_per_seed is not None) or (len(distinct_seed_keys) >= 2)
        per_seed_cap = (
            max(1, int(max_tracks_per_seed))
            if max_tracks_per_seed is not None
            else min(10, max(1, int(target_pool_size * 0.25)))
        )

        added = 0
        cooccurring_count = 0
        mir_enriched_count = 0
        skipped_unembeddable = 0
        replaced_omv = 0
        replaced_lyric = 0
        alt_searches_used = 0
        alt_search_cap = max(0, int(max_alt_searches_per_dig))
        persisted_vids: set[str] = set()
        persisted_keys: set[str] = set()
        alt_finder = getattr(self.yt, "find_embeddable_alternative", None)

        for vid_key, track in ranked_graph:
            if added >= target_pool_size:
                break
            if track.canonical_key in persisted_keys:
                continue
            s_key = primary_seed_for_vid.get(vid_key, "artist:unknown")
            if enforce_seed_cap and seed_added_counts.get(s_key, 0) >= per_seed_cap:
                skipped_seed_cap += 1
                continue
            eff_min_views = (
                int(min_single_seed_views)
                if min_single_seed_views is not None
                else (50_000 if (is_western_only and station.max_popularity_views >= 10_000_000) else 0)
            )
            if (
                eff_min_views > 0
                and len(seed_hit_sets[vid_key]) < 2
                and track.view_count is not None
                and track.view_count < eff_min_views
            ):
                skipped_low_views += 1
                continue
            a_norm = normalize_artist(track.artist)
            if a_norm and pool_artist_counts.get(a_norm, 0) >= pool_artist_cap:
                skipped_artist_cap += 1
                continue

            replacement_tag = ""
            is_unembeddable = (track.video_id in blacklisted_vids) or (
                embed_check_enabled and not self.yt.is_video_embeddable(track.video_id)
            )
            if is_unembeddable:
                if track.video_id not in blacklisted_vids:
                    self.db.blacklist_unplayable(
                        track.video_id,
                        reason="oembed_embed_disabled",
                        yt_error_code=150,
                        ttl_days=30,
                    )
                    blacklisted_vids.add(track.video_id)

                alt_result = None
                if callable(alt_finder) and alt_searches_used < alt_search_cap:
                    alt_searches_used += 1
                    exclude_ids = known_vids | blacklisted_vids | seen_seed_vids | persisted_vids
                    try:
                        alt_result = alt_finder(
                            track.artist,
                            track.title,
                            exclude_video_ids=exclude_ids,
                            allow_instrumental=allow_inst,
                        )
                    except TypeError:
                        alt_result = alt_finder(
                            track.artist,
                            track.title,
                            exclude_video_ids=exclude_ids,
                        )

                if alt_result is None:
                    skipped_unembeddable += 1
                    continue

                alt_track, alt_kind = alt_result
                if not alt_track.video_id or alt_track.video_id in persisted_vids:
                    skipped_unembeddable += 1
                    continue

                track = TrackEntity(
                    track_id=track.track_id,
                    canonical_key=track.canonical_key,
                    isrc=track.isrc,
                    mbid=track.mbid,
                    artist=track.artist,
                    title=track.title,
                    tags=list(track.tags),
                    release_year=track.release_year,
                    view_count=alt_track.view_count if alt_track.view_count is not None else track.view_count,
                    duration_seconds=(
                        alt_track.duration_seconds
                        if alt_track.duration_seconds is not None
                        else track.duration_seconds
                    ),
                    video_id=alt_track.video_id,
                    source=alt_track.source,
                    seed_artist=track.seed_artist,
                    seed_archetype=track.seed_archetype,
                )
                if alt_kind == "omv":
                    replaced_omv += 1
                    replacement_tag = " [公式MV代替]"
                else:
                    replaced_lyric += 1
                    replacement_tag = " [公式Lyric代替]"

            cooc = max(1, len(seed_hit_sets[vid_key]))
            sources = source_labels[vid_key]
            track.cooccurrence_count = cooc
            track.discovery_sources = sources
            track.discovery_route = f"{_format_discovery_route(sources, cooc)}{replacement_tag}"
            if cooc >= 2:
                cooccurring_count += 1

            # Bounded Stage 2 MIR enrichment (top co-occurring tracks first, capped at max_mir_tracks_per_dig)
            if (
                self.enable_mir_enrichment
                and self.mir_extractor is not None
                and mir_enriched_count < self.max_mir_tracks_per_dig
            ):
                vec16, est_bpm, _src = self.mir_extractor.extract_16d_vector(track, allow_network=True)
                track.mir_vector = [round(float(x), 5) for x in vec16]
                track.deezer_bpm = est_bpm  # None if unmeasured; never fake 118.0
                cached_meta = self.db.get_audio_feature_cache(
                    canonical_key=track.canonical_key,
                    video_id=track.video_id,
                )
                if cached_meta is not None and cached_meta.get("deezer_id") is not None:
                    track.deezer_id = int(cached_meta["deezer_id"])
                    if cached_meta.get("gain") is not None:
                        track.deezer_gain = float(cached_meta["gain"])
                    if cached_meta.get("rank") is not None:
                        track.deezer_rank = int(cached_meta["rank"])
                mir_enriched_count += 1

            self.db.upsert_track(station.station_id, track)
            persisted_vids.add(track.video_id)
            persisted_keys.add(track.canonical_key)
            seed_added_counts[s_key] = seed_added_counts.get(s_key, 0) + 1
            if a_norm:
                pool_artist_counts[a_norm] = pool_artist_counts.get(a_norm, 0) + 1
            added += 1

        total_playable = self.db.count_playable_candidates(
            station.station_id,
            station.max_popularity_views,
            exclude_track_ids=known_vids,
            exclude_canonical_keys=skip_keys,
        )
        return {
            "station_id": station.station_id,
            "added": added,
            "cooccurring_added": cooccurring_count,
            "mir_enriched": mir_enriched_count,
            "skipped_popular": skipped_popular,
            "skipped_blocked_30d": skipped_blocked,
            "skipped_known_history": skipped_known,
            "skipped_region_mismatch": skipped_region_mismatch,
            "skipped_familiar_artist": skipped_familiar_artist,
            "skipped_artist_cap": skipped_artist_cap,
            "skipped_seed_cap": skipped_seed_cap,
            "skipped_low_views": skipped_low_views,
            "skipped_unembeddable": skipped_unembeddable,
            "replaced_omv": replaced_omv,
            "replaced_lyric": replaced_lyric,
            "alt_searches_used": alt_searches_used,
            "total_playable": total_playable,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hidden Gem Radio Stage 1 Pool Manager (purge unrated legacy tracks or dig fresh candidates)."
    )
    parser.add_argument("--db", default="data/radio.db", help="SQLite database path")
    parser.add_argument(
        "--reset-tracks",
        action="store_true",
        help="Purge unrated legacy candidate tracks while preserving playlists and Good/BAD feedback history.",
    )
    args = parser.parse_args(argv)

    db = RadioDatabase(args.db)
    if args.reset_tracks:
        summary = db.reset_unrated_tracks()
        print(json.dumps({"status": "ok", "action": "reset_tracks", **summary}, ensure_ascii=False, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
