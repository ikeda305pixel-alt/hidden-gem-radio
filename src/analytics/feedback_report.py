"""Automated GOOD/BAD feedback analyzer & Markdown report generator (pure stdlib, Termux-ready).

CLI:
    python3 -m src.analytics.feedback_report
    python3 -m src.analytics.feedback_report --days 7
    python3 -m src.analytics.feedback_report --json --out data/report.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "you", "your", "that", "this", "are", "was",
        "feat", "ft", "vs", "official", "video", "audio", "music", "lyric", "lyrics",
        "mv", "hd", "hq", "4k", "ver", "version", "mix", "edit", "radio", "original",
        "topic", "vevo", "records", "channel", "song", "track", "single", "album",
        "prod", "by", "in", "on", "at", "of", "to", "is", "it", "my", "me", "no", "we",
        "part", "pt", "vol", "remaster", "remastered", "extended", "full",
    }
)
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9']{1,}")
_CJK_TOKEN_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]{2,}")


def _station_name_map() -> dict[str, str]:
    try:
        from src.digger.history_importer import default_theory_stations

        return {s.station_id: s.name for s in default_theory_stations()}
    except Exception:  # noqa: BLE001
        return {}


def _pct(num: float | None) -> float | None:
    if num is None:
        return None
    return round(float(num) * 100.0, 1)


def _rate(good: int, bad: int) -> float | None:
    total = good + bad
    if total <= 0:
        return None
    return round(good / float(total), 4)


def _percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 1)
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(sorted_vals[lo], 1)
    frac = idx - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 1)


def _bpm_distribution(values: list[float]) -> dict[str, Any]:
    clean = sorted(float(v) for v in values if v is not None and v > 0.0)
    if not clean:
        return {
            "count": 0,
            "avg": None,
            "p25": None,
            "median": None,
            "p75": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(clean),
        "avg": round(sum(clean) / len(clean), 1),
        "p25": _percentile(clean, 25.0),
        "median": _percentile(clean, 50.0),
        "p75": _percentile(clean, 75.0),
        "min": round(clean[0], 1),
        "max": round(clean[-1], 1),
    }


def _parse_json_list(raw: Any) -> list[Any]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, TypeError):
        return []


def _extract_tokens(*texts: Any) -> set[str]:
    tokens: set[str] = set()
    for raw in texts:
        if not raw:
            continue
        norm = unicodedata.normalize("NFKC", str(raw)).lower()
        for tok in _ASCII_TOKEN_RE.findall(norm):
            clean = tok.strip("'")
            if len(clean) >= 2 and clean not in _STOPWORDS and not clean.isdigit():
                tokens.add(clean)
        for tok in _CJK_TOKEN_RE.findall(norm):
            if len(tok) >= 2:
                tokens.add(tok)
    return tokens


def _empty_report(db_path: str, days: int | None, station_names: dict[str, str]) -> dict[str, Any]:
    stations_out = [
        {
            "station_id": sid,
            "station_name": sname,
            "good_count": 0,
            "bad_count": 0,
            "complete_count": 0,
            "rated_count": 0,
            "hit_rate": None,
            "hit_rate_pct": None,
            "good_avg_bpm": None,
            "bad_avg_bpm": None,
            "bpm_diff": None,
        }
        for sid, sname in station_names.items()
    ]
    return {
        "meta": {
            "db_path": str(db_path),
            "days": days,
            "generated_at": datetime.now(UTC).isoformat(),
            "total_events": 0,
        },
        "summary": {
            "good_count": 0,
            "bad_count": 0,
            "complete_count": 0,
            "skip_count": 0,
            "rated_count": 0,
            "hit_rate": None,
            "hit_rate_pct": None,
        },
        "stations": stations_out,
        "winning_patterns": {
            "top_routes_seeds": [],
            "good_bpm_distribution": _bpm_distribution([]),
            "good_mir_layer_averages": {
                "sample_count": 0,
                "rhythm_groove": None,
                "harmony_tonality": None,
                "timbre_loudness": None,
                "scene_cult": None,
            },
        },
        "landmine_patterns": {
            "top_bad_seeds_routes": [],
            "top_bad_artists": [],
            "bad_noise_tokens": [],
        },
        "recommendations": [
            "フィードバックデータがまだありません。各局で 👍 Good / 👎 BAD を記録してから再分析してください。"
        ],
    }


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    try:
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        return {str(r["name"]) for r in rows}
    except sqlite3.Error:
        return set()


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _mir_layer_means(mir_vectors: list[list[float]]) -> dict[str, Any]:
    if not mir_vectors:
        return {
            "sample_count": 0,
            "rhythm_groove": None,
            "harmony_tonality": None,
            "timbre_loudness": None,
            "scene_cult": None,
        }
    a_vals: list[float] = []
    b_vals: list[float] = []
    c_vals: list[float] = []
    d_vals: list[float] = []
    for vec in mir_vectors:
        if len(vec) >= 4:
            a_vals.append(sum(vec[0:4]) / 4.0)
        if len(vec) >= 8:
            b_vals.append(sum(vec[4:8]) / 4.0)
        if len(vec) >= 12:
            c_vals.append(sum(vec[8:12]) / 4.0)
        if len(vec) >= 16:
            d_vals.append(sum(vec[12:16]) / 4.0)
    return {
        "sample_count": len(mir_vectors),
        "rhythm_groove": round(sum(a_vals) / len(a_vals), 3) if a_vals else None,
        "harmony_tonality": round(sum(b_vals) / len(b_vals), 3) if b_vals else None,
        "timbre_loudness": round(sum(c_vals) / len(c_vals), 3) if c_vals else None,
        "scene_cult": round(sum(d_vals) / len(d_vals), 3) if d_vals else None,
    }


def generate_feedback_report(
    db_path: str | Path = "data/radio.db",
    days: int | None = None,
) -> dict[str, Any]:
    """Analyze SQLite GOOD/BAD/COMPLETE feedback and return a structured report dict."""
    path = Path(db_path)
    station_names = _station_name_map()
    clean_days = int(days) if (days is not None and int(days) > 0) else None

    if not path.exists():
        return _empty_report(str(path), clean_days, station_names)

    conn = sqlite3.connect(path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        fb_cols = _table_columns(conn, "feedback_events")
        if not fb_cols or "event_type" not in fb_cols or "station_id" not in fb_cols:
            return _empty_report(str(path), clean_days, station_names)

        select_fb = [
            col
            for col in ("station_id", "track_id", "video_id", "artist_norm", "event_type", "created_at")
            if col in fb_cols
        ]
        sql = f"SELECT {', '.join(select_fb)} FROM feedback_events"
        params: list[Any] = []
        if clean_days is not None and "created_at" in fb_cols:
            cutoff = time.time() - clean_days * 86400.0
            sql += " WHERE created_at >= ?"
            params.append(cutoff)
        events = conn.execute(sql, params).fetchall()
        if not events:
            return _empty_report(str(path), clean_days, station_names)

        # Load tracks safely (introspect columns to stay compatible with older DBs)
        tracks_by_tid: dict[str, dict[str, Any]] = {}
        tracks_by_vid: dict[str, dict[str, Any]] = {}
        tr_cols = _table_columns(conn, "tracks")
        wanted_tr = [
            c
            for c in (
                "track_id", "canonical_key", "video_id", "artist", "title", "tags_json",
                "seed_artist", "discovery_route", "source", "channel", "channel_title",
                "deezer_bpm", "mir_vector_json",
            )
            if c in tr_cols
        ]
        if wanted_tr:
            for row in conn.execute(f"SELECT {', '.join(wanted_tr)} FROM tracks").fetchall():
                d = {k: row[k] for k in wanted_tr}
                if d.get("track_id"):
                    tracks_by_tid[str(d["track_id"])] = d
                if d.get("video_id"):
                    tracks_by_vid[str(d["video_id"])] = d

        # Load audio_features_cache safely
        audio_by_key: dict[str, dict[str, Any]] = {}
        audio_by_vid: dict[str, dict[str, Any]] = {}
        af_cols = _table_columns(conn, "audio_features_cache")
        wanted_af = [
            c
            for c in ("canonical_key", "video_id", "bpm", "mir_a1_c4_json")
            if c in af_cols
        ]
        if wanted_af:
            for row in conn.execute(f"SELECT {', '.join(wanted_af)} FROM audio_features_cache").fetchall():
                d = {k: row[k] for k in wanted_af}
                if d.get("canonical_key"):
                    audio_by_key[str(d["canonical_key"])] = d
                if d.get("video_id"):
                    audio_by_vid[str(d["video_id"])] = d
    finally:
        conn.close()

    # Aggregate metrics in a single deterministic pass
    total_good = 0
    total_bad = 0
    total_complete = 0
    total_skip = 0

    station_buckets: dict[str, dict[str, Any]] = {
        sid: {
            "station_id": sid,
            "station_name": sname,
            "good": 0,
            "bad": 0,
            "complete": 0,
            "good_bpms": [],
            "bad_bpms": [],
        }
        for sid, sname in station_names.items()
    }
    seed_stats: dict[str, dict[str, int]] = {}
    artist_stats: dict[str, dict[str, Any]] = {}
    good_bpms_all: list[float] = []
    good_mirs_all: list[list[float]] = []
    good_tokens: Counter[str] = Counter()
    bad_tokens: Counter[str] = Counter()

    for ev_row in events:
        row_keys = ev_row.keys()
        sid = str(ev_row["station_id"] or "unknown").strip()
        ev_type = str(ev_row["event_type"] or "").strip().upper()
        tid = str(ev_row["track_id"] or "").strip() if "track_id" in row_keys else ""
        vid = str(ev_row["video_id"] or "").strip() if "video_id" in row_keys else ""
        artist_norm = str(ev_row["artist_norm"] or "").strip() if "artist_norm" in row_keys else ""

        tr = tracks_by_tid.get(tid) or (tracks_by_vid.get(vid) if vid else None) or {}
        eff_vid = vid or str(tr.get("video_id") or "").strip()
        ck = str(tr.get("canonical_key") or "").strip()
        af = (audio_by_key.get(ck) if ck else None) or (audio_by_vid.get(eff_vid) if eff_vid else None) or {}

        if sid not in station_buckets:
            station_buckets[sid] = {
                "station_id": sid,
                "station_name": station_names.get(sid, sid),
                "good": 0,
                "bad": 0,
                "complete": 0,
                "good_bpms": [],
                "bad_bpms": [],
            }
        sb = station_buckets[sid]

        bpm = _safe_float(tr.get("deezer_bpm"))
        if bpm is None or bpm <= 0.0:
            bpm = _safe_float(af.get("bpm"))
        if bpm is not None and bpm <= 0.0:
            bpm = None

        mir_raw = _parse_json_list(tr.get("mir_vector_json")) or _parse_json_list(af.get("mir_a1_c4_json"))
        mir_vec = [float(x) for x in mir_raw if _safe_float(x) is not None] if mir_raw else []

        route_key = (
            str(tr.get("seed_artist") or "").strip()
            or str(tr.get("discovery_route") or "").strip()
            or str(tr.get("source") or "").strip()
            or "unknown"
        )
        artist_label = str(tr.get("artist") or artist_norm or "Unknown Artist").strip()
        artist_key = artist_label.lower()
        tags = _parse_json_list(tr.get("tags_json"))
        toks = _extract_tokens(
            tr.get("title"),
            tr.get("artist") or artist_norm,
            tr.get("channel"),
            tr.get("channel_title"),
            *[str(t) for t in tags],
        )

        if ev_type == "GOOD":
            total_good += 1
            sb["good"] += 1
            if bpm is not None:
                sb["good_bpms"].append(bpm)
                good_bpms_all.append(bpm)
            if len(mir_vec) >= 12:
                good_mirs_all.append(mir_vec)
            s_entry = seed_stats.setdefault(route_key, {"good": 0, "bad": 0})
            s_entry["good"] += 1
            a_entry = artist_stats.setdefault(artist_key, {"artist": artist_label, "good": 0, "bad": 0})
            a_entry["good"] += 1
            for tok in toks:
                good_tokens[tok] += 1
        elif ev_type == "BAD":
            total_bad += 1
            sb["bad"] += 1
            if bpm is not None:
                sb["bad_bpms"].append(bpm)
            s_entry = seed_stats.setdefault(route_key, {"good": 0, "bad": 0})
            s_entry["bad"] += 1
            a_entry = artist_stats.setdefault(artist_key, {"artist": artist_label, "good": 0, "bad": 0})
            a_entry["bad"] += 1
            for tok in toks:
                bad_tokens[tok] += 1
        elif ev_type in {"COMPLETE", "ENDED"}:
            total_complete += 1
            sb["complete"] += 1
        elif "SKIP" in ev_type:
            total_skip += 1

    # Format stations table
    stations_out: list[dict[str, Any]] = []
    for sb in station_buckets.values():
        g = int(sb["good"])
        b = int(sb["bad"])
        hr = _rate(g, b)
        g_avg = round(sum(sb["good_bpms"]) / len(sb["good_bpms"]), 1) if sb["good_bpms"] else None
        b_avg = round(sum(sb["bad_bpms"]) / len(sb["bad_bpms"]), 1) if sb["bad_bpms"] else None
        bpm_diff = round(g_avg - b_avg, 1) if (g_avg is not None and b_avg is not None) else None
        stations_out.append(
            {
                "station_id": sb["station_id"],
                "station_name": sb["station_name"],
                "good_count": g,
                "bad_count": b,
                "complete_count": int(sb["complete"]),
                "rated_count": g + b,
                "hit_rate": hr,
                "hit_rate_pct": _pct(hr),
                "good_avg_bpm": g_avg,
                "bad_avg_bpm": b_avg,
                "bpm_diff": bpm_diff,
            }
        )

    # Winning patterns (TOP 5 routes/seeds)
    top_good_seeds = [
        {
            "key": k,
            "good_count": v["good"],
            "bad_count": v["bad"],
            "hit_rate": _rate(v["good"], v["bad"]),
            "hit_rate_pct": _pct(_rate(v["good"], v["bad"])),
        }
        for k, v in seed_stats.items()
        if v["good"] > 0
    ]
    top_good_seeds.sort(key=lambda x: (x["good_count"], x["hit_rate"] or 0.0, -x["bad_count"]), reverse=True)

    # Landmine patterns (TOP 5 bad seeds/routes, TOP 5 bad artists, noise candidate tokens)
    top_bad_seeds = [
        {
            "key": k,
            "good_count": v["good"],
            "bad_count": v["bad"],
            "hit_rate": _rate(v["good"], v["bad"]),
            "hit_rate_pct": _pct(_rate(v["good"], v["bad"])),
        }
        for k, v in seed_stats.items()
        if v["bad"] > 0
    ]
    top_bad_seeds.sort(key=lambda x: (x["bad_count"], -(x["hit_rate"] or 0.0)), reverse=True)

    top_bad_artists = [
        {
            "artist": v["artist"],
            "bad_count": v["bad"],
            "good_count": v["good"],
        }
        for v in artist_stats.values()
        if v["bad"] > 0
    ]
    top_bad_artists.sort(key=lambda x: (x["bad_count"], -x["good_count"]), reverse=True)

    noise_tokens = [
        {"token": tok, "bad_count": cnt, "good_count": 0}
        for tok, cnt in bad_tokens.most_common()
        if cnt >= 2 and good_tokens.get(tok, 0) == 0
    ][:15]

    # Auto-generated Japanese tuning recommendations
    recommendations: list[str] = []
    for st in stations_out:
        if st["rated_count"] >= 5 and st["hit_rate"] is not None and st["hit_rate"] < 0.40:
            recommendations.append(
                f"【低ヒット率警告】{st['station_name']}（{st['station_id']}）のヒット率が "
                f"{st['hit_rate_pct']:.1f}%（GOOD {st['good_count']} / BAD {st['bad_count']}）です。"
                "シード刷新またはネガティブスタイル制約の追加を検討してください。"
            )
    for st in stations_out:
        if st["bpm_diff"] is not None and abs(st["bpm_diff"]) >= 12.0:
            direction = "高め" if st["bpm_diff"] < 0 else "低め"
            recommendations.append(
                f"【BPM帯補正提案】{st['station_name']}（{st['station_id']}）は GOOD 平均 {st['good_avg_bpm']} BPM に対し "
                f"BAD 平均 {st['bad_avg_bpm']} BPM（{direction}にズレあり）です。BPM 最適帯を GOOD 側へ寄せてください。"
            )
    for bad_seed in top_bad_seeds[:3]:
        if bad_seed["bad_count"] >= 2 and bad_seed["hit_rate"] is not None and bad_seed["hit_rate"] <= 0.35:
            recommendations.append(
                f"【地雷シード／ルート】「{bad_seed['key']}」は BAD {bad_seed['bad_count']} 件 / "
                f"GOOD {bad_seed['good_count']} 件（ヒット率 {bad_seed['hit_rate_pct']:.1f}%）です。除外または重み低減を推奨します。"
            )
    if noise_tokens:
        tok_list = ", ".join(item["token"] for item in noise_tokens[:8])
        recommendations.append(
            f"【ノイズ候補ワード除外提案】BAD 曲のみに 2 回以上頻出するトークン: {tok_list}。"
            "ハード除外フィルタまたはネガティブキーワードへの追加を検討してください。"
        )
    if not recommendations:
        recommendations.append("現時点で重大な低ヒット率・地雷シード・BPM 乖離は検出されていません。現在のチューニングは良好です。")

    overall_hr = _rate(total_good, total_bad)
    return {
        "meta": {
            "db_path": str(path),
            "days": clean_days,
            "generated_at": datetime.now(UTC).isoformat(),
            "total_events": len(events),
        },
        "summary": {
            "good_count": total_good,
            "bad_count": total_bad,
            "complete_count": total_complete,
            "skip_count": total_skip,
            "rated_count": total_good + total_bad,
            "hit_rate": overall_hr,
            "hit_rate_pct": _pct(overall_hr),
        },
        "stations": stations_out,
        "winning_patterns": {
            "top_routes_seeds": top_good_seeds[:5],
            "good_bpm_distribution": _bpm_distribution(good_bpms_all),
            "good_mir_layer_averages": _mir_layer_means(good_mirs_all),
        },
        "landmine_patterns": {
            "top_bad_seeds_routes": top_bad_seeds[:5],
            "top_bad_artists": top_bad_artists[:5],
            "bad_noise_tokens": noise_tokens,
        },
        "recommendations": recommendations,
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val:.1f}%" if val is not None else "-"


def _fmt_num(val: float | None, unit: str = "") -> str:
    return f"{val}{unit}" if val is not None else "-"


def format_report_markdown(report: dict[str, Any]) -> str:
    """Render a feedback report dict as readable Japanese Markdown."""
    meta = report.get("meta") or {}
    summary = report.get("summary") or {}
    stations = report.get("stations") or []
    win = report.get("winning_patterns") or {}
    lose = report.get("landmine_patterns") or {}
    recs = report.get("recommendations") or []

    period_label = f"直近 {meta['days']} 日間" if meta.get("days") else "全期間"
    lines: list[str] = [
        f"# Hidden Gem Radio フィードバック自動分析レポート（{period_label}）",
        "",
        f"- 生成日時: `{meta.get('generated_at', '')}`",
        f"- DB: `{meta.get('db_path', '')}`",
        "",
        "## 1. 全体サマリー",
        (
            f"- **GOOD:** {summary.get('good_count', 0)} 件 / **BAD:** {summary.get('bad_count', 0)} 件 / "
            f"**COMPLETE:** {summary.get('complete_count', 0)} 件"
        ),
        (
            f"- **全体ヒット率 (`GOOD / (GOOD + BAD)`):** **{_fmt_pct(summary.get('hit_rate_pct'))}**"
            f"（評価合計 {summary.get('rated_count', 0)} 件）"
        ),
        "",
        "## 2. 局別パフォーマンス",
        "| 局名 | ID | GOOD | BAD | ヒット率 | GOOD平均BPM | BAD平均BPM |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in stations:
        lines.append(
            f"| {st.get('station_name', st.get('station_id'))} | `{st.get('station_id')}` | "
            f"{st.get('good_count', 0)} | {st.get('bad_count', 0)} | {_fmt_pct(st.get('hit_rate_pct'))} | "
            f"{_fmt_num(st.get('good_avg_bpm'))} | {_fmt_num(st.get('bad_avg_bpm'))} |"
        )

    lines.extend(["", "## 3. 勝ちパターン（GOOD 傾向）"])
    top_good = win.get("top_routes_seeds") or []
    if top_good:
        lines.append("### 勝ちルート／シード TOP 5")
        for idx, item in enumerate(top_good, start=1):
            lines.append(
                f"{idx}. **{item['key']}** — GOOD {item['good_count']} / BAD {item['bad_count']} "
                f"（ヒット率 {_fmt_pct(item.get('hit_rate_pct'))}）"
            )
    else:
        lines.append("- 勝ちルート／シードのサンプルはまだありません。")

    bpm_dist = win.get("good_bpm_distribution") or {}
    if bpm_dist.get("count", 0) > 0:
        lines.append(
            f"- **GOOD BPM 分布（n={bpm_dist['count']}）:** "
            f"P25–P75 `{bpm_dist['p25']}–{bpm_dist['p75']} BPM`（中央値 `{bpm_dist['median']}` / 平均 `{bpm_dist['avg']}`）"
        )
    else:
        lines.append("- **GOOD BPM 分布:** データなし")

    mir = win.get("good_mir_layer_averages") or {}
    if mir.get("sample_count", 0) > 0:
        lines.append(
            f"- **4 レイヤー MIR 平均（n={mir['sample_count']}）:** "
            f"リズム `{_fmt_num(mir.get('rhythm_groove'))}` / "
            f"和声 `{_fmt_num(mir.get('harmony_tonality'))}` / "
            f"音色・音圧 `{_fmt_num(mir.get('timbre_loudness'))}` / "
            f"カルト・シーン `{_fmt_num(mir.get('scene_cult'))}`"
        )
    else:
        lines.append("- **4 レイヤー MIR 平均:** データなし")

    lines.extend(["", "## 4. 地雷パターン（BAD 傾向）"])
    bad_seeds = lose.get("top_bad_seeds_routes") or []
    if bad_seeds:
        lines.append("### 地雷ルート／シード TOP 5")
        for idx, item in enumerate(bad_seeds, start=1):
            lines.append(
                f"{idx}. **{item['key']}** — BAD {item['bad_count']} / GOOD {item['good_count']} "
                f"（ヒット率 {_fmt_pct(item.get('hit_rate_pct'))}）"
            )
    else:
        lines.append("- 地雷ルート／シードはまだありません。")

    bad_artists = lose.get("top_bad_artists") or []
    if bad_artists:
        lines.append("### BAD 集中アーティスト TOP 5")
        for idx, item in enumerate(bad_artists, start=1):
            lines.append(f"{idx}. **{item['artist']}** — BAD {item['bad_count']} / GOOD {item['good_count']}")

    noise_tokens = lose.get("bad_noise_tokens") or []
    if noise_tokens:
        chip_text = ", ".join(f"`{item['token']}` ({item['bad_count']})" for item in noise_tokens)
        lines.append(f"- **BAD 頻出ノイズ候補トークン（GOOD 出現 0 回）:** {chip_text}")
    else:
        lines.append("- **BAD 頻出ノイズ候補トークン:** 検出なし")

    lines.extend(["", "## 5. 自動チューニング提案"])
    for rec in recs:
        lines.append(f"- {rec}")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hidden Gem Radio feedback auto-analysis report CLI.")
    parser.add_argument("--db", default="data/radio.db", help="Path to SQLite database (default: data/radio.db)")
    parser.add_argument("--days", type=int, default=None, help="Filter feedback events to the last N days")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output structured JSON instead of Markdown")
    parser.add_argument("--out", default=None, help="Write report output to a file path")
    args = parser.parse_args(argv)

    report = generate_feedback_report(args.db, days=args.days)
    output = json.dumps(report, ensure_ascii=False, indent=2) if args.as_json else format_report_markdown(report)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
