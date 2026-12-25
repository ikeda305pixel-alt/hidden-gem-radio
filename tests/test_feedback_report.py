"""Regression tests for feedback auto-analysis report engine, CLI, API, and UI modal."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from src.analytics.feedback_report import (
    format_report_markdown,
    generate_feedback_report,
)
from src.analytics.feedback_report import (
    main as report_cli_main,
)
from src.db import RadioDatabase
from src.models import TrackEntity
from src.radio_server import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_INDEX_PATH = PROJECT_ROOT / "web" / "index.html"


def test_feedback_report_empty_and_missing_db(tmp_path: Path) -> None:
    # Missing DB file returns safe empty report
    missing = generate_feedback_report(tmp_path / "does_not_exist.db")
    assert missing["meta"]["total_events"] == 0
    assert missing["summary"]["good_count"] == 0
    assert missing["summary"]["bad_count"] == 0
    assert missing["summary"]["hit_rate"] is None
    assert len(missing["stations"]) == 11
    assert missing["recommendations"]
    md_missing = format_report_markdown(missing)
    assert "全体サマリー" in md_missing
    assert "まだありません" in md_missing

    # Empty initialized DB returns safe empty report
    db_path = tmp_path / "empty.db"
    RadioDatabase(db_path)
    empty = generate_feedback_report(db_path)
    assert empty["meta"]["total_events"] == 0
    assert empty["summary"]["hit_rate"] is None
    assert empty["winning_patterns"]["good_bpm_distribution"]["count"] == 0
    assert empty["landmine_patterns"]["bad_noise_tokens"] == []
    assert report_cli_main(["--db", str(db_path)]) == 0


def test_feedback_report_metrics_patterns_noise_tokens_days_filter_and_cli(tmp_path: Path) -> None:
    db_path = tmp_path / "analytics.db"
    db = RadioDatabase(db_path)
    now = time.time()

    # Winning tracks on fast_furious_drive (100-104 BPM, strong MIR)
    good_mir = [0.35, 0.90, 0.92, 0.88, 0.50, 0.52, 0.54, 0.48, 0.58, 0.25, 0.88, 0.70, 0.75, 0.82, 0.90, 0.68]
    for i, bpm in enumerate((98.0, 100.0, 102.0, 104.0)):
        tr = TrackEntity.build(
            artist=f"Street Winner {i}",
            title=f"Night Groove {i}",
            video_id=f"GOOD_FF_{i}",
            seed_artist="Teriyaki Boyz",
            discovery_route="Teriyaki Boyz 関連",
            deezer_bpm=bpm,
            mir_vector=good_mir,
        )
        db.upsert_track("fast_furious_drive", tr)
        db.record_feedback("fast_furious_drive", tr, "GOOD", 1.0, 180.0, 190.0)

    # Complete event (not counted in GOOD/BAD hit rate denominator)
    tr_comp = TrackEntity.build(artist="Comp Artist", title="Full Listen", video_id="COMP_01", seed_artist="Grits")
    db.upsert_track("fast_furious_drive", tr_comp)
    db.record_feedback("fast_furious_drive", tr_comp, "COMPLETE", 0.7, 180.0, 190.0)

    # Low hit-rate station: edm_dance_party (1 GOOD @ 122 BPM, 5 BAD @ 138 BPM with repeated noise tokens)
    tr_edm_good = TrackEntity.build(
        artist="Chris Lake",
        title="Club Groove",
        video_id="GOOD_EDM_0",
        seed_artist="Justice",
        deezer_bpm=122.0,
        mir_vector=good_mir,
    )
    db.upsert_track("edm_dance_party", tr_edm_good)
    db.record_feedback("edm_dance_party", tr_edm_good, "GOOD", 1.0, 180.0, 190.0)

    for i in range(5):
        tr_bad = TrackEntity.build(
            artist="Cardio DJ",
            title=f"Cardio Workout Mix {i}",
            video_id=f"BAD_EDM_{i}",
            seed_artist="BadSeedEDM",
            deezer_bpm=138.0,
        )
        db.upsert_track("edm_dance_party", tr_bad)
        db.record_feedback("edm_dance_party", tr_bad, "BAD", 0.0, 12.0, 190.0)

    # Push 1 BAD event 30 days into the past to verify --days=7 filter
    with db._connect() as conn:
        conn.execute(
            "UPDATE feedback_events SET created_at = ? WHERE video_id = 'BAD_EDM_0'",
            (now - 30 * 86400.0,),
        )

    report = generate_feedback_report(db_path)
    assert report["summary"]["good_count"] == 5
    assert report["summary"]["bad_count"] == 5
    assert report["summary"]["complete_count"] == 1
    assert report["summary"]["hit_rate"] == 0.5
    assert report["summary"]["hit_rate_pct"] == 50.0

    by_sid = {s["station_id"]: s for s in report["stations"]}
    ff = by_sid["fast_furious_drive"]
    assert ff["good_count"] == 4
    assert ff["bad_count"] == 0
    assert ff["hit_rate"] == 1.0
    assert ff["good_avg_bpm"] == 101.0

    edm = by_sid["edm_dance_party"]
    assert edm["good_count"] == 1
    assert edm["bad_count"] == 5
    assert edm["hit_rate_pct"] == 16.7
    assert edm["good_avg_bpm"] == 122.0
    assert edm["bad_avg_bpm"] == 138.0
    assert edm["bpm_diff"] == -16.0

    # Winning patterns
    win = report["winning_patterns"]
    assert win["top_routes_seeds"][0]["key"] == "Teriyaki Boyz"
    assert win["good_bpm_distribution"]["count"] == 5
    assert win["good_bpm_distribution"]["p25"] is not None
    assert win["good_bpm_distribution"]["p75"] is not None
    assert win["good_mir_layer_averages"]["sample_count"] == 5
    assert win["good_mir_layer_averages"]["rhythm_groove"] > 0.7

    # Landmine patterns & BAD-only noise tokens
    lose = report["landmine_patterns"]
    assert lose["top_bad_seeds_routes"][0]["key"] == "BadSeedEDM"
    assert lose["top_bad_artists"][0]["artist"] == "Cardio DJ"
    noise_toks = {item["token"] for item in lose["bad_noise_tokens"]}
    assert "cardio" in noise_toks
    assert "workout" in noise_toks
    assert "groove" not in noise_toks

    # Recommendations cover low hit rate, BPM gap, landmine seed, and noise tokens
    recs_joined = "\n".join(report["recommendations"])
    assert "低ヒット率警告" in recs_joined
    assert "BPM帯補正提案" in recs_joined
    assert "地雷シード" in recs_joined
    assert "ノイズ候補ワード" in recs_joined

    # days=7 excludes the 30-day-old BAD event
    recent = generate_feedback_report(db_path, days=7)
    assert recent["summary"]["bad_count"] == 4
    assert recent["summary"]["good_count"] == 5

    # CLI JSON & --out
    out_json = tmp_path / "report.json"
    assert report_cli_main(["--db", str(db_path), "--days", "7", "--json", "--out", str(out_json)]) == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["summary"]["bad_count"] == 4


def test_feedback_report_api_and_web_ui_modal(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "radio.db",
        stations_path=PROJECT_ROOT / "config" / "stations.yaml",
        model_dir=tmp_path / "models",
        auto_dig=False,
        auto_prefetch=False,
    )
    db: RadioDatabase = app.state.runtime.db
    tr = TrackEntity.build(artist="Good Artist", title="Hook Song", video_id="API_GOOD_1", seed_artist="Vaundy")
    db.upsert_track("jpop_citypop_groove", tr)
    db.record_feedback("jpop_citypop_groove", tr, "GOOD", 1.0, 180.0, 190.0)

    client = TestClient(app)
    resp = client.get("/api/analytics/feedback-report")
    assert resp.status_code == 200
    body = resp.json()
    assert "report" in body and "markdown" in body
    assert body["report"]["summary"]["good_count"] == 1
    assert "全体サマリー" in body["markdown"]

    resp_7d = client.get("/api/analytics/feedback-report", params={"days": 7})
    assert resp_7d.status_code == 200
    assert resp_7d.json()["report"]["meta"]["days"] == 7

    html = WEB_INDEX_PATH.read_text(encoding="utf-8")
    assert 'id="btnFeedbackReport"' in html
    assert 'id="feedbackReportModal"' in html
    assert 'id="btnCopyFeedbackReport"' in html
    assert "grid-template-columns: repeat(4, minmax(0, 1fr));" in html
