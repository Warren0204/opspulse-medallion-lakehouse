"""Unit tests for pure-Python Bronze ingestion helpers (zero PySpark)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.ingestion.bronze_loader import (
    BRONZE_METADATA_COLUMNS,
    discover_source_files,
    extract_json_records,
    fetch_work_order_page_with_retry,
    load_json_records_from_files,
    load_work_order_pages_with_retry,
    plan_pending_files,
)
from src.ingestion.data_generator import generate_all_sources
from src.paths import get_paths
from src.utils.audit import load_watermarks, record_file_watermark, save_watermarks
from src.utils.config_loader import get_enabled_sources, load_config


def _write_stub_api_cache(paths: Path) -> None:
    api_dir = paths / "raw" / "api_cache"
    api_dir.mkdir(parents=True, exist_ok=True)
    weather_rows = [
        {"weather_date": "2025-01-01", "region_code": "NSW", "precipitation_mm": 2.4},
        {"weather_date": "2025-01-02", "region_code": "NSW", "precipitation_mm": 0.0},
    ]
    holiday_rows = [
        {
            "holiday_date": "2025-01-01",
            "region_code": "NSW",
            "holiday_name": "New Year's Day",
        }
    ]
    (api_dir / "open_meteo_2025_au.json").write_text(
        json.dumps(weather_rows, indent=2), encoding="utf-8"
    )
    (api_dir / "nager_holidays_2025_au.json").write_text(
        json.dumps(holiday_rows, indent=2), encoding="utf-8"
    )


def test_no_pyspark_or_delta_imported() -> None:
    assert "pyspark" not in sys.modules
    assert "delta" not in sys.modules


def test_config_driven_discovery_all_five_sources(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    generate_all_sources(paths, config=config, months=[1, 2])
    _write_stub_api_cache(tmp_path)

    enabled = get_enabled_sources(config)
    assert len(enabled) == 5

    discovered_counts = {
        name: len(discover_source_files(paths, cfg)) for name, cfg in enabled.items()
    }
    assert discovered_counts["open_meteo_weather"] == 1
    assert discovered_counts["nager_au_holidays"] == 1
    assert discovered_counts["erp_job_invoices"] == 2
    assert discovered_counts["field_work_orders_api"] > 0
    assert discovered_counts["subcontractor_timesheets"] == 2


def test_extract_and_load_json_records_handles_flat_and_wrapped(tmp_path: Path) -> None:
    assert len(extract_json_records([{"a": 1}, {"a": 2}])) == 2
    assert len(extract_json_records({"records": [{"a": 1}]})) == 1
    assert len(extract_json_records({"data": [{"a": 1}, {"a": 2}]})) == 2
    assert extract_json_records({"single": True}) == [{"single": True}]

    with pytest.raises(ValueError, match="Unsupported JSON payload"):
        extract_json_records("invalid")

    wrapped_file = tmp_path / "raw" / "api_cache" / "wrapped.json"
    wrapped_file.parent.mkdir(parents=True, exist_ok=True)
    wrapped_file.write_text(
        json.dumps({"meta": "ok", "records": [{"id": 1}, {"id": 2}]}),
        encoding="utf-8",
    )
    records, counts = load_json_records_from_files(
        pending_files=[(wrapped_file, "api_cache/wrapped.json", "f" * 64)],
        run_id="bronze_json_test",
        ingested_at_utc="2025-01-01T00:00:00Z",
        source_name="open_meteo_weather",
    )
    assert counts == {"api_cache/wrapped.json": 2}
    assert len(records) == 2
    for row in records:
        for meta_col in BRONZE_METADATA_COLUMNS:
            assert meta_col in row
        assert row["_source_system"] == "open_meteo_weather"


def test_watermark_skip_and_changed_file_reingestion(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    generate_all_sources(paths, config=config, months=[1, 2])
    ts_cfg = config["sources"]["subcontractor_timesheets"]
    wm = load_watermarks(paths.watermarks_file)

    pending1, skipped1 = plan_pending_files(paths, "subcontractor_timesheets", ts_cfg, wm)
    assert len(pending1) == 2
    assert skipped1 == []

    for _, rel_path, file_sha in pending1:
        record_file_watermark(
            watermarks=wm,
            source_name="subcontractor_timesheets",
            relative_path=rel_path,
            file_sha256=file_sha,
            row_count=422,
            run_id="bronze_pass_1",
        )
    save_watermarks(paths.watermarks_file, wm)

    reloaded_wm = load_watermarks(paths.watermarks_file)
    pending2, skipped2 = plan_pending_files(
        paths, "subcontractor_timesheets", ts_cfg, reloaded_wm
    )
    assert pending2 == []
    assert len(skipped2) == 2

    # Mutate Month 2 CSV to verify SHA-256 change triggers re-ingestion of only that file.
    mutated_file = pending1[1][0]
    with mutated_file.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    pending3, skipped3 = plan_pending_files(
        paths, "subcontractor_timesheets", ts_cfg, reloaded_wm
    )
    assert len(pending3) == 1
    assert pending3[0][0] == mutated_file
    assert len(skipped3) == 1


def test_full_year_http_429_retries_and_recoveries(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    manifest = generate_all_sources(paths, config=config)
    wo_cfg = config["sources"]["field_work_orders_api"]
    wm = load_watermarks(paths.watermarks_file)

    pending, _ = plan_pending_files(paths, "field_work_orders_api", wo_cfg, wm)
    sleep_delays: list[float] = []

    bundle = load_work_order_pages_with_retry(
        pending_files=pending,
        max_retries=config["mock_api"]["max_retries"],
        base_backoff_sec=0.05,
        sleep_fn=sleep_delays.append,
        run_id="bronze_wo_test",
        source_name="field_work_orders_api",
    )

    assert bundle["http_429_retries"] == 14
    assert bundle["http_429_recoveries"] == 14
    assert len(bundle["flagged_pages"]) == 14
    assert len(sleep_delays) == 14
    assert all(delay == pytest.approx(0.05) for delay in sleep_delays)
    assert len(bundle["records"]) == manifest["source_counts"]["field_work_orders_api"]


def test_http_429_exponential_backoff_and_exhaustion(tmp_path: Path) -> None:
    page = tmp_path / "page_005.json"
    page.write_text(
        json.dumps(
            {
                "simulate_http_429": True,
                "records": [{"work_order_id": "WO-1", "completed_date": None}],
            }
        ),
        encoding="utf-8",
    )

    delays: list[float] = []
    res = fetch_work_order_page_with_retry(
        page_path=page,
        max_retries=5,
        base_backoff_sec=0.1,
        simulated_failures_when_flagged=3,
        sleep_fn=delays.append,
    )
    assert res["http_429_retries"] == 3
    assert res["http_429_recoveries"] == 1
    assert delays == pytest.approx([0.1, 0.2, 0.4])

    with pytest.raises(RuntimeError, match="exhausted max_retries=2"):
        fetch_work_order_page_with_retry(
            page_path=page,
            max_retries=2,
            base_backoff_sec=0.0,
            simulated_failures_when_flagged=3,
        )
