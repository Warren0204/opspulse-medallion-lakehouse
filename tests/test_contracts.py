"""Unit tests for Pandera contracts, drift normalization, and DLQ splitting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.data_generator import generate_all_sources
from src.paths import LakehousePaths, get_paths
from src.quality.contracts import (
    BRONZE_SYSTEM_COLUMNS,
    QUARANTINE_COLUMNS,
    load_valid_project_ids,
    normalize_timesheets_schema_drift,
    validate_and_split_dataframe,
)
from src.utils.config_loader import load_config


def _read_csv_as_bronze_df(paths: LakehousePaths, source_subdir: str, pattern: str, source_name: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(paths.raw_source_dir(source_subdir).glob(pattern)):
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        rel_path = csv_path.relative_to(paths.raw).as_posix()
        df["_ingest_run_id"] = "bronze_test_001"
        df["_ingested_at_utc"] = "2025-12-31T23:59:59Z"
        df["_source_file"] = rel_path
        df["_file_sha256"] = "a" * 64
        df["_source_system"] = source_name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _read_work_orders_as_bronze_df(paths: LakehousePaths) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    wo_dir = paths.raw_source_dir("field_work_orders_api")
    for json_path in sorted(wo_dir.glob("**/page_*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        rel_path = json_path.relative_to(paths.raw).as_posix()
        for rec in payload["records"]:
            enriched = dict(rec)
            enriched["_ingest_run_id"] = "bronze_test_001"
            enriched["_ingested_at_utc"] = "2025-12-31T23:59:59Z"
            enriched["_source_file"] = rel_path
            enriched["_file_sha256"] = "b" * 64
            enriched["_source_system"] = "field_work_orders_api"
            rows.append(enriched)
    return pd.DataFrame(rows)


def test_no_pyspark_or_delta_imported() -> None:
    assert "pyspark" not in sys.modules
    assert "delta" not in sys.modules


def test_timesheets_schema_drift_normalization_and_all_null_field_notes() -> None:
    raw = pd.DataFrame(
        [
            {
                "timesheet_id": "TS-1",
                "work_order_id": "WO-1",
                "project_id": "PRJ-1001",
                "crew_id": "CRW-01",
                "region_code": "NSW",
                "work_date": "2025-01-10",
                "hours_worked": "8.0",
                "logged_hrs": "",
                "overtime_hours": "0.0",
                "batch_month": "2025-01",
                "submitted_at_utc": "2025-01-10T18:30:00Z",
                "field_notes": "",
            },
            {
                "timesheet_id": "TS-2",
                "work_order_id": "WO-2",
                "project_id": "PRJ-1001",
                "crew_id": "CRW-01",
                "region_code": "NSW",
                "work_date": "2025-02-10",
                "hours_worked": "",
                "logged_hrs": "9.5",
                "overtime_hours": "1.5",
                "batch_month": "2025-02",
                "submitted_at_utc": "2025-02-10T18:30:00Z",
                "field_notes": "Wet ground prep",
            },
        ]
    )

    normalized = normalize_timesheets_schema_drift(raw)
    assert "logged_hrs" not in normalized.columns
    assert "hours_worked" in normalized.columns
    assert "field_notes" in normalized.columns
    assert normalized["hours_worked"].tolist() == [8.0, 9.5]
    assert normalized["overtime_hours"].tolist() == [0.0, 1.5]
    assert normalized["field_notes"].iloc[0] is None
    assert normalized["field_notes"].iloc[1] == "Wet ground prep"

    # All-null field_notes must pass Pandera nullable validation without error.
    all_null_notes = raw.copy()
    all_null_notes["field_notes"] = ""
    valid_df, quarantined_df, _ = validate_and_split_dataframe(
        source_name="subcontractor_timesheets",
        df=all_null_notes,
        run_id="silver_test_notes",
        valid_project_ids={"PRJ-1001"},
        valid_work_order_ids={"WO-1", "WO-2"},
    )
    assert len(valid_df) == 2
    assert quarantined_df.empty


def test_lazy_multi_error_capture_single_quarantine_row() -> None:
    df = pd.DataFrame(
        [
            {
                "invoice_id": "INV-BAD-1",
                "project_id": "PRJ-9991",
                "region_code": "NSW",
                "invoice_date": "2025-01-15",
                "due_date": "2025-02-14",
                "batch_month": "2025-01",
                "subtotal_aud": "-100.0",
                "gst_flag": "INVALID",
                "gst_aud": "-10.0",
                "total_aud": "-110.0",
                "invoice_status": "ISSUED",
                "updated_at_utc": "2025-01-15T10:00:00Z",
                "_ingest_run_id": "bronze_1",
                "_ingested_at_utc": "2025-01-16T00:00:00Z",
                "_source_file": "erp_job_invoices/invoices_2025_01.csv",
                "_file_sha256": "c" * 64,
                "_source_system": "erp_job_invoices",
            }
        ]
    )

    valid_df, quarantined_df, summary = validate_and_split_dataframe(
        source_name="erp_job_invoices",
        df=df,
        run_id="silver_lazy_test",
        valid_project_ids={"PRJ-1001"},
    )
    assert valid_df.empty
    assert len(quarantined_df) == 1
    assert summary["rows_quarantined"] == 1
    assert tuple(quarantined_df.columns) == QUARANTINE_COLUMNS

    checks = json.loads(quarantined_df.iloc[0]["_failed_checks"])
    assert "project_id:orphan_project_id" in checks
    assert "subtotal_aud:positive_subtotal_aud" in checks
    assert "gst_aud:non_negative_gst_aud" in checks
    assert "total_aud:positive_total_aud" in checks
    assert any("gst_flag" in item for item in checks)
    assert quarantined_df.iloc[0]["financial_impact_aud"] == pytest.approx(-110.0)

    payload = json.loads(quarantined_df.iloc[0]["_raw_payload_json"])
    for meta_col in BRONZE_SYSTEM_COLUMNS:
        assert meta_col not in payload


def test_full_year_defects_and_late_june_preservation(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    manifest = generate_all_sources(paths, config=config)
    defects = manifest["planted_defects"]
    valid_project_ids = load_valid_project_ids(paths)
    assert len(valid_project_ids) == 24

    # 1. Invoices: 24 orphans + 12 null PK + 12 negative subtotal = 48 quarantined
    inv_df = _read_csv_as_bronze_df(paths, "erp_job_invoices", "invoices_*.csv", "erp_job_invoices")
    inv_valid, inv_q, inv_summary = validate_and_split_dataframe(
        source_name="erp_job_invoices",
        df=inv_df,
        run_id="silver_full_test",
        config=config,
        valid_project_ids=valid_project_ids,
    )
    assert len(inv_q) == 48
    assert inv_summary["rows_quarantined"] == 48
    assert inv_valid["gst_flag"].dtype == bool

    orphan_q = inv_q[inv_q["_failed_checks"].str.contains("orphan_project_id")]
    assert len(orphan_q) == defects["4_orphan_foreign_keys"]["orphan_invoice_count"] == 24
    assert orphan_q["financial_impact_aud"].sum() == pytest.approx(
        defects["4_orphan_foreign_keys"]["orphan_financial_impact_aud"], abs=0.01
    )

    # 2. Work orders: 18 invalid PENDING_X statuses quarantined
    wo_df = _read_work_orders_as_bronze_df(paths)
    wo_valid, wo_q, _ = validate_and_split_dataframe(
        source_name="field_work_orders_api",
        df=wo_df,
        run_id="silver_full_test",
        config=config,
        valid_project_ids=valid_project_ids,
    )
    assert len(wo_q) == defects["5_domain_null_status_corruption"]["invalid_status_count"] == 18
    valid_wo_ids = set(wo_valid["work_order_id"].tolist())

    # 3. Timesheets: validated against valid Silver work_order_ids (0 extra orphans)
    ts_df = _read_csv_as_bronze_df(
        paths, "subcontractor_timesheets", "timesheets_*.csv", "subcontractor_timesheets"
    )
    ts_valid, ts_q, _ = validate_and_split_dataframe(
        source_name="subcontractor_timesheets",
        df=ts_df,
        run_id="silver_full_test",
        config=config,
        valid_project_ids=valid_project_ids,
        valid_work_order_ids=valid_wo_ids,
    )
    assert len(ts_q) == 24
    assert not ts_q["_failed_checks"].str.contains("orphan_work_order_id").any()
    assert "logged_hrs" not in ts_valid.columns
    assert ts_valid["hours_worked"].isna().sum() == 0

    late_june_ids = set(
        defects["6_scd2_rate_hike_and_late_june"]["late_june_timesheet_ids"]
    )
    preserved_late = ts_valid[ts_valid["timesheet_id"].isin(late_june_ids)]
    assert len(preserved_late) == 15
    assert (preserved_late["batch_month"] == "2025-07").all()
    assert preserved_late["work_date"].str.startswith("2025-06-").all()

    # 4. Clean weather and holidays produce empty quarantine frames
    weather_df = pd.DataFrame(
        [
            {
                "weather_date": "2025-01-01",
                "region_code": "NSW",
                "city": "Sydney",
                "state_iso": "AU-NSW",
                "precipitation_mm": 1.2,
                "wind_speed_max_kmh": 24.5,
                "temp_max_c": 27.8,
                "ingested_at_utc": "2025-12-31T00:00:00Z",
                "source_mode": "live",
            }
        ]
    )
    w_valid, w_q, _ = validate_and_split_dataframe(
        source_name="open_meteo_weather", df=weather_df, run_id="silver_full_test", config=config
    )
    assert len(w_valid) == 1
    assert w_q.empty

    holiday_df = pd.DataFrame(
        [
            {
                "holiday_date": "2025-01-01",
                "region_code": "NSW",
                "state_iso": "AU-NSW",
                "holiday_name": "New Year's Day",
                "is_national": True,
                "holiday_types": "Public",
                "ingested_at_utc": "2025-12-31T00:00:00Z",
                "source_mode": "live",
            }
        ]
    )
    h_valid, h_q, _ = validate_and_split_dataframe(
        source_name="nager_au_holidays", df=holiday_df, run_id="silver_full_test", config=config
    )
    assert len(h_valid) == 1
    assert h_valid["is_national"].dtype == bool
    assert h_q.empty


def test_quarantine_id_stable_across_bronze_metadata_rebuilds() -> None:
    base_row = {
        "invoice_id": "",
        "project_id": "PRJ-1001",
        "region_code": "NSW",
        "invoice_date": "2025-01-10",
        "due_date": "2025-02-09",
        "batch_month": "2025-01",
        "subtotal_aud": "500.0",
        "gst_flag": "Y",
        "gst_aud": "50.0",
        "total_aud": "550.0",
        "invoice_status": "ISSUED",
        "updated_at_utc": "2025-01-10T10:00:00Z",
        "_source_file": "erp_job_invoices/invoices_2025_01.csv",
        "_source_system": "erp_job_invoices",
    }
    df1 = pd.DataFrame(
        [
            {
                **base_row,
                "_ingest_run_id": "bronze_run_1",
                "_ingested_at_utc": "2025-01-10T12:00:00Z",
                "_file_sha256": "1" * 64,
            }
        ]
    )
    df2 = pd.DataFrame(
        [
            {
                **base_row,
                "_ingest_run_id": "bronze_run_2",
                "_ingested_at_utc": "2025-01-11T12:00:00Z",
                "_file_sha256": "2" * 64,
            }
        ]
    )

    _, q1, _ = validate_and_split_dataframe(
        source_name="erp_job_invoices",
        df=df1,
        run_id="silver_run_1",
        valid_project_ids={"PRJ-1001"},
    )
    _, q2, _ = validate_and_split_dataframe(
        source_name="erp_job_invoices",
        df=df2,
        run_id="silver_run_2",
        valid_project_ids={"PRJ-1001"},
    )
    assert q1.iloc[0]["_quarantine_record_id"] == q2.iloc[0]["_quarantine_record_id"]
    assert q1.iloc[0]["_raw_payload_json"] == q2.iloc[0]["_raw_payload_json"]


def test_load_valid_project_ids_missing_file_raises(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    with pytest.raises(FileNotFoundError):
        load_valid_project_ids(paths)


def test_all_null_completed_date_in_work_orders_passes() -> None:
    df = pd.DataFrame(
        [
            {
                "work_order_id": "WO-1",
                "project_id": "PRJ-1001",
                "crew_id": "CRW-01",
                "region_code": "NSW",
                "scheduled_date": "2025-01-10",
                "completed_date": None,
                "work_status": "SCHEDULED",
                "estimated_cost_aud": 5000.0,
                "actual_cost_aud": 4900.0,
                "weather_delay_flag": False,
                "updated_at_utc": "2025-01-10T17:00:00Z",
                "batch_month": "2025-01",
            }
        ]
    )
    valid_df, q_df, _ = validate_and_split_dataframe(
        source_name="field_work_orders_api",
        df=df,
        run_id="silver_test_wo_null",
        valid_project_ids={"PRJ-1001"},
    )
    assert len(valid_df) == 1
    assert q_df.empty
