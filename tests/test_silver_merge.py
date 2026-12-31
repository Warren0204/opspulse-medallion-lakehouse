"""Unit tests for pure-Python Silver deduplication and merge preparation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.data_generator import generate_all_sources
from src.paths import SILVER_QUARANTINE_TABLE, get_paths
from src.quality.contracts import QUARANTINE_COLUMNS, load_valid_project_ids
from src.transformations.silver_merge import (
    build_merge_condition,
    deduplicate_records,
    prepare_silver_batch,
    resolve_watermark_column,
    sanitize_dataframe_records,
)
from src.utils.audit import (
    AUDIT_RECORD_FIELDS,
    SILVER_AUDIT_FIELDS,
    build_audit_record,
    build_silver_audit_record,
    serialize_audit_records,
)
from src.utils.config_loader import load_config


def _read_invoices_bronze(paths) -> pd.DataFrame:
    frames = []
    for csv_path in sorted(paths.raw_source_dir("erp_job_invoices").glob("invoices_*.csv")):
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        df["_ingest_run_id"] = "bronze_001"
        df["_ingested_at_utc"] = "2025-12-31T23:59:59Z"
        df["_source_file"] = csv_path.relative_to(paths.raw).as_posix()
        df["_file_sha256"] = "a" * 64
        df["_source_system"] = "erp_job_invoices"
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _read_work_orders_bronze(paths) -> pd.DataFrame:
    rows = []
    for json_path in sorted(paths.raw_source_dir("field_work_orders_api").glob("**/page_*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        rel_path = json_path.relative_to(paths.raw).as_posix()
        for rec in payload["records"]:
            enriched = dict(rec)
            enriched["_ingest_run_id"] = "bronze_001"
            enriched["_ingested_at_utc"] = "2025-12-31T23:59:59Z"
            enriched["_source_file"] = rel_path
            enriched["_file_sha256"] = "b" * 64
            enriched["_source_system"] = "field_work_orders_api"
            rows.append(enriched)
    return pd.DataFrame(rows)


def test_no_pyspark_or_delta_imported() -> None:
    assert "pyspark" not in sys.modules
    assert "delta" not in sys.modules


def test_silver_quarantine_path_property(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=False)
    assert paths.silver_quarantine_table == paths.delta_silver / SILVER_QUARANTINE_TABLE
    assert paths.silver_quarantine_table.name == "silver_quarantine"


def test_resolve_watermark_column_and_merge_condition() -> None:
    assert resolve_watermark_column(["invoice_id", "updated_at_utc"], "updated_at") == "updated_at_utc"
    assert resolve_watermark_column(["timesheet_id", "submitted_at_utc"], "updated_at") == "submitted_at_utc"
    assert resolve_watermark_column(["id", "_ingested_at_utc"], "updated_at") == "_ingested_at_utc"
    assert resolve_watermark_column(["id"], None) is None

    assert (
        build_merge_condition(["weather_date", "region_code"])
        == "target.weather_date = source.weather_date AND target.region_code = source.region_code"
    )


def test_deduplicate_cross_batch_invoices_and_api_overlaps(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    manifest = generate_all_sources(paths, config=config)
    defects = manifest["planted_defects"]
    valid_project_ids = load_valid_project_ids(paths)

    inv_df = _read_invoices_bronze(paths)
    inv_batch = prepare_silver_batch(
        source_name="erp_job_invoices",
        bronze_df=inv_df,
        run_id="silver_pass_1",
        config=config,
        valid_project_ids=valid_project_ids,
    )
    assert inv_batch["rows_quarantined"] == 48
    assert inv_batch["rows_deduplicated"] == defects["3_cross_batch_duplicates"]["total_duplicates"] == 55
    assert inv_batch["valid_df"]["invoice_id"].nunique() == len(inv_batch["valid_df"])
    assert inv_batch["rows_merged"] == len(inv_batch["valid_df"])

    # Late PAID status update must beat earlier ISSUED/APPROVED row for same invoice_id.
    dup_counts = inv_df.groupby("invoice_id").size()
    dup_ids = set(dup_counts[dup_counts > 1].index)
    late_paid_ids = set(
        inv_df[(inv_df["invoice_id"].isin(dup_ids)) & (inv_df["invoice_status"] == "PAID")]["invoice_id"]
    )
    deduped_paid_lookup = inv_batch["valid_df"].set_index("invoice_id")["invoice_status"].to_dict()
    for inv_id in late_paid_ids:
        assert deduped_paid_lookup[inv_id] == "PAID"

    # API 7-day overlap dedup keeps late COMPLETED updates.
    wo_df = _read_work_orders_bronze(paths)
    wo_batch = prepare_silver_batch(
        source_name="field_work_orders_api",
        bronze_df=wo_df,
        run_id="silver_pass_1",
        config=config,
        valid_project_ids=valid_project_ids,
    )
    assert wo_batch["rows_quarantined"] == 18
    assert wo_batch["rows_deduplicated"] == defects["2_api_429_and_overlap"]["overlap_rows_emitted"]
    assert wo_batch["valid_df"]["work_order_id"].nunique() == len(wo_batch["valid_df"])

    late_completed_ids = set(
        wo_df[wo_df["updated_at_utc"].str.endswith("T16:45:00Z")]["work_order_id"]
    )
    assert len(late_completed_ids) == defects["2_api_429_and_overlap"]["late_status_updates"]
    wo_status_lookup = wo_batch["valid_df"].set_index("work_order_id")["work_status"].to_dict()
    for wo_id in late_completed_ids:
        assert wo_status_lookup[wo_id] == "COMPLETED"


def test_repeat_batch_preparation_idempotent_and_quarantine_payload(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    generate_all_sources(paths, config=config, months=[1, 2])
    valid_project_ids = load_valid_project_ids(paths)
    inv_df = _read_invoices_bronze(paths)

    pass1 = prepare_silver_batch(
        source_name="erp_job_invoices",
        bronze_df=inv_df,
        run_id="silver_run_1",
        config=config,
        valid_project_ids=valid_project_ids,
    )
    pass2 = prepare_silver_batch(
        source_name="erp_job_invoices",
        bronze_df=inv_df,
        run_id="silver_run_2",
        config=config,
        valid_project_ids=valid_project_ids,
    )

    assert set(pass1["valid_df"]["invoice_id"]) == set(pass2["valid_df"]["invoice_id"])
    assert pass1["valid_df"]["invoice_id"].duplicated().sum() == 0
    assert tuple(pass1["quarantined_df"].columns) == QUARANTINE_COLUMNS
    assert set(pass1["quarantined_df"]["_quarantine_record_id"]) == set(
        pass2["quarantined_df"]["_quarantine_record_id"]
    )

    # Empty quarantine batch for clean source
    clean_weather = pd.DataFrame(
        [
            {
                "weather_date": "2025-01-01",
                "region_code": "NSW",
                "city": "Sydney",
                "state_iso": "AU-NSW",
                "precipitation_mm": 0.0,
                "wind_speed_max_kmh": 15.0,
                "temp_max_c": 26.0,
                "ingested_at_utc": "2025-01-01T00:00:00Z",
                "source_mode": "live",
            }
        ]
    )
    w_batch = prepare_silver_batch(
        source_name="open_meteo_weather",
        bronze_df=clean_weather,
        run_id="silver_run_1",
        config=config,
    )
    assert w_batch["rows_quarantined"] == 0
    assert w_batch["quarantined_df"].empty


def test_deduplicate_records_deterministic_tie_breaker() -> None:
    df = pd.DataFrame(
        [
            {"id": "A", "updated_at_utc": "2025-01-01T10:00:00Z", "val": 1},
            {"id": "A", "updated_at_utc": "2025-01-02T10:00:00Z", "val": 2},
            {"id": "B", "updated_at_utc": "2025-01-01T10:00:00Z", "val": 3},
        ]
    )
    deduped, removed = deduplicate_records(df, ["id"], watermark_column="updated_at")
    assert removed == 1
    assert deduped.set_index("id")["val"].to_dict() == {"A": 2, "B": 3}


def test_sanitize_dataframe_records_converts_numpy_and_na_to_python() -> None:
    df = pd.DataFrame(
        [
            {
                "int_col": np.int64(7),
                "float_col": np.float64(3.5),
                "nan_col": np.nan,
                "na_col": pd.NA,
                "nat_col": pd.NaT,
                "bool_col": np.bool_(True),
                "str_col": "ok",
            }
        ]
    )
    records = sanitize_dataframe_records(
        df, column_order=["int_col", "float_col", "nan_col", "na_col", "nat_col", "bool_col", "str_col", "missing_col"]
    )
    assert len(records) == 1
    rec = records[0]
    assert type(rec["int_col"]) is int and rec["int_col"] == 7
    assert type(rec["float_col"]) is float and rec["float_col"] == 3.5
    assert rec["nan_col"] is None
    assert rec["na_col"] is None
    assert rec["nat_col"] is None
    assert type(rec["bool_col"]) is bool and rec["bool_col"] is True
    assert rec["str_col"] == "ok"
    assert rec["missing_col"] is None


def test_silver_and_bronze_audit_record_compatibility() -> None:
    bronze = build_audit_record(
        run_id="bronze_1",
        source_name="erp_job_invoices",
        status="SUCCESS",
        files_processed=12,
        files_skipped=0,
        rows_ingested=2987,
    )
    silver = build_silver_audit_record(
        run_id="silver_1",
        source_name="erp_job_invoices",
        status="SUCCESS",
        rows_read=2987,
        rows_deduplicated=55,
        rows_valid=2939,
        rows_quarantined=48,
        rows_merged=2884,
    )
    assert tuple(bronze.keys()) == AUDIT_RECORD_FIELDS
    assert silver["stage"] == "silver"
    assert silver["rows_ingested"] == 2884
    for field in SILVER_AUDIT_FIELDS:
        assert field in silver
        assert field not in bronze

    serialized_bronze = serialize_audit_records([bronze])
    assert tuple(serialized_bronze[0].keys()) == AUDIT_RECORD_FIELDS
    serialized_both = serialize_audit_records([bronze, silver])
    assert "rows_merged" not in serialized_both[0]
    assert serialized_both[1]["rows_merged"] == 2884
