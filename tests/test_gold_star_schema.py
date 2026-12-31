"""Zero-PySpark unit tests for Gold Star Schema, SCD2 joins, and Parquet export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.data_generator import generate_all_sources
from src.paths import get_paths
from src.quality.contracts import load_valid_project_ids
from src.transformations.gold_star_schema import (
    ADDITIVE_CURRENCY_COLUMNS,
    DIM_CREW_SCD2_COLUMNS,
    DIM_DATE_COLUMNS,
    DIM_PROJECT_COLUMNS,
    DIM_REGION_COLUMNS,
    FACT_FIELD_TIMESHEETS_COLUMNS,
    FACT_JOB_FINANCIALS_COLUMNS,
    GOLD_TABLES,
    build_dim_crew_scd2,
    build_dim_date,
    build_dim_project,
    build_dim_region,
    build_gold_star_schema,
    compute_scd2_rate_impact_summary,
    load_reference_dataframe,
    promote_staged_parquet,
)
from src.transformations.silver_merge import (
    prepare_silver_batch,
    sanitize_dataframe_records,
)
from src.utils.audit import (
    AUDIT_RECORD_FIELDS,
    build_audit_record,
    build_gold_audit_record,
    build_silver_audit_record,
    serialize_audit_records,
)
from src.utils.config_loader import load_config


def _read_csv_bronze(paths: Path | object, subdir: str, pattern: str, source_name: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    raw_dir = paths.raw_source_dir(subdir)
    for csv_path in sorted(raw_dir.glob(pattern)):
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        df["_ingest_run_id"] = "bronze_001"
        df["_ingested_at_utc"] = "2025-12-31T23:59:59Z"
        df["_source_file"] = csv_path.relative_to(paths.raw).as_posix()
        df["_file_sha256"] = "a" * 64
        df["_source_system"] = source_name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _read_work_orders_bronze(paths) -> pd.DataFrame:
    rows: list[dict] = []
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


def _build_full_2025_silver_and_gold(tmp_path: Path) -> tuple[dict, dict, dict, dict]:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    manifest = generate_all_sources(paths, config=config)
    valid_project_ids = load_valid_project_ids(paths)

    inv_bronze = _read_csv_bronze(paths, "erp_job_invoices", "invoices_*.csv", "erp_job_invoices")
    inv_silver = prepare_silver_batch(
        source_name="erp_job_invoices",
        bronze_df=inv_bronze,
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
    )["valid_df"]

    wo_bronze = _read_work_orders_bronze(paths)
    wo_silver = prepare_silver_batch(
        source_name="field_work_orders_api",
        bronze_df=wo_bronze,
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
    )["valid_df"]

    ts_bronze = _read_csv_bronze(
        paths, "subcontractor_timesheets", "timesheets_*.csv", "subcontractor_timesheets"
    )
    ts_silver = prepare_silver_batch(
        source_name="subcontractor_timesheets",
        bronze_df=ts_bronze,
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
        valid_work_order_ids=set(wo_silver["work_order_id"]),
    )["valid_df"]

    weather_df = pd.DataFrame(
        [
            {
                "weather_date": "2025-06-20",
                "region_code": "NSW",
                "precipitation_mm": 12.4,
                "wind_speed_max_kmh": 34.0,
                "temp_max_c": 16.5,
            },
            {
                "weather_date": "2025-06-20",
                "region_code": "VIC",
                "precipitation_mm": 2.0,
                "wind_speed_max_kmh": 21.0,
                "temp_max_c": 13.0,
            },
        ]
    )
    holidays_df = pd.DataFrame(
        [
            {
                "holiday_date": "2025-01-01",
                "region_code": "NSW",
                "holiday_name": "New Year's Day",
                "is_national": True,
            },
            {
                "holiday_date": "2025-01-01",
                "region_code": "VIC",
                "holiday_name": "New Year's Day",
                "is_national": True,
            },
            {
                "holiday_date": "2025-03-10",
                "region_code": "VIC",
                "holiday_name": "Labour Day",
                "is_national": False,
            },
            {
                "holiday_date": "2025-06-20",
                "region_code": "NSW",
                "holiday_name": "Regional Test Day",
                "is_national": False,
            },
            {
                "holiday_date": "2025-06-20",
                "region_code": "NSW",
                "holiday_name": "Regional Duplicate Day",
                "is_national": False,
            },
        ]
    )

    projects_df = load_reference_dataframe(paths, "projects.csv")
    crew_df = load_reference_dataframe(paths, "crew_rate_history.csv")

    gold = build_gold_star_schema(
        projects_df=projects_df,
        crew_rate_history_df=crew_df,
        invoices_df=inv_silver,
        work_orders_df=wo_silver,
        timesheets_df=ts_silver,
        weather_df=weather_df,
        holidays_df=holidays_df,
        config=config,
    )
    silver = {
        "invoices": inv_silver,
        "work_orders": wo_silver,
        "timesheets": ts_silver,
        "weather": weather_df,
        "holidays": holidays_df,
        "projects": projects_df,
        "crew_history": crew_df,
    }
    return config, manifest, silver, gold


def test_no_pyspark_or_delta_imported() -> None:
    assert "pyspark" not in sys.modules
    assert "delta" not in sys.modules


def test_dim_date_2025_completeness_and_au_holidays() -> None:
    config = load_config()
    holidays = pd.DataFrame(
        [
            {
                "holiday_date": "2025-01-01",
                "region_code": "NSW",
                "holiday_name": "New Year's Day",
                "is_national": True,
            },
            {
                "holiday_date": "2025-01-01",
                "region_code": "VIC",
                "holiday_name": "New Year's Day",
                "is_national": True,
            },
            {
                "holiday_date": "2025-03-10",
                "region_code": "VIC",
                "holiday_name": "Labour Day",
                "is_national": False,
            },
        ]
    )
    dim_date = build_dim_date(holidays_df=holidays, config=config)
    assert tuple(dim_date.columns) == DIM_DATE_COLUMNS
    assert len(dim_date) == 365
    assert dim_date["date_key"].is_unique
    assert dim_date["date_key"].min() == 20250101
    assert dim_date["date_key"].max() == 20251231

    lookup = dim_date.set_index("full_date")
    assert lookup.loc["2025-06-30", "au_fiscal_year"] == "FY2025"
    assert lookup.loc["2025-06-30", "au_fiscal_quarter"] == "Q4"
    assert lookup.loc["2025-07-01", "au_fiscal_year"] == "FY2026"
    assert lookup.loc["2025-07-01", "au_fiscal_quarter"] == "Q1"

    assert bool(lookup.loc["2025-01-01", "is_au_public_holiday"]) is True
    assert bool(lookup.loc["2025-01-01", "is_au_national_holiday"]) is True
    assert lookup.loc["2025-01-01", "holiday_region_count"] == 2
    assert lookup.loc["2025-01-01", "holiday_regions"] == "NSW,VIC"
    assert lookup.loc["2025-01-01", "holiday_names"] == "New Year's Day"

    assert bool(lookup.loc["2025-03-10", "is_au_public_holiday"]) is True
    assert bool(lookup.loc["2025-03-10", "is_au_national_holiday"]) is False
    assert lookup.loc["2025-03-10", "holiday_regions"] == "VIC"

    assert bool(lookup.loc["2025-03-11", "is_au_public_holiday"]) is False
    assert lookup.loc["2025-03-11", "holiday_region_count"] == 0
    assert lookup.loc["2025-03-11", "holiday_regions"] is None
    assert lookup.loc["2025-03-11", "holiday_names"] is None


def test_dim_region_and_dim_project_deterministic_keys(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    generate_all_sources(paths, config=config, months=[1])

    dim_region = build_dim_region(config=config)
    assert tuple(dim_region.columns) == DIM_REGION_COLUMNS
    assert list(dim_region["region_sk"]) == [1, 2, 3, 4]
    assert list(dim_region["region_code"]) == ["NSW", "QLD", "VIC", "WA"]
    assert list(dim_region["rls_role_code"]) == ["NSW", "QLD", "VIC", "WA"]

    projects_df = load_reference_dataframe(paths, "projects.csv")
    dim_project = build_dim_project(projects_df=projects_df, dim_region_df=dim_region)
    assert tuple(dim_project.columns) == DIM_PROJECT_COLUMNS
    assert len(dim_project) == 24
    assert list(dim_project["project_sk"]) == list(range(1, 25))
    expected_margin = (dim_project["contract_value_aud"] - dim_project["budget_aud"]).round(2)
    pd.testing.assert_series_equal(dim_project["planned_margin_aud"], expected_margin, check_names=False)

    bad_projects = projects_df.copy()
    bad_projects.loc[0, "region_code"] = "TAS"
    with pytest.raises(ValueError, match="Unknown region_code"):
        build_dim_project(projects_df=bad_projects, dim_region_df=dim_region)


def test_dim_crew_scd2_windows_and_validation(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    generate_all_sources(paths, config=config, months=[1])
    dim_region = build_dim_region(config=config)
    crew_raw = load_reference_dataframe(paths, "crew_rate_history.csv")

    dim_crew = build_dim_crew_scd2(crew_rate_history_df=crew_raw, dim_region_df=dim_region)
    assert tuple(dim_crew.columns) == DIM_CREW_SCD2_COLUMNS
    assert len(dim_crew) == 40
    assert list(dim_crew["crew_sk"]) == list(range(1, 41))
    assert dim_crew.groupby("crew_id")["is_current"].sum().eq(1).all()

    v1 = dim_crew[dim_crew["version_number"] == 1]
    v2 = dim_crew[dim_crew["version_number"] == 2]
    assert len(v1) == 20 and len(v2) == 20
    assert (v1["effective_from"] == "2025-01-01").all()
    assert (v1["effective_to"] == "2025-06-30").all()
    assert (~v1["is_current"]).all()
    assert (v2["effective_from"] == "2025-07-01").all()
    assert (v2["effective_to"] == "9999-12-31").all()
    assert v2["is_current"].all()
    assert ((v2["rate_change_pct"] >= 7.9) & (v2["rate_change_pct"] <= 12.1)).all()

    # Reject overlapping interval
    overlap_df = crew_raw.copy()
    overlap_df.loc[(overlap_df["crew_id"] == "CRW-01") & (overlap_df["effective_from"] == "2025-07-01"), "effective_from"] = "2025-06-30"
    with pytest.raises(ValueError, match="Overlapping SCD2 interval"):
        build_dim_crew_scd2(overlap_df, dim_region_df=dim_region)

    # Reject inverted date window
    inverted_df = crew_raw.copy()
    inverted_df.loc[(inverted_df["crew_id"] == "CRW-01") & (inverted_df["effective_from"] == "2025-01-01"), "effective_to"] = "2024-12-31"
    with pytest.raises(ValueError, match="Inverted SCD2 interval"):
        build_dim_crew_scd2(inverted_df, dim_region_df=dim_region)

    # Reject multiple is_current=True rows for the same crew
    multi_curr = crew_raw.copy()
    multi_curr.loc[multi_curr["crew_id"] == "CRW-01", "is_current"] = "True"
    with pytest.raises(ValueError, match="expected exactly 1 is_current=True"):
        build_dim_crew_scd2(multi_curr, dim_region_df=dim_region)


def test_full_2025_scd2_point_in_time_join_and_cost_variance(tmp_path: Path) -> None:
    _, manifest, silver, gold = _build_full_2025_silver_and_gold(tmp_path)
    defects = manifest["planted_defects"]["6_scd2_rate_hike_and_late_june"]
    late_ids = defects["late_june_timesheet_ids"]
    assert len(late_ids) == 15

    dim_crew = gold["dim_crew_scd2"]
    fact_ts = gold["fact_field_timesheets"]
    assert tuple(fact_ts.columns) == FACT_FIELD_TIMESHEETS_COLUMNS
    assert len(fact_ts) == len(silver["timesheets"])

    late_rows = fact_ts[fact_ts["timesheet_id"].isin(late_ids)].copy()
    assert len(late_rows) == 15
    assert late_rows["is_late_arrival"].all()
    assert (late_rows["crew_rate_version"] == 1).all()
    assert (late_rows["batch_month"] == "2025-07").all()
    assert late_rows["work_date"].str.startswith("2025-06-").all()

    joined_check = late_rows.merge(
        dim_crew[["crew_sk", "is_current", "effective_to", "hourly_rate_aud"]].rename(
            columns={"hourly_rate_aud": "dim_rate"}
        ),
        on="crew_sk",
        how="left",
    )
    assert (~joined_check["is_current"]).all()
    assert (joined_check["effective_to"] == "2025-06-30").all()
    pd.testing.assert_series_equal(
        joined_check["hourly_rate_aud"], joined_check["dim_rate"], check_names=False
    )

    impact = compute_scd2_rate_impact_summary(fact_ts, dim_crew, late_timesheet_ids=late_ids)
    assert impact["late_timesheet_count"] == 15
    assert impact["historical_rate_matches"] == 15
    assert impact["current_rate_mismatches"] == 0
    assert impact["naive_current_labor_cost_aud"] > impact["historical_labor_cost_aud"]
    assert impact["overstatement_avoided_aud"] > 0.0
    assert impact["overstatement_avoided_aud"] == round(
        impact["naive_current_labor_cost_aud"] - impact["historical_labor_cost_aud"], 2
    )


def test_fact_job_financials_additive_currency_gst_and_sk_integrity(tmp_path: Path) -> None:
    _, manifest, silver, gold = _build_full_2025_silver_and_gold(tmp_path)
    fact_fin = gold["fact_job_financials"]
    assert tuple(fact_fin.columns) == FACT_JOB_FINANCIALS_COLUMNS
    assert len(fact_fin) == len(silver["invoices"]) + len(silver["work_orders"])
    assert fact_fin["financial_record_id"].is_unique

    inv_rows = fact_fin[fact_fin["record_type"] == "INVOICE"]
    wo_rows = fact_fin[fact_fin["record_type"] == "WORK_ORDER"]
    assert inv_rows["financial_record_id"].str.startswith("INVOICE:").all()
    assert wo_rows["financial_record_id"].str.startswith("WORK_ORDER:").all()

    # Non-null additive AUD columns and strict zeros for non-applicable sides
    for col in ADDITIVE_CURRENCY_COLUMNS:
        assert not fact_fin[col].isna().any()
        assert fact_fin[col].dtype == np.float64

    assert (wo_rows["subtotal_aud"] == 0.0).all()
    assert (wo_rows["gst_aud"] == 0.0).all()
    assert (wo_rows["total_aud"] == 0.0).all()
    assert (inv_rows["estimated_cost_aud"] == 0.0).all()
    assert (inv_rows["actual_cost_aud"] == 0.0).all()
    assert (inv_rows["cost_variance_aud"] == 0.0).all()

    expected_gm = (fact_fin["subtotal_aud"] - fact_fin["actual_cost_aud"]).round(2)
    pd.testing.assert_series_equal(fact_fin["gross_margin_aud"], expected_gm, check_names=False)

    # Exact 10% GST check on invoices (matches scalar round() used by data_generator.py)
    taxable = inv_rows[inv_rows["gst_flag"]]
    exempt = inv_rows[~inv_rows["gst_flag"]]
    expected_gst = taxable["subtotal_aud"].map(lambda v: round(float(v) * 0.10, 2))
    pd.testing.assert_series_equal(taxable["gst_aud"], expected_gst, check_names=False)
    assert (exempt["gst_aud"] == 0.0).all()
    pd.testing.assert_series_equal(
        inv_rows["total_aud"], (inv_rows["subtotal_aud"] + inv_rows["gst_aud"]).round(2), check_names=False
    )

    # Zero orphan surrogate keys
    assert set(fact_fin["date_key"]).issubset(set(gold["dim_date"]["date_key"]))
    assert set(fact_fin["region_sk"]).issubset(set(gold["dim_region"]["region_sk"]))
    assert set(fact_fin["project_sk"]).issubset(set(gold["dim_project"]["project_sk"]))

    # All 6 planted cost anomalies preserved on exact date and region
    wo_lookup = wo_rows.merge(
        gold["dim_region"][["region_sk", "region_code"]], on="region_sk", how="left"
    ).set_index("work_order_id")
    for anomaly in manifest["planted_cost_anomalies"]:
        row = wo_lookup.loc[anomaly["work_order_id"]]
        assert row["event_date"] == anomaly["scheduled_date"]
        assert row["region_code"] == anomaly["region_code"]
        assert row["actual_cost_aud"] == pytest.approx(anomaly["actual_cost_aud"], abs=0.01)


def test_idempotency_sanitized_python_types_audit_and_parquet_promotion(tmp_path: Path) -> None:
    config, _, silver, gold_pass1 = _build_full_2025_silver_and_gold(tmp_path)
    gold_pass2 = build_gold_star_schema(
        projects_df=silver["projects"],
        crew_rate_history_df=silver["crew_history"],
        invoices_df=silver["invoices"],
        work_orders_df=silver["work_orders"],
        timesheets_df=silver["timesheets"],
        weather_df=silver["weather"],
        holidays_df=silver["holidays"],
        config=config,
    )

    for table_name in GOLD_TABLES:
        pd.testing.assert_frame_equal(gold_pass1[table_name], gold_pass2[table_name])

        df = gold_pass2[table_name]
        sample_records = sanitize_dataframe_records(df.head(10), column_order=list(df.columns))
        for rec in sample_records:
            for col, val in rec.items():
                if val is None:
                    continue
                assert not isinstance(val, np.generic)
                if pd.api.types.is_bool_dtype(df[col]):
                    assert type(val) is bool
                elif pd.api.types.is_integer_dtype(df[col]):
                    assert type(val) is int
                elif pd.api.types.is_float_dtype(df[col]):
                    assert type(val) is float

    # Audit compatibility across Bronze, Silver, and Gold
    bronze = build_audit_record("b1", "erp_job_invoices", "SUCCESS", 12, 0, 2987)
    silver_rec = build_silver_audit_record("s1", "erp_job_invoices", "SUCCESS", 2987, 55, 2939, 48, 2884)
    gold_rec = build_gold_audit_record("g1", "fact_job_financials", "SUCCESS", 6028, files_exported=1)
    assert tuple(gold_rec.keys()) == AUDIT_RECORD_FIELDS
    assert gold_rec["stage"] == "gold"
    assert gold_rec["files_processed"] == 1
    assert gold_rec["rows_ingested"] == 6028
    serialized = serialize_audit_records([bronze, silver_rec, gold_rec])
    assert [r["stage"] for r in serialized] == ["bronze", "silver", "gold"]

    # Atomic Parquet promotion replaces stale file or directory and removes staging_dir
    staging = tmp_path / "staging_ok"
    staging.mkdir()
    part_file = staging / "part-00000-uuid.snappy.parquet"
    part_file.write_bytes(b"PAR1_TEST_BYTES")
    (staging / "_SUCCESS").write_text("", encoding="utf-8")

    target = tmp_path / "gold_exports" / "dim_region.parquet"
    target.mkdir(parents=True)
    (target / "stale_part.parquet").write_bytes(b"STALE")

    promoted = promote_staged_parquet(staging, target)
    assert promoted == target
    assert target.is_file()
    assert target.read_bytes() == b"PAR1_TEST_BYTES"
    assert not staging.exists()

    # Error path still cleans up staging_dir
    bad_staging = tmp_path / "staging_bad"
    bad_staging.mkdir()
    with pytest.raises(ValueError, match="Expected exactly 1 part-\\*.parquet"):
        promote_staged_parquet(bad_staging, target)
    assert not bad_staging.exists()
