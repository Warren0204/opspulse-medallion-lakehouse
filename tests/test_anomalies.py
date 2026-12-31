"""Zero-PySpark unit tests for past-only rolling z-score anomaly detection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from src.analytics.anomalies import (
    ANOMALY_OUTPUT_COLUMNS,
    build_daily_regional_cost_panel,
    detect_cost_anomalies,
    reconcile_planted_anomalies,
)
from src.ingestion.data_generator import generate_all_sources
from src.paths import get_paths
from src.quality.contracts import load_valid_project_ids
from src.transformations.gold_star_schema import (
    build_gold_star_schema,
    load_reference_dataframe,
)
from src.transformations.silver_merge import prepare_silver_batch
from src.utils.config_loader import load_config


def _read_csv_bronze(paths, subdir: str, pattern: str, source_name: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(paths.raw_source_dir(subdir).glob(pattern)):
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


def _build_full_2025_gold(tmp_path: Path) -> tuple[dict, dict, dict]:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    manifest = generate_all_sources(paths, config=config)
    valid_project_ids = load_valid_project_ids(paths)

    inv_silver = prepare_silver_batch(
        source_name="erp_job_invoices",
        bronze_df=_read_csv_bronze(paths, "erp_job_invoices", "invoices_*.csv", "erp_job_invoices"),
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
    )["valid_df"]
    wo_silver = prepare_silver_batch(
        source_name="field_work_orders_api",
        bronze_df=_read_work_orders_bronze(paths),
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
    )["valid_df"]
    ts_silver = prepare_silver_batch(
        source_name="subcontractor_timesheets",
        bronze_df=_read_csv_bronze(
            paths, "subcontractor_timesheets", "timesheets_*.csv", "subcontractor_timesheets"
        ),
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
        valid_work_order_ids=set(wo_silver["work_order_id"]),
    )["valid_df"]

    gold = build_gold_star_schema(
        projects_df=load_reference_dataframe(paths, "projects.csv"),
        crew_rate_history_df=load_reference_dataframe(paths, "crew_rate_history.csv"),
        invoices_df=inv_silver,
        work_orders_df=wo_silver,
        timesheets_df=ts_silver,
        config=config,
    )
    return config, manifest, gold


def _build_synthetic_panel(days: int = 42) -> pd.DataFrame:
    dates = pd.date_range("2025-01-06", periods=days, freq="D")
    rows: list[dict] = []
    for idx, ts in enumerate(dates):
        iso = ts.strftime("%Y-%m-%d")
        week_start = (ts - pd.to_timedelta(ts.weekday(), unit="D")).strftime("%Y-%m-%d")
        cost = 1000.0 + ((idx % 5) * 20.0)
        variance = 10.0 + ((idx % 3) * 2.0)
        rows.append(
            {
                "date_key": int(ts.strftime("%Y%m%d")),
                "full_date": iso,
                "region_sk": 1,
                "region_code": "NSW",
                "week_start_date": week_start,
                "actual_cost_aud": cost,
                "estimated_cost_aud": cost - variance,
                "cost_variance_aud": variance,
                "invoice_subtotal_aud": 1200.0,
                "work_order_count": 2,
                "weather_delay_count": 0,
                "top_anomaly_work_order_id": f"WO-TEST-{idx:03d}",
                "top_anomaly_project_id": "PRJ-1001",
            }
        )
    return pd.DataFrame(rows)


def test_no_pyspark_or_delta_imported() -> None:
    assert "pyspark" not in sys.modules
    assert "delta" not in sys.modules


def test_past_only_rolling_zscore_zero_leakage() -> None:
    config = load_config()
    base_panel = _build_synthetic_panel(days=49)
    mutated_panel = base_panel.copy()

    cutoff_date = "2025-02-09"  # End of week 5 (Sunday)
    future_mask = mutated_panel["full_date"] > cutoff_date
    mutated_panel.loc[future_mask, "actual_cost_aud"] *= 12.0
    mutated_panel.loc[future_mask, "cost_variance_aud"] += 99999.0

    base_out = detect_cost_anomalies(base_panel, config=config)
    mut_out = detect_cost_anomalies(mutated_panel, config=config)

    assert tuple(base_out.columns) == ANOMALY_OUTPUT_COLUMNS

    check_cols = [
        "date_key",
        "region_sk",
        "rolling_14d_cost_mean_aud",
        "rolling_14d_cost_std_aud",
        "rolling_14d_cost_zscore",
        "rolling_14d_variance_zscore",
        "rolling_4w_cost_zscore",
        "rolling_4w_variance_zscore",
        "is_daily_anomaly",
        "is_weekly_anomaly",
        "is_anomaly",
    ]
    pd.testing.assert_frame_equal(
        base_out.loc[base_out["full_date"] <= cutoff_date, check_cols].reset_index(drop=True),
        mut_out.loc[mut_out["full_date"] <= cutoff_date, check_cols].reset_index(drop=True),
    )


def test_daily_vs_weekly_anomaly_precision() -> None:
    config = load_config()
    panel = _build_synthetic_panel(days=42)
    # Inject a single massive spike on Wednesday of week 6 (2025-02-12)
    spike_date = "2025-02-12"
    panel.loc[panel["full_date"] == spike_date, "actual_cost_aud"] = 12000.0
    panel.loc[panel["full_date"] == spike_date, "cost_variance_aud"] = 11000.0

    out = detect_cost_anomalies(panel, config=config)

    # Hardening 1: primary is_anomaly must strictly equal is_daily_anomaly
    pd.testing.assert_series_equal(
        out["is_anomaly"], out["is_daily_anomaly"], check_names=False
    )

    spike_week = out.loc[out["full_date"] == spike_date, "week_start_date"].iloc[0]
    week_rows = out[out["week_start_date"] == spike_week]
    spike_row = week_rows[week_rows["full_date"] == spike_date].iloc[0]
    quiet_rows = week_rows[week_rows["full_date"] != spike_date]

    assert bool(spike_row["is_daily_anomaly"]) is True
    assert bool(spike_row["is_weekly_anomaly"]) is True
    assert bool(spike_row["is_anomaly"]) is True
    assert "+WEEKLY" in spike_row["anomaly_trigger_reason"]

    # Quiet days in the same anomalous week must NOT be flagged as daily anomalies
    assert quiet_rows["is_weekly_anomaly"].all()
    assert (~quiet_rows["is_daily_anomaly"]).all()
    assert (~quiet_rows["is_anomaly"]).all()
    assert (quiet_rows["anomaly_trigger_reason"] == "WEEKLY_CONTEXT_ONLY").all()
    assert (quiet_rows["anomaly_severity"] == "NONE").all()


def test_full_2025_planted_anomalies_100pct_recall_daily_and_weekly(tmp_path: Path) -> None:
    config, manifest, gold = _build_full_2025_gold(tmp_path)
    panel = build_daily_regional_cost_panel(
        fact_job_financials_df=gold["fact_job_financials"],
        dim_date_df=gold["dim_date"],
        dim_region_df=gold["dim_region"],
        dim_project_df=gold["dim_project"],
    )
    assert len(panel) == 365 * 4

    anomalies = detect_cost_anomalies(panel, config=config)
    assert tuple(anomalies.columns) == ANOMALY_OUTPUT_COLUMNS
    pd.testing.assert_series_equal(
        anomalies["is_anomaly"], anomalies["is_daily_anomaly"], check_names=False
    )

    rec = reconcile_planted_anomalies(anomalies, manifest["planted_cost_anomalies"])
    assert rec["planted_count"] == 6
    assert rec["daily_matched_count"] == 6
    assert rec["daily_recall"] == 1.0
    assert rec["weekly_matched_count"] == 6
    assert rec["weekly_recall"] == 1.0
    assert rec["both_matched_count"] == 6
    assert rec["both_recall"] == 1.0
    assert rec["top_work_order_matched_count"] == 6
    assert rec["missing_daily_work_order_ids"] == []
    assert rec["missing_weekly_work_order_ids"] == []
