"""Zero-PySpark unit and negative-case tests for DuckDB SQL reconciliation."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.analytics.forecasting import run_milestone5_analytics, write_parquet_atomic
from src.ingestion.data_generator import generate_all_sources
from src.paths import SILVER_QUARANTINE_TABLE, get_paths
from src.quality.contracts import load_valid_project_ids
from src.quality.reconciliation import (
    ReconciliationError,
    main,
    run_reconciliation,
)
from src.transformations.gold_star_schema import (
    GOLD_TABLES,
    build_gold_star_schema,
    load_reference_dataframe,
)
from src.transformations.silver_merge import prepare_silver_batch
from src.utils.config_loader import load_config

FIXTURE_2M_DIR = Path(__file__).resolve().parent / "fixtures" / "lakehouse_2m"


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


def _copy_fixture(tmp_path: Path) -> Path:
    dest = tmp_path / "lakehouse_2m"
    shutil.copytree(FIXTURE_2M_DIR, dest)
    return dest


def test_no_pyspark_or_delta_imported() -> None:
    assert "pyspark" not in sys.modules
    assert "delta" not in sys.modules


def test_reconciliation_report_path_property(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=False)
    assert paths.reconciliation_report_file == paths.control / "reconciliation_report.json"


def test_committed_2month_fixture_reconciliation_and_cli(tmp_path: Path, capsys) -> None:
    paths = get_paths(FIXTURE_2M_DIR, create=False)
    report_path = tmp_path / "fixture_recon_report.json"

    report = run_reconciliation(
        paths=paths,
        include_analytics=True,
        write_report=True,
        report_path=report_path,
        raise_on_failure=True,
    )
    assert report["status"] == "PASSED"
    assert report["summary"]["total_gates"] == 4
    assert report["summary"]["passed_gates"] == 4
    assert report["summary"]["failed_gates"] == 0
    assert report_path.is_file()

    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["status"] == "PASSED"

    gates = report["gates"]
    assert gates["dollar_conservation"]["passed"] is True
    assert gates["dollar_conservation"]["max_relative_drift"] <= 0.0001
    assert gates["referential_integrity"]["passed"] is True
    assert gates["referential_integrity"]["total_orphan_fks"] == 0
    assert gates["scd2_temporal_integrity"]["passed"] is True
    assert gates["scd2_temporal_integrity"]["late_june_expected_count"] == 15
    assert gates["scd2_temporal_integrity"]["late_june_matched_count"] == 15
    assert gates["scd2_temporal_integrity"]["overstatement_avoided_aud"] > 0.0
    assert gates["quarantine_and_manifest"]["passed"] is True
    assert gates["quarantine_and_manifest"]["quarantine_actual_total"] == 15
    assert gates["quarantine_and_manifest"]["orphan_invoice_actual_count"] == 4
    assert gates["quarantine_and_manifest"]["planted_anomalies"]["daily_matched_count"] == 1

    cli_report = tmp_path / "cli_report.json"
    exit_code = main(
        [
            "--base-dir",
            str(FIXTURE_2M_DIR),
            "--report-path",
            str(cli_report),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "[PASSED]" in captured.out
    assert cli_report.is_file()


def test_full_12month_synthetic_end_to_end_reconciliation(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    manifest = generate_all_sources(paths, config=config)
    valid_project_ids = load_valid_project_ids(paths)

    inv_batch = prepare_silver_batch(
        source_name="erp_job_invoices",
        bronze_df=_read_csv_bronze(paths, "erp_job_invoices", "invoices_*.csv", "erp_job_invoices"),
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
    )
    wo_batch = prepare_silver_batch(
        source_name="field_work_orders_api",
        bronze_df=_read_work_orders_bronze(paths),
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
    )
    ts_batch = prepare_silver_batch(
        source_name="subcontractor_timesheets",
        bronze_df=_read_csv_bronze(
            paths, "subcontractor_timesheets", "timesheets_*.csv", "subcontractor_timesheets"
        ),
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
        valid_work_order_ids=set(wo_batch["valid_df"]["work_order_id"]),
    )

    quarantine_df = pd.concat(
        [inv_batch["quarantined_df"], wo_batch["quarantined_df"], ts_batch["quarantined_df"]],
        ignore_index=True,
    )
    gold = build_gold_star_schema(
        projects_df=load_reference_dataframe(paths, "projects.csv"),
        crew_rate_history_df=load_reference_dataframe(paths, "crew_rate_history.csv"),
        invoices_df=inv_batch["valid_df"],
        work_orders_df=wo_batch["valid_df"],
        timesheets_df=ts_batch["valid_df"],
        config=config,
    )
    for table_name in GOLD_TABLES:
        write_parquet_atomic(gold[table_name], paths.gold_export_path(table_name))
    write_parquet_atomic(quarantine_df, paths.gold_export_path(SILVER_QUARANTINE_TABLE))

    run_milestone5_analytics(paths, config=config)

    report = run_reconciliation(
        paths=paths,
        config=config,
        include_analytics=True,
        write_report=True,
        raise_on_failure=True,
    )
    assert report["status"] == "PASSED"
    assert paths.reconciliation_report_file.is_file()

    cons = report["gates"]["dollar_conservation"]
    assert cons["passed"] is True
    assert len(cons["metrics"]) == 5
    for metric in cons["metrics"]:
        assert metric["passed"] is True
        assert metric["relative_drift"] <= 0.0001

    assert report["gates"]["referential_integrity"]["total_orphan_fks"] == 0
    assert report["gates"]["scd2_temporal_integrity"]["late_june_matched_count"] == 15

    q_gate = report["gates"]["quarantine_and_manifest"]
    assert q_gate["quarantine_actual_total"] == 90
    assert q_gate["orphan_invoice_actual_count"] == 24
    expected_impact = manifest["planted_defects"]["4_orphan_foreign_keys"][
        "orphan_financial_impact_aud"
    ]
    assert q_gate["orphan_financial_impact_actual_aud"] == pytest.approx(
        expected_impact, abs=0.01
    )
    assert q_gate["planted_anomalies"]["daily_matched_count"] == 6
    assert q_gate["planted_anomalies"]["weekly_matched_count"] == 6


def test_dollar_conservation_fails_on_invoice_and_work_order_drift(tmp_path: Path) -> None:
    copy_dir = _copy_fixture(tmp_path)
    paths = get_paths(copy_dir, create=False)
    fact_path = paths.gold_export_path("fact_job_financials")
    df = pd.read_parquet(fact_path)

    inv_idx = df.index[df["record_type"] == "INVOICE"][0]
    wo_idx = df.index[df["record_type"] == "WORK_ORDER"][0]
    df.loc[inv_idx, "total_aud"] = round(float(df.loc[inv_idx, "total_aud"]) + 5000.0, 2)
    df.loc[wo_idx, "actual_cost_aud"] = round(float(df.loc[wo_idx, "actual_cost_aud"]) + 5000.0, 2)
    write_parquet_atomic(df, fact_path)

    with pytest.raises(ReconciliationError) as exc_info:
        run_reconciliation(
            paths=paths,
            include_analytics=True,
            write_report=True,
            raise_on_failure=True,
        )

    report = exc_info.value.report
    assert report is not None
    assert report["status"] == "FAILED"
    assert "dollar_conservation" in report["summary"]["failed_gate_names"]
    metric_map = {m["metric"]: m for m in report["gates"]["dollar_conservation"]["metrics"]}
    assert metric_map["invoice_total_aud"]["passed"] is False
    assert metric_map["work_order_actual_cost_aud"]["passed"] is False

    # Atomic failure report persisted and CLI exits non-zero
    assert paths.reconciliation_report_file.is_file()
    persisted = json.loads(paths.reconciliation_report_file.read_text(encoding="utf-8"))
    assert persisted["status"] == "FAILED"
    assert main(["--base-dir", str(copy_dir), "--no-write-report"]) == 1


def test_referential_integrity_fails_on_orphan_project_sk_and_region_sk(tmp_path: Path) -> None:
    copy_dir_a = _copy_fixture(tmp_path / "case_a")
    paths_a = get_paths(copy_dir_a, create=False)
    fin_path = paths_a.gold_export_path("fact_job_financials")
    fin_df = pd.read_parquet(fin_path)
    fin_df.loc[0, "project_sk"] = 99999
    write_parquet_atomic(fin_df, fin_path)

    report_a = run_reconciliation(paths=paths_a, include_analytics=True, write_report=False)
    assert report_a["status"] == "FAILED"
    assert report_a["gates"]["referential_integrity"]["passed"] is False
    assert (
        report_a["gates"]["referential_integrity"]["orphan_fk_checks"][
            "fact_job_financials.project_sk->dim_project.project_sk"
        ]
        == 1
    )

    copy_dir_b = _copy_fixture(tmp_path / "case_b")
    paths_b = get_paths(copy_dir_b, create=False)
    fc_path = paths_b.gold_export_path("gold_forecast_and_anomalies")
    fc_df = pd.read_parquet(fc_path)
    fc_df.loc[0, "region_sk"] = 99
    write_parquet_atomic(fc_df, fc_path)

    report_b = run_reconciliation(paths=paths_b, include_analytics=True, write_report=False)
    assert report_b["status"] == "FAILED"
    assert report_b["gates"]["referential_integrity"]["passed"] is False
    assert (
        report_b["gates"]["referential_integrity"]["orphan_fk_checks"][
            "gold_forecast_and_anomalies.region_sk->dim_region.region_sk"
        ]
        == 1
    )


def test_scd2_integrity_fails_on_overlapping_dates_and_mismatched_late_june_rate(
    tmp_path: Path,
) -> None:
    # Case A: overlapping effective_from / effective_to interval in dim_crew_scd2
    copy_dir_a = _copy_fixture(tmp_path / "overlap")
    paths_a = get_paths(copy_dir_a, create=False)
    crew_path = paths_a.gold_export_path("dim_crew_scd2")
    crew_df = pd.read_parquet(crew_path)
    mask = (crew_df["crew_id"] == "CRW-01") & (crew_df["version_number"] == 2)
    crew_df.loc[mask, "effective_from"] = "2025-06-30"
    write_parquet_atomic(crew_df, crew_path)

    report_a = run_reconciliation(paths=paths_a, include_analytics=True, write_report=False)
    assert report_a["status"] == "FAILED"
    assert report_a["gates"]["scd2_temporal_integrity"]["passed"] is False
    assert report_a["gates"]["scd2_temporal_integrity"]["overlapping_intervals"] >= 1

    # Case B: late-June timesheet mapped to post-July current crew_sk
    copy_dir_b = _copy_fixture(tmp_path / "late_june_mismatch")
    paths_b = get_paths(copy_dir_b, create=False)
    ts_path = paths_b.gold_export_path("fact_field_timesheets")
    ts_df = pd.read_parquet(ts_path)
    dim_crew_df = pd.read_parquet(paths_b.gold_export_path("dim_crew_scd2"))
    manifest = json.loads(paths_b.defects_manifest_file.read_text(encoding="utf-8"))
    target_tid = manifest["planted_defects"]["6_scd2_rate_hike_and_late_june"][
        "late_june_timesheet_ids"
    ][0]
    row_idx = ts_df.index[ts_df["timesheet_id"] == target_tid][0]
    crew_id = str(ts_df.loc[row_idx, "crew_id"])
    current_row = dim_crew_df[(dim_crew_df["crew_id"] == crew_id) & (dim_crew_df["is_current"])].iloc[0]
    ts_df.loc[row_idx, "crew_sk"] = int(current_row["crew_sk"])
    ts_df.loc[row_idx, "hourly_rate_aud"] = float(current_row["hourly_rate_aud"])
    ts_df.loc[row_idx, "labor_cost_aud"] = round(
        float(ts_df.loc[row_idx, "hours_worked"]) * float(current_row["hourly_rate_aud"]), 2
    )
    write_parquet_atomic(ts_df, ts_path)

    report_b = run_reconciliation(paths=paths_b, include_analytics=True, write_report=False)
    assert report_b["status"] == "FAILED"
    scd2_b = report_b["gates"]["scd2_temporal_integrity"]
    assert scd2_b["passed"] is False
    assert scd2_b["out_of_window_timesheets"] == 1
    assert scd2_b["late_june_matched_count"] == 14


def test_quarantine_manifest_gate_fails_on_missing_quarantine_row(tmp_path: Path) -> None:
    copy_dir = _copy_fixture(tmp_path)
    paths = get_paths(copy_dir, create=False)
    q_path = paths.gold_export_path(SILVER_QUARANTINE_TABLE)
    q_df = pd.read_parquet(q_path)
    orphan_idx = q_df.index[
        (q_df["_source_system"] == "erp_job_invoices")
        & (q_df["_failed_checks"].str.contains("orphan_project_id"))
    ][0]
    q_df = q_df.drop(index=orphan_idx).reset_index(drop=True)
    write_parquet_atomic(q_df, q_path)

    report = run_reconciliation(paths=paths, include_analytics=True, write_report=False)
    assert report["status"] == "FAILED"
    assert report["gates"]["quarantine_and_manifest"]["passed"] is False
    assert report["gates"]["quarantine_and_manifest"]["quarantine_actual_total"] == 14
    assert report["gates"]["quarantine_and_manifest"]["orphan_invoice_actual_count"] == 3
