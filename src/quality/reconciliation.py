"""Independent pure-Python + DuckDB SQL reconciliation gates for OpsPulse."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb

from src.ingestion.bronze_loader import discover_source_files
from src.paths import SILVER_QUARANTINE_TABLE, LakehousePaths, get_paths
from src.quality.contracts import (
    GST_FALSE_VALUES,
    GST_TRUE_VALUES,
    VALID_INVOICE_STATUSES,
)
from src.utils.audit import generate_run_id, utc_now_iso, write_json_atomic
from src.utils.config_loader import get_source_config, load_config

_BASENAME_SQL = r"list_last(string_split(replace(filename, '\', '/'), '/'))"
_ISO_DATE_REGEX_SQL = r"^\d{4}-\d{2}-\d{2}$"


class ReconciliationError(RuntimeError):
    """Raised when one or more DuckDB reconciliation gates fail."""

    def __init__(self, message: str, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report


def _sql_literal(value: str) -> str:
    """Return a single-quoted SQL string literal with escaped quotes."""
    return "'" + value.replace("'", "''") + "'"


def _sql_path(path: Path) -> str:
    """Convert a Path to a POSIX-normalized single-quoted SQL literal."""
    return _sql_literal(path.as_posix())


def _sql_path_list(paths: Sequence[Path]) -> str:
    """Format a non-empty sequence of Paths as a DuckDB SQL list literal."""
    if not paths:
        raise FileNotFoundError("Cannot build DuckDB file list from empty sequence.")
    return "[" + ", ".join(_sql_path(p) for p in paths) + "]"


def _sql_in_list(values: Sequence[str]) -> str:
    """Format a sequence of string values for a SQL IN (...) clause."""
    if not values:
        raise ValueError("Cannot build SQL IN list from empty sequence.")
    return ", ".join(_sql_literal(str(v)) for v in values)


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} not found: {path}")
    return path


def _load_manifest(paths: LakehousePaths) -> dict[str, Any]:
    manifest_path = _require_file(paths.defects_manifest_file, "planted defects manifest")
    with manifest_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _evaluate_conservation_metric(
    metric_name: str,
    gross_raw: float,
    dedup_removed: float,
    quarantine_removed: float,
    actual_gold: float,
    tolerance_pct: float,
) -> dict[str, Any]:
    expected_gold = gross_raw - dedup_removed - quarantine_removed
    abs_diff = abs(actual_gold - expected_gold)
    rel_drift = abs_diff / abs(expected_gold) if expected_gold != 0.0 else abs_diff
    passed = rel_drift <= tolerance_pct
    return {
        "metric": metric_name,
        "gross_raw_aud": round(gross_raw, 2),
        "dedup_removed_aud": round(dedup_removed, 2),
        "quarantine_removed_aud": round(quarantine_removed, 2),
        "expected_gold_aud": round(expected_gold, 2),
        "actual_gold_aud": round(actual_gold, 2),
        "abs_diff_aud": round(abs_diff, 4),
        "relative_drift": round(rel_drift, 10),
        "relative_drift_pct": round(rel_drift * 100.0, 6),
        "tolerance_pct": tolerance_pct,
        "passed": passed,
    }


def check_dollar_conservation(
    conn: duckdb.DuckDBPyConnection,
    paths: LakehousePaths,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Verify Bronze-to-Gold dollar conservation within configured tolerance (0.01%)."""
    tolerance_pct = float(config["quality"]["dollar_conservation_tolerance_pct"])
    gst_rate = float(config["project"]["gst_rate"])
    valid_regions = sorted({str(h["region_code"]) for h in config["hubs"]})
    valid_wo_statuses = [str(s) for s in config["quality"]["valid_work_order_statuses"]]
    valid_inv_statuses = list(VALID_INVOICE_STATUSES)
    valid_bool_tokens = sorted(GST_TRUE_VALUES | GST_FALSE_VALUES)

    projects_csv = _require_file(
        paths.raw_source_dir("reference") / "projects.csv",
        "reference projects.csv",
    )
    fact_fin_pq = _require_file(
        paths.gold_export_path("fact_job_financials"),
        "Gold fact_job_financials.parquet",
    )
    quarantine_pq = _require_file(
        paths.gold_export_path(SILVER_QUARANTINE_TABLE),
        "Silver quarantine Parquet export",
    )

    inv_cfg = get_source_config("erp_job_invoices", config=config)
    inv_files = discover_source_files(paths, inv_cfg)
    if not inv_files:
        raise FileNotFoundError(
            f"No raw invoice files found under {paths.raw_source_dir(inv_cfg['raw_subdir'])}"
        )

    wo_cfg = get_source_config("field_work_orders_api", config=config)
    wo_files = discover_source_files(paths, wo_cfg)
    if not wo_files:
        raise FileNotFoundError(
            f"No raw work order files found under {paths.raw_source_dir(wo_cfg['raw_subdir'])}"
        )

    inv_list_sql = _sql_path_list(inv_files)
    wo_list_sql = _sql_path_list(wo_files)
    projects_sql = _sql_path(projects_csv)
    fact_fin_sql = _sql_path(fact_fin_pq)
    quarantine_sql = _sql_path(quarantine_pq)
    regions_in_sql = _sql_in_list(valid_regions)
    inv_statuses_in_sql = _sql_in_list(valid_inv_statuses)
    wo_statuses_in_sql = _sql_in_list(valid_wo_statuses)
    bool_tokens_in_sql = _sql_in_list(valid_bool_tokens)

    # 1. Invoice raw gross vs. dedup (validate BEFORE ROW_NUMBER so blank PKs never collapse)
    inv_raw_sql = f"""
    WITH valid_projects AS (
        SELECT DISTINCT NULLIF(TRIM(project_id), '') AS project_id
        FROM read_csv({projects_sql}, header=true, all_varchar=true)
        WHERE NULLIF(TRIM(project_id), '') IS NOT NULL
    ),
    raw_invoices AS (
        SELECT
            NULLIF(TRIM(invoice_id), '') AS invoice_id,
            NULLIF(TRIM(project_id), '') AS project_id,
            NULLIF(TRIM(region_code), '') AS region_code,
            NULLIF(TRIM(invoice_date), '') AS invoice_date,
            NULLIF(TRIM(due_date), '') AS due_date,
            NULLIF(TRIM(batch_month), '') AS batch_month,
            LOWER(TRIM(COALESCE(gst_flag, ''))) AS gst_flag_norm,
            NULLIF(TRIM(invoice_status), '') AS invoice_status,
            NULLIF(TRIM(updated_at_utc), '') AS updated_at_utc,
            TRY_CAST(NULLIF(TRIM(subtotal_aud), '') AS DOUBLE) AS subtotal_aud,
            TRY_CAST(NULLIF(TRIM(gst_aud), '') AS DOUBLE) AS gst_aud,
            TRY_CAST(NULLIF(TRIM(total_aud), '') AS DOUBLE) AS total_aud,
            {_BASENAME_SQL} AS source_basename
        FROM read_csv({inv_list_sql}, header=true, all_varchar=true, filename=true)
    ),
    gross AS (
        SELECT
            COALESCE(SUM(subtotal_aud), 0.0) AS gross_subtotal,
            COALESCE(SUM(gst_aud), 0.0) AS gross_gst,
            COALESCE(SUM(total_aud), 0.0) AS gross_total,
            COUNT(*) AS raw_row_count
        FROM raw_invoices
    ),
    valid_ranked AS (
        SELECT
            subtotal_aud,
            gst_aud,
            total_aud,
            ROW_NUMBER() OVER (
                PARTITION BY invoice_id
                ORDER BY updated_at_utc DESC NULLS LAST,
                         batch_month DESC NULLS LAST,
                         source_basename DESC NULLS LAST
            ) AS rn
        FROM raw_invoices r
        WHERE r.invoice_id IS NOT NULL
          AND r.project_id IN (SELECT project_id FROM valid_projects)
          AND r.region_code IN ({regions_in_sql})
          AND r.invoice_date IS NOT NULL
          AND regexp_matches(r.invoice_date, {_sql_literal(_ISO_DATE_REGEX_SQL)})
          AND TRY_CAST(r.invoice_date AS DATE) IS NOT NULL
          AND r.due_date IS NOT NULL
          AND regexp_matches(r.due_date, {_sql_literal(_ISO_DATE_REGEX_SQL)})
          AND TRY_CAST(r.due_date AS DATE) IS NOT NULL
          AND r.batch_month IS NOT NULL
          AND r.subtotal_aud IS NOT NULL AND r.subtotal_aud > 0.0
          AND r.gst_flag_norm IN ({bool_tokens_in_sql})
          AND r.gst_aud IS NOT NULL AND r.gst_aud >= 0.0
          AND r.total_aud IS NOT NULL AND r.total_aud > 0.0
          AND r.invoice_status IN ({inv_statuses_in_sql})
          AND r.updated_at_utc IS NOT NULL
    ),
    dedup_removed AS (
        SELECT
            COALESCE(SUM(subtotal_aud), 0.0) AS dedup_subtotal,
            COALESCE(SUM(gst_aud), 0.0) AS dedup_gst,
            COALESCE(SUM(total_aud), 0.0) AS dedup_total,
            COUNT(*) AS dedup_row_count
        FROM valid_ranked
        WHERE rn > 1
    )
    SELECT
        gross.raw_row_count,
        dedup_removed.dedup_row_count,
        gross.gross_subtotal,
        gross.gross_gst,
        gross.gross_total,
        dedup_removed.dedup_subtotal,
        dedup_removed.dedup_gst,
        dedup_removed.dedup_total
    FROM gross CROSS JOIN dedup_removed
    """
    inv_raw_row = conn.execute(inv_raw_sql).fetchone()

    inv_q_sql = f"""
    SELECT
        COUNT(*) AS q_row_count,
        COALESCE(SUM(TRY_CAST(json_extract_string(_raw_payload_json, '$.subtotal_aud') AS DOUBLE)), 0.0) AS q_subtotal,
        COALESCE(SUM(TRY_CAST(json_extract_string(_raw_payload_json, '$.gst_aud') AS DOUBLE)), 0.0) AS q_gst,
        COALESCE(SUM(TRY_CAST(financial_impact_aud AS DOUBLE)), 0.0) AS q_total,
        COALESCE(SUM(
            CASE
                WHEN ABS(
                    COALESCE(TRY_CAST(financial_impact_aud AS DOUBLE), 0.0)
                    - COALESCE(TRY_CAST(json_extract_string(_raw_payload_json, '$.total_aud') AS DOUBLE), 0.0)
                ) > 0.01 THEN 1 ELSE 0
            END
        ), 0) AS impact_payload_mismatches
    FROM read_parquet({quarantine_sql})
    WHERE _source_system = 'erp_job_invoices'
    """
    inv_q_row = conn.execute(inv_q_sql).fetchone()

    inv_gold_sql = f"""
    SELECT
        COUNT(*) AS gold_row_count,
        COALESCE(SUM(subtotal_aud), 0.0) AS gold_subtotal,
        COALESCE(SUM(gst_aud), 0.0) AS gold_gst,
        COALESCE(SUM(total_aud), 0.0) AS gold_total,
        COALESCE(SUM(
            CASE
                WHEN ABS(total_aud - (subtotal_aud + gst_aud)) > 0.01 THEN 1
                WHEN gst_flag AND ABS(gst_aud - (subtotal_aud * {gst_rate})) > 0.01 THEN 1
                WHEN (NOT gst_flag) AND ABS(gst_aud) > 0.01 THEN 1
                ELSE 0
            END
        ), 0) AS gst_violations
    FROM read_parquet({fact_fin_sql})
    WHERE record_type = 'INVOICE'
    """
    inv_gold_row = conn.execute(inv_gold_sql).fetchone()

    # 2. Work order raw gross vs. dedup (validate BEFORE ROW_NUMBER)
    wo_raw_sql = f"""
    WITH valid_projects AS (
        SELECT DISTINCT NULLIF(TRIM(project_id), '') AS project_id
        FROM read_csv({projects_sql}, header=true, all_varchar=true)
        WHERE NULLIF(TRIM(project_id), '') IS NOT NULL
    ),
    raw_wo AS (
        SELECT
            NULLIF(TRIM(CAST(r.work_order_id AS VARCHAR)), '') AS work_order_id,
            NULLIF(TRIM(CAST(r.project_id AS VARCHAR)), '') AS project_id,
            NULLIF(TRIM(CAST(r.crew_id AS VARCHAR)), '') AS crew_id,
            NULLIF(TRIM(CAST(r.region_code AS VARCHAR)), '') AS region_code,
            NULLIF(TRIM(CAST(r.scheduled_date AS VARCHAR)), '') AS scheduled_date,
            NULLIF(TRIM(CAST(r.completed_date AS VARCHAR)), '') AS completed_date,
            NULLIF(TRIM(CAST(r.work_status AS VARCHAR)), '') AS work_status,
            TRY_CAST(r.estimated_cost_aud AS DOUBLE) AS estimated_cost_aud,
            TRY_CAST(r.actual_cost_aud AS DOUBLE) AS actual_cost_aud,
            r.weather_delay_flag AS weather_delay_flag,
            NULLIF(TRIM(CAST(r.updated_at_utc AS VARCHAR)), '') AS updated_at_utc,
            NULLIF(TRIM(CAST(r.batch_month AS VARCHAR)), '') AS batch_month,
            {_BASENAME_SQL} AS source_basename
        FROM (
            SELECT filename, unnest(records) AS r
            FROM read_json_auto({wo_list_sql}, filename=true)
        )
    ),
    gross AS (
        SELECT
            COALESCE(SUM(estimated_cost_aud), 0.0) AS gross_estimated,
            COALESCE(SUM(actual_cost_aud), 0.0) AS gross_actual,
            COUNT(*) AS raw_row_count
        FROM raw_wo
    ),
    valid_ranked AS (
        SELECT
            estimated_cost_aud,
            actual_cost_aud,
            ROW_NUMBER() OVER (
                PARTITION BY work_order_id
                ORDER BY updated_at_utc DESC NULLS LAST,
                         batch_month DESC NULLS LAST,
                         source_basename DESC NULLS LAST
            ) AS rn
        FROM raw_wo r
        WHERE r.work_order_id IS NOT NULL
          AND r.project_id IN (SELECT project_id FROM valid_projects)
          AND r.crew_id IS NOT NULL
          AND r.region_code IN ({regions_in_sql})
          AND r.scheduled_date IS NOT NULL
          AND regexp_matches(r.scheduled_date, {_sql_literal(_ISO_DATE_REGEX_SQL)})
          AND TRY_CAST(r.scheduled_date AS DATE) IS NOT NULL
          AND (
              r.completed_date IS NULL
              OR (
                  regexp_matches(r.completed_date, {_sql_literal(_ISO_DATE_REGEX_SQL)})
                  AND TRY_CAST(r.completed_date AS DATE) IS NOT NULL
              )
          )
          AND r.work_status IN ({wo_statuses_in_sql})
          AND r.estimated_cost_aud IS NOT NULL AND r.estimated_cost_aud > 0.0
          AND r.actual_cost_aud IS NOT NULL AND r.actual_cost_aud > 0.0
          AND r.weather_delay_flag IS NOT NULL
          AND r.updated_at_utc IS NOT NULL
          AND r.batch_month IS NOT NULL
    ),
    dedup_removed AS (
        SELECT
            COALESCE(SUM(estimated_cost_aud), 0.0) AS dedup_estimated,
            COALESCE(SUM(actual_cost_aud), 0.0) AS dedup_actual,
            COUNT(*) AS dedup_row_count
        FROM valid_ranked
        WHERE rn > 1
    )
    SELECT
        gross.raw_row_count,
        dedup_removed.dedup_row_count,
        gross.gross_estimated,
        gross.gross_actual,
        dedup_removed.dedup_estimated,
        dedup_removed.dedup_actual
    FROM gross CROSS JOIN dedup_removed
    """
    wo_raw_row = conn.execute(wo_raw_sql).fetchone()

    wo_q_sql = f"""
    SELECT
        COUNT(*) AS q_row_count,
        COALESCE(SUM(TRY_CAST(json_extract_string(_raw_payload_json, '$.estimated_cost_aud') AS DOUBLE)), 0.0) AS q_estimated,
        COALESCE(SUM(TRY_CAST(financial_impact_aud AS DOUBLE)), 0.0) AS q_actual,
        COALESCE(SUM(
            CASE
                WHEN ABS(
                    COALESCE(TRY_CAST(financial_impact_aud AS DOUBLE), 0.0)
                    - COALESCE(TRY_CAST(json_extract_string(_raw_payload_json, '$.actual_cost_aud') AS DOUBLE), 0.0)
                ) > 0.01 THEN 1 ELSE 0
            END
        ), 0) AS impact_payload_mismatches
    FROM read_parquet({quarantine_sql})
    WHERE _source_system = 'field_work_orders_api'
    """
    wo_q_row = conn.execute(wo_q_sql).fetchone()

    wo_gold_sql = f"""
    SELECT
        COUNT(*) AS gold_row_count,
        COALESCE(SUM(estimated_cost_aud), 0.0) AS gold_estimated,
        COALESCE(SUM(actual_cost_aud), 0.0) AS gold_actual
    FROM read_parquet({fact_fin_sql})
    WHERE record_type = 'WORK_ORDER'
    """
    wo_gold_row = conn.execute(wo_gold_sql).fetchone()

    gm_violations = int(
        conn.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet({fact_fin_sql})
            WHERE ABS(gross_margin_aud - ROUND(subtotal_aud - actual_cost_aud, 2)) > 0.01
            """
        ).fetchone()[0]
    )

    metrics = [
        _evaluate_conservation_metric(
            "invoice_subtotal_aud",
            float(inv_raw_row[2]),
            float(inv_raw_row[5]),
            float(inv_q_row[1]),
            float(inv_gold_row[1]),
            tolerance_pct,
        ),
        _evaluate_conservation_metric(
            "invoice_gst_aud",
            float(inv_raw_row[3]),
            float(inv_raw_row[6]),
            float(inv_q_row[2]),
            float(inv_gold_row[2]),
            tolerance_pct,
        ),
        _evaluate_conservation_metric(
            "invoice_total_aud",
            float(inv_raw_row[4]),
            float(inv_raw_row[7]),
            float(inv_q_row[3]),
            float(inv_gold_row[3]),
            tolerance_pct,
        ),
        _evaluate_conservation_metric(
            "work_order_estimated_cost_aud",
            float(wo_raw_row[2]),
            float(wo_raw_row[4]),
            float(wo_q_row[1]),
            float(wo_gold_row[1]),
            tolerance_pct,
        ),
        _evaluate_conservation_metric(
            "work_order_actual_cost_aud",
            float(wo_raw_row[3]),
            float(wo_raw_row[5]),
            float(wo_q_row[2]),
            float(wo_gold_row[2]),
            tolerance_pct,
        ),
    ]

    inv_gst_violations = int(inv_gold_row[4])
    inv_impact_mismatches = int(inv_q_row[4])
    wo_impact_mismatches = int(wo_q_row[3])
    max_rel_drift = max(m["relative_drift"] for m in metrics)

    passed = (
        all(m["passed"] for m in metrics)
        and inv_gst_violations == 0
        and gm_violations == 0
        and inv_impact_mismatches == 0
        and wo_impact_mismatches == 0
    )

    return {
        "gate": "dollar_conservation",
        "passed": passed,
        "tolerance_pct": tolerance_pct,
        "max_relative_drift": round(max_rel_drift, 10),
        "max_relative_drift_pct": round(max_rel_drift * 100.0, 6),
        "invoice_counts": {
            "raw_rows": int(inv_raw_row[0]),
            "dedup_removed_rows": int(inv_raw_row[1]),
            "quarantined_rows": int(inv_q_row[0]),
            "gold_rows": int(inv_gold_row[0]),
        },
        "work_order_counts": {
            "raw_rows": int(wo_raw_row[0]),
            "dedup_removed_rows": int(wo_raw_row[1]),
            "quarantined_rows": int(wo_q_row[0]),
            "gold_rows": int(wo_gold_row[0]),
        },
        "invoice_gst_violations": inv_gst_violations,
        "gross_margin_violations": gm_violations,
        "quarantine_impact_payload_mismatches": {
            "erp_job_invoices": inv_impact_mismatches,
            "field_work_orders_api": wo_impact_mismatches,
        },
        "metrics": metrics,
    }


def check_referential_integrity(
    conn: duckdb.DuckDBPyConnection,
    paths: LakehousePaths,
    config: dict[str, Any],
    include_analytics: bool = True,
) -> dict[str, Any]:
    """Verify zero orphan foreign keys and unique primary keys across Gold Parquet exports."""
    max_orphan_fks = int(config["quality"]["max_orphan_fks"])

    table_names = [
        "dim_date",
        "dim_region",
        "dim_project",
        "dim_crew_scd2",
        "fact_job_financials",
        "fact_field_timesheets",
    ]
    if include_analytics:
        table_names.append("gold_forecast_and_anomalies")

    pq_sql = {
        name: _sql_path(_require_file(paths.gold_export_path(name), f"Gold {name}.parquet"))
        for name in table_names
    }

    fk_specs: list[tuple[str, str, str, str]] = [
        ("fact_job_financials", "date_key", "dim_date", "date_key"),
        ("fact_job_financials", "region_sk", "dim_region", "region_sk"),
        ("fact_job_financials", "project_sk", "dim_project", "project_sk"),
        ("fact_field_timesheets", "date_key", "dim_date", "date_key"),
        ("fact_field_timesheets", "region_sk", "dim_region", "region_sk"),
        ("fact_field_timesheets", "project_sk", "dim_project", "project_sk"),
        ("fact_field_timesheets", "crew_sk", "dim_crew_scd2", "crew_sk"),
        ("dim_project", "region_code", "dim_region", "region_code"),
        ("dim_crew_scd2", "region_code", "dim_region", "region_code"),
    ]
    if include_analytics:
        fk_specs.extend(
            [
                ("gold_forecast_and_anomalies", "date_key", "dim_date", "date_key"),
                ("gold_forecast_and_anomalies", "region_sk", "dim_region", "region_sk"),
            ]
        )

    fk_checks: dict[str, int] = {}
    for child, child_col, parent, parent_col in fk_specs:
        count = int(
            conn.execute(
                f"""
                SELECT COUNT(*)
                FROM read_parquet({pq_sql[child]}) c
                LEFT JOIN read_parquet({pq_sql[parent]}) p
                  ON c.{child_col} = p.{parent_col}
                WHERE p.{parent_col} IS NULL
                """
            ).fetchone()[0]
        )
        fk_checks[f"{child}.{child_col}->{parent}.{parent_col}"] = count

    pk_specs: list[tuple[str, list[str]]] = [
        ("dim_date", ["date_key"]),
        ("dim_region", ["region_sk"]),
        ("dim_project", ["project_sk"]),
        ("dim_crew_scd2", ["crew_sk"]),
        ("fact_job_financials", ["financial_record_id"]),
        ("fact_field_timesheets", ["timesheet_id"]),
    ]
    if include_analytics:
        pk_specs.append(("gold_forecast_and_anomalies", ["date_key", "region_sk"]))

    pk_duplicate_checks: dict[str, int] = {}
    for table_name, pk_cols in pk_specs:
        group_expr = ", ".join(pk_cols)
        dup_count = int(
            conn.execute(
                f"""
                SELECT COUNT(*) FROM (
                    SELECT {group_expr}, COUNT(*) AS cnt
                    FROM read_parquet({pq_sql[table_name]})
                    GROUP BY {group_expr}
                    HAVING COUNT(*) > 1
                )
                """
            ).fetchone()[0]
        )
        null_where = " OR ".join(f"{col} IS NULL" for col in pk_cols)
        null_count = int(
            conn.execute(
                f"""
                SELECT COUNT(*)
                FROM read_parquet({pq_sql[table_name]})
                WHERE {null_where}
                """
            ).fetchone()[0]
        )
        pk_duplicate_checks[f"{table_name}({group_expr})"] = dup_count + null_count

    total_orphan_fks = sum(fk_checks.values())
    total_pk_issues = sum(pk_duplicate_checks.values())
    passed = total_orphan_fks <= max_orphan_fks and total_pk_issues == 0

    return {
        "gate": "referential_integrity",
        "passed": passed,
        "include_analytics": include_analytics,
        "max_orphan_fks": max_orphan_fks,
        "total_orphan_fks": total_orphan_fks,
        "total_duplicate_or_null_pks": total_pk_issues,
        "orphan_fk_checks": fk_checks,
        "pk_integrity_checks": pk_duplicate_checks,
    }


def check_scd2_temporal_integrity(
    conn: duckdb.DuckDBPyConnection,
    paths: LakehousePaths,
    config: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Verify SCD Type 2 non-overlapping windows, single current row, and late-June rates."""
    rate_hike_date = str(config["project"]["scd2_rate_hike_date"])
    dim_crew_pq = _sql_path(
        _require_file(paths.gold_export_path("dim_crew_scd2"), "Gold dim_crew_scd2.parquet")
    )
    fact_ts_pq = _sql_path(
        _require_file(
            paths.gold_export_path("fact_field_timesheets"),
            "Gold fact_field_timesheets.parquet",
        )
    )
    crew_ref_csv = _sql_path(
        _require_file(
            paths.raw_source_dir("reference") / "crew_rate_history.csv",
            "reference crew_rate_history.csv",
        )
    )

    dim_crew_rows = int(conn.execute(f"SELECT COUNT(*) FROM read_parquet({dim_crew_pq})").fetchone()[0])
    ref_crew_rows = int(
        conn.execute(f"SELECT COUNT(*) FROM read_csv({crew_ref_csv}, header=true, all_varchar=true)").fetchone()[0]
    )
    manifest_crew_rows = int(manifest["reference_counts"]["crew_rate_history_rows"])

    window_row = conn.execute(
        f"""
        WITH ordered AS (
            SELECT
                crew_id,
                CAST(effective_from AS DATE) AS eff_from,
                CAST(effective_to AS DATE) AS eff_to,
                LAG(CAST(effective_to AS DATE)) OVER (
                    PARTITION BY crew_id ORDER BY CAST(effective_from AS DATE), crew_sk
                ) AS prev_eff_to
            FROM read_parquet({dim_crew_pq})
        )
        SELECT
            COALESCE(SUM(CASE WHEN eff_from > eff_to THEN 1 ELSE 0 END), 0) AS inverted_intervals,
            COALESCE(SUM(CASE WHEN prev_eff_to IS NOT NULL AND eff_from <= prev_eff_to THEN 1 ELSE 0 END), 0) AS overlapping_intervals
        FROM ordered
        """
    ).fetchone()
    inverted_intervals = int(window_row[0])
    overlapping_intervals = int(window_row[1])

    bad_current_crews = int(
        conn.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT crew_id, SUM(CASE WHEN is_current THEN 1 ELSE 0 END) AS curr_cnt
                FROM read_parquet({dim_crew_pq})
                GROUP BY crew_id
                HAVING SUM(CASE WHEN is_current THEN 1 ELSE 0 END) <> 1
            )
            """
        ).fetchone()[0]
    )

    ts_join_row = conn.execute(
        f"""
        SELECT
            COUNT(*) AS total_timesheets,
            COALESCE(SUM(CASE WHEN ft.crew_id <> dc.crew_id THEN 1 ELSE 0 END), 0) AS crew_id_mismatches,
            COALESCE(SUM(
                CASE
                    WHEN CAST(ft.work_date AS DATE) < CAST(dc.effective_from AS DATE)
                      OR CAST(ft.work_date AS DATE) > CAST(dc.effective_to AS DATE)
                    THEN 1 ELSE 0
                END
            ), 0) AS out_of_window_rows,
            COALESCE(SUM(
                CASE WHEN ABS(ft.hourly_rate_aud - dc.hourly_rate_aud) > 0.01 THEN 1 ELSE 0 END
            ), 0) AS rate_mismatches,
            COALESCE(SUM(
                CASE
                    WHEN ABS(ft.labor_cost_aud - (ft.hours_worked * dc.hourly_rate_aud)) > 0.01
                    THEN 1 ELSE 0
                END
            ), 0) AS labor_cost_mismatches
        FROM read_parquet({fact_ts_pq}) ft
        LEFT JOIN read_parquet({dim_crew_pq}) dc ON ft.crew_sk = dc.crew_sk
        """
    ).fetchone()

    late_defects = manifest["planted_defects"]["6_scd2_rate_hike_and_late_june"]
    late_ids = [str(tid) for tid in late_defects["late_june_timesheet_ids"]]
    late_expected_count = len(late_ids)

    late_matched_count = 0
    late_total_found = 0
    historical_cost = 0.0
    naive_current_cost = 0.0
    overstatement_avoided = 0.0

    if late_ids:
        late_in_sql = _sql_in_list(late_ids)
        late_row = conn.execute(
            f"""
            WITH current_rates AS (
                SELECT crew_id, hourly_rate_aud AS current_hourly_rate_aud
                FROM read_parquet({dim_crew_pq})
                WHERE is_current = TRUE
            )
            SELECT
                COUNT(*) AS found_count,
                COALESCE(SUM(
                    CASE
                        WHEN dc.is_current = FALSE
                         AND CAST(dc.effective_to AS DATE) < CAST({_sql_literal(rate_hike_date)} AS DATE)
                         AND ft.crew_rate_version = 1
                         AND ft.is_late_arrival = TRUE
                         AND ABS(ft.hourly_rate_aud - dc.hourly_rate_aud) <= 0.01
                        THEN 1 ELSE 0
                    END
                ), 0) AS matched_pre_july,
                COALESCE(SUM(ft.labor_cost_aud), 0.0) AS hist_cost_aud,
                COALESCE(SUM(ROUND(ft.hours_worked * cr.current_hourly_rate_aud, 2)), 0.0) AS naive_cost_aud
            FROM read_parquet({fact_ts_pq}) ft
            LEFT JOIN read_parquet({dim_crew_pq}) dc ON ft.crew_sk = dc.crew_sk
            LEFT JOIN current_rates cr ON ft.crew_id = cr.crew_id
            WHERE ft.timesheet_id IN ({late_in_sql})
            """
        ).fetchone()
        late_total_found = int(late_row[0])
        late_matched_count = int(late_row[1])
        historical_cost = round(float(late_row[2]), 2)
        naive_current_cost = round(float(late_row[3]), 2)
        overstatement_avoided = round(naive_current_cost - historical_cost, 2)

    passed = (
        dim_crew_rows == ref_crew_rows == manifest_crew_rows
        and inverted_intervals == 0
        and overlapping_intervals == 0
        and bad_current_crews == 0
        and int(ts_join_row[1]) == 0
        and int(ts_join_row[2]) == 0
        and int(ts_join_row[3]) == 0
        and int(ts_join_row[4]) == 0
        and late_total_found == late_expected_count
        and late_matched_count == late_expected_count
        and (overstatement_avoided > 0.0 if late_expected_count > 0 else True)
    )

    return {
        "gate": "scd2_temporal_integrity",
        "passed": passed,
        "rate_hike_date": rate_hike_date,
        "dim_crew_rows": dim_crew_rows,
        "reference_crew_rows": ref_crew_rows,
        "manifest_crew_rows": manifest_crew_rows,
        "inverted_intervals": inverted_intervals,
        "overlapping_intervals": overlapping_intervals,
        "crews_with_invalid_current_count": bad_current_crews,
        "total_timesheets_checked": int(ts_join_row[0]),
        "crew_id_mismatches": int(ts_join_row[1]),
        "out_of_window_timesheets": int(ts_join_row[2]),
        "hourly_rate_mismatches": int(ts_join_row[3]),
        "labor_cost_mismatches": int(ts_join_row[4]),
        "late_june_expected_count": late_expected_count,
        "late_june_found_count": late_total_found,
        "late_june_matched_count": late_matched_count,
        "late_june_historical_cost_aud": historical_cost,
        "late_june_naive_current_cost_aud": naive_current_cost,
        "overstatement_avoided_aud": overstatement_avoided,
    }


def check_quarantine_and_manifest(
    conn: duckdb.DuckDBPyConnection,
    paths: LakehousePaths,
    config: dict[str, Any],
    manifest: dict[str, Any],
    include_analytics: bool = True,
) -> dict[str, Any]:
    """Reconcile quarantine DLQ counts, orphan impacts, and planted anomaly recall."""
    del config  # Reserved for future threshold extensions.
    quarantine_pq = _sql_path(
        _require_file(
            paths.gold_export_path(SILVER_QUARANTINE_TABLE),
            "Silver quarantine Parquet export",
        )
    )

    defects = manifest["planted_defects"]
    d4 = defects["4_orphan_foreign_keys"]
    d5 = defects["5_domain_null_status_corruption"]

    expected_orphan_invoices = int(d4["orphan_invoice_count"])
    expected_orphan_impact_aud = round(float(d4["orphan_financial_impact_aud"]), 2)
    expected_inv_quarantine = (
        expected_orphan_invoices
        + int(d5["null_invoice_id_count"])
        + int(d5["negative_invoice_subtotal_count"])
    )
    expected_wo_quarantine = int(d5["invalid_status_count"])
    expected_ts_quarantine = int(d5["negative_hours_count"]) + int(d5["impossible_hours_count"])
    expected_total_quarantine = (
        expected_inv_quarantine + expected_wo_quarantine + expected_ts_quarantine
    )

    q_total_row = conn.execute(
        f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT _quarantine_record_id) AS distinct_ids
        FROM read_parquet({quarantine_pq})
        """
    ).fetchone()
    actual_total_quarantine = int(q_total_row[0])
    duplicate_quarantine_ids = actual_total_quarantine - int(q_total_row[1])

    by_source_rows = conn.execute(
        f"""
        SELECT _source_system, COUNT(*) AS cnt
        FROM read_parquet({quarantine_pq})
        GROUP BY _source_system
        ORDER BY _source_system
        """
    ).fetchall()
    actual_by_source = {str(src): int(cnt) for src, cnt in by_source_rows}

    orphan_row = conn.execute(
        f"""
        SELECT
            COUNT(*) AS orphan_cnt,
            COALESCE(SUM(TRY_CAST(financial_impact_aud AS DOUBLE)), 0.0) AS orphan_impact_aud
        FROM read_parquet({quarantine_pq})
        WHERE _source_system = 'erp_job_invoices'
          AND _failed_checks LIKE '%orphan_project_id%'
        """
    ).fetchone()
    actual_orphan_invoices = int(orphan_row[0])
    actual_orphan_impact_aud = round(float(orphan_row[1]), 2)
    orphan_impact_diff_aud = round(abs(actual_orphan_impact_aud - expected_orphan_impact_aud), 4)

    quarantine_passed = (
        actual_total_quarantine == expected_total_quarantine
        and duplicate_quarantine_ids == 0
        and actual_by_source.get("erp_job_invoices", 0) == expected_inv_quarantine
        and actual_by_source.get("field_work_orders_api", 0) == expected_wo_quarantine
        and actual_by_source.get("subcontractor_timesheets", 0) == expected_ts_quarantine
        and actual_orphan_invoices == expected_orphan_invoices
        and orphan_impact_diff_aud <= 0.01
    )

    anomaly_result: dict[str, Any] = {"checked": False, "passed": True}
    if include_analytics:
        forecast_pq = _sql_path(
            _require_file(
                paths.gold_export_path("gold_forecast_and_anomalies"),
                "Gold gold_forecast_and_anomalies.parquet",
            )
        )
        planted_anomalies = list(manifest.get("planted_cost_anomalies", []))
        planted_count = len(planted_anomalies)
        months_generated = list(manifest.get("months_generated", []))
        is_full_year = len(months_generated) >= 12

        if planted_count == 0:
            anomaly_result = {
                "checked": True,
                "passed": True,
                "planted_count": 0,
                "daily_matched_count": 0,
                "daily_recall": 0.0,
                "weekly_eligible_count": 0,
                "weekly_matched_count": 0,
                "weekly_recall": 0.0,
                "is_full_year": is_full_year,
            }
        else:
            values_sql = ", ".join(
                f"({_sql_literal(str(item['work_order_id']))}, "
                f"{_sql_literal(str(item['region_code']))}, "
                f"{_sql_literal(str(item['scheduled_date']))})"
                for item in planted_anomalies
            )
            anom_row = conn.execute(
                f"""
                WITH planted(work_order_id, region_code, scheduled_date) AS (
                    VALUES {values_sql}
                )
                SELECT
                    COUNT(*) AS planted_cnt,
                    COALESCE(SUM(CASE WHEN f.is_daily_anomaly = TRUE THEN 1 ELSE 0 END), 0) AS daily_hits,
                    COALESCE(SUM(
                        CASE
                            WHEN f.rolling_4w_cost_zscore IS NOT NULL
                              OR f.rolling_4w_variance_zscore IS NOT NULL
                            THEN 1 ELSE 0
                        END
                    ), 0) AS weekly_eligible,
                    COALESCE(SUM(CASE WHEN f.is_weekly_anomaly = TRUE THEN 1 ELSE 0 END), 0) AS weekly_hits
                FROM planted p
                LEFT JOIN read_parquet({forecast_pq}) f
                  ON p.region_code = f.region_code
                 AND p.scheduled_date = f.full_date
                """
            ).fetchone()
            daily_hits = int(anom_row[1])
            weekly_eligible = int(anom_row[2])
            weekly_hits = int(anom_row[3])
            weekly_ok = (
                weekly_eligible == planted_count and weekly_hits == planted_count
                if is_full_year
                else weekly_hits == weekly_eligible
            )
            anomaly_passed = daily_hits == planted_count and weekly_ok
            anomaly_result = {
                "checked": True,
                "passed": anomaly_passed,
                "planted_count": planted_count,
                "daily_matched_count": daily_hits,
                "daily_recall": round(daily_hits / planted_count, 4),
                "weekly_eligible_count": weekly_eligible,
                "weekly_matched_count": weekly_hits,
                "weekly_recall": (
                    round(weekly_hits / weekly_eligible, 4) if weekly_eligible > 0 else None
                ),
                "is_full_year": is_full_year,
            }

    return {
        "gate": "quarantine_and_manifest",
        "passed": quarantine_passed and bool(anomaly_result["passed"]),
        "quarantine_expected_total": expected_total_quarantine,
        "quarantine_actual_total": actual_total_quarantine,
        "duplicate_quarantine_ids": duplicate_quarantine_ids,
        "expected_by_source": {
            "erp_job_invoices": expected_inv_quarantine,
            "field_work_orders_api": expected_wo_quarantine,
            "subcontractor_timesheets": expected_ts_quarantine,
        },
        "actual_by_source": actual_by_source,
        "orphan_invoice_expected_count": expected_orphan_invoices,
        "orphan_invoice_actual_count": actual_orphan_invoices,
        "orphan_financial_impact_expected_aud": expected_orphan_impact_aud,
        "orphan_financial_impact_actual_aud": actual_orphan_impact_aud,
        "orphan_financial_impact_diff_aud": orphan_impact_diff_aud,
        "planted_anomalies": anomaly_result,
    }


def run_reconciliation(
    paths: LakehousePaths,
    config: dict[str, Any] | None = None,
    include_analytics: bool = True,
    write_report: bool = True,
    report_path: Path | None = None,
    raise_on_failure: bool = False,
) -> dict[str, Any]:
    """Execute all DuckDB SQL reconciliation gates and optionally write report atomically."""
    cfg = config if config is not None else load_config()
    manifest = _load_manifest(paths)
    run_id = generate_run_id(prefix="recon")
    tolerance_pct = float(cfg["quality"]["dollar_conservation_tolerance_pct"])

    conn = duckdb.connect(database=":memory:")
    try:
        gates = {
            "dollar_conservation": check_dollar_conservation(conn, paths, cfg),
            "referential_integrity": check_referential_integrity(
                conn, paths, cfg, include_analytics=include_analytics
            ),
            "scd2_temporal_integrity": check_scd2_temporal_integrity(conn, paths, cfg, manifest),
            "quarantine_and_manifest": check_quarantine_and_manifest(
                conn, paths, cfg, manifest, include_analytics=include_analytics
            ),
        }
    finally:
        conn.close()

    total_gates = len(gates)
    passed_gates = sum(1 for gate in gates.values() if gate["passed"])
    failed_gate_names = [name for name, gate in gates.items() if not gate["passed"]]
    overall_status = "PASSED" if not failed_gate_names else "FAILED"

    report: dict[str, Any] = {
        "run_id": run_id,
        "generated_at_utc": utc_now_iso(),
        "status": overall_status,
        "base_dir": paths.root.as_posix(),
        "include_analytics": include_analytics,
        "tolerance_pct": tolerance_pct,
        "summary": {
            "total_gates": total_gates,
            "passed_gates": passed_gates,
            "failed_gates": len(failed_gate_names),
            "failed_gate_names": failed_gate_names,
        },
        "gates": gates,
    }

    if write_report:
        target_report = Path(report_path) if report_path is not None else paths.reconciliation_report_file
        write_json_atomic(target_report, report)
        report["report_path"] = target_report.as_posix()

    if raise_on_failure and overall_status != "PASSED":
        raise ReconciliationError(
            f"DuckDB reconciliation FAILED ({len(failed_gate_names)}/{total_gates} gates): "
            f"{failed_gate_names}",
            report=report,
        )

    return report


def _format_summary(report: dict[str, Any]) -> str:
    lines = [
        f"OpsPulse DuckDB Reconciliation [{report['status']}] (run_id={report['run_id']})",
        f"Base dir: {report['base_dir']}",
    ]
    for gate_name, gate in report["gates"].items():
        tag = "PASSED" if gate["passed"] else "FAILED"
        if gate_name == "dollar_conservation":
            detail = (
                f"max_drift={gate['max_relative_drift_pct']:.6f}% "
                f"(tol={gate['tolerance_pct'] * 100:.4f}%), "
                f"gst_violations={gate['invoice_gst_violations']}, "
                f"gm_violations={gate['gross_margin_violations']}"
            )
        elif gate_name == "referential_integrity":
            detail = (
                f"orphan_fks={gate['total_orphan_fks']}, "
                f"pk_issues={gate['total_duplicate_or_null_pks']}"
            )
        elif gate_name == "scd2_temporal_integrity":
            detail = (
                f"overlaps={gate['overlapping_intervals']}, "
                f"late_june={gate['late_june_matched_count']}/{gate['late_june_expected_count']}, "
                f"overstatement_avoided_aud={gate['overstatement_avoided_aud']:.2f}"
            )
        else:
            anom = gate["planted_anomalies"]
            anom_text = (
                f"daily={anom['daily_matched_count']}/{anom['planted_count']}, "
                f"weekly={anom['weekly_matched_count']}/{anom['weekly_eligible_count']}"
                if anom.get("checked")
                else "skipped"
            )
            detail = (
                f"quarantine={gate['quarantine_actual_total']}/{gate['quarantine_expected_total']}, "
                f"orphan_invoices={gate['orphan_invoice_actual_count']}/{gate['orphan_invoice_expected_count']}, "
                f"anomalies=({anom_text})"
            )
        lines.append(f"  [{tag}] {gate_name}: {detail}")

    if report.get("report_path"):
        lines.append(f"Report written: {report['report_path']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for DuckDB SQL reconciliation."""
    parser = argparse.ArgumentParser(
        description="Run OpsPulse pure-Python DuckDB SQL reconciliation gates."
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Lakehouse root directory (defaults to OPSPULSE_BASE_DIR or Drive root).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional override path to sources_config.json.",
    )
    parser.add_argument(
        "--skip-analytics",
        action="store_true",
        help="Skip Milestone 5 gold_forecast_and_anomalies.parquet checks.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Optional override path for reconciliation_report.json.",
    )
    parser.add_argument(
        "--no-write-report",
        action="store_true",
        help="Do not write reconciliation_report.json to disk.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    paths = get_paths(base_dir=args.base_dir, create=False)
    config = load_config(config_path=args.config) if args.config else load_config()
    report = run_reconciliation(
        paths=paths,
        config=config,
        include_analytics=not args.skip_analytics,
        write_report=not args.no_write_report,
        report_path=args.report_path,
        raise_on_failure=False,
    )
    print(_format_summary(report))
    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
