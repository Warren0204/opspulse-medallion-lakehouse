"""Deterministic Silver deduplication and idempotent Delta MERGE pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.paths import LakehousePaths
from src.quality.contracts import (
    load_valid_project_ids,
    validate_and_split_dataframe,
)
from src.utils.audit import (
    build_silver_audit_record,
    generate_run_id,
    utc_now_iso,
    write_audit_records,
)
from src.utils.config_loader import get_enabled_sources, get_source_config, load_config

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession
    from pyspark.sql.types import StructType


def resolve_watermark_column(
    columns: Sequence[str],
    configured_watermark: str | None,
) -> str | None:
    """Resolve configured watermark name to the actual timestamp column present."""
    col_set = set(columns)
    candidates: list[str] = []
    if configured_watermark:
        candidates.append(configured_watermark)
        if not configured_watermark.endswith("_utc"):
            candidates.append(f"{configured_watermark}_utc")
    candidates.extend(["updated_at_utc", "submitted_at_utc", "_ingested_at_utc"])

    for candidate in candidates:
        if candidate in col_set:
            return candidate
    return None


def deduplicate_records(
    df: pd.DataFrame,
    primary_keys: list[str],
    watermark_column: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """Deterministically deduplicate rows keeping the latest record per primary key."""
    if df.empty:
        return df.copy(), 0

    missing_keys = [key for key in primary_keys if key not in df.columns]
    if missing_keys:
        raise ValueError(f"Primary key column(s) missing for deduplication: {missing_keys}")

    resolved_wm = resolve_watermark_column(list(df.columns), watermark_column)
    sort_cols: list[str] = []
    for candidate in (resolved_wm, "_ingested_at_utc", "_source_file", "batch_month"):
        if candidate and candidate in df.columns and candidate not in sort_cols:
            sort_cols.append(candidate)

    working = df.copy()
    if sort_cols:
        working = working.sort_values(
            by=sort_cols,
            ascending=[False] * len(sort_cols),
            na_position="last",
            kind="mergesort",
        )

    deduped = working.drop_duplicates(subset=primary_keys, keep="first").reset_index(
        drop=True
    )
    rows_deduplicated = int(len(df) - len(deduped))
    return deduped, rows_deduplicated


def build_merge_condition(
    primary_keys: list[str],
    target_alias: str = "target",
    source_alias: str = "source",
) -> str:
    """Build SQL equi-join MERGE condition across one or more primary key columns."""
    if not primary_keys:
        raise ValueError("primary_keys must contain at least one column name.")
    clauses = [f"{target_alias}.{pk} = {source_alias}.{pk}" for pk in primary_keys]
    return " AND ".join(clauses)


def sanitize_dataframe_records(
    df: pd.DataFrame,
    column_order: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Convert pandas DataFrame rows into native Python dicts safe for PySpark 3.5.3."""
    if df.empty:
        return []

    ordered_cols = list(column_order) if column_order is not None else list(df.columns)
    working = df.reindex(columns=ordered_cols)
    records: list[dict[str, Any]] = []

    for raw_row in working.to_dict(orient="records"):
        cleaned: dict[str, Any] = {}
        for key in ordered_cols:
            value = raw_row.get(key)
            if value is None:
                cleaned[key] = None
                continue
            try:
                if pd.isna(value):
                    cleaned[key] = None
                    continue
            except (TypeError, ValueError):
                pass
            if isinstance(value, np.generic):
                cleaned[key] = value.item()
            else:
                cleaned[key] = value
        records.append(cleaned)

    return records


def prepare_silver_batch(
    source_name: str,
    bronze_df: pd.DataFrame,
    run_id: str,
    config: dict[str, Any] | None = None,
    valid_project_ids: set[str] | None = None,
    valid_work_order_ids: set[str] | None = None,
    quarantined_at_utc: str | None = None,
) -> dict[str, Any]:
    """Validate and split before deduplicating so null-PK corrupt rows never collapse."""
    cfg = config if config is not None else load_config()
    source_cfg = get_source_config(source_name, config=cfg)

    valid_pre_dedup, quarantined_df, failure_summary = validate_and_split_dataframe(
        source_name=source_name,
        df=bronze_df,
        run_id=run_id,
        config=cfg,
        valid_project_ids=valid_project_ids,
        valid_work_order_ids=valid_work_order_ids,
        quarantined_at_utc=quarantined_at_utc,
    )

    deduped_valid_df, rows_deduplicated = deduplicate_records(
        df=valid_pre_dedup,
        primary_keys=list(source_cfg["primary_keys"]),
        watermark_column=source_cfg.get("watermark_column"),
    )

    return {
        "source_name": source_name,
        "valid_df": deduped_valid_df,
        "quarantined_df": quarantined_df,
        "failure_summary": failure_summary,
        "rows_read": int(len(bronze_df)),
        "rows_valid": int(len(valid_pre_dedup)),
        "rows_deduplicated": int(rows_deduplicated),
        "rows_quarantined": int(len(quarantined_df)),
        "rows_merged": int(len(deduped_valid_df)),
    }


def _get_silver_spark_schema(source_name: str) -> StructType:
    """Return explicit PySpark StructType for a Silver Delta table."""
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        StringType,
        StructField,
        StructType,
    )

    metadata_fields = [
        StructField("_ingest_run_id", StringType(), True),
        StructField("_ingested_at_utc", StringType(), True),
        StructField("_source_file", StringType(), True),
        StructField("_file_sha256", StringType(), True),
        StructField("_source_system", StringType(), True),
    ]

    if source_name == "open_meteo_weather":
        fields = [
            StructField("weather_date", StringType(), False),
            StructField("region_code", StringType(), False),
            StructField("city", StringType(), False),
            StructField("state_iso", StringType(), False),
            StructField("precipitation_mm", DoubleType(), False),
            StructField("wind_speed_max_kmh", DoubleType(), False),
            StructField("temp_max_c", DoubleType(), False),
            StructField("ingested_at_utc", StringType(), True),
            StructField("source_mode", StringType(), True),
        ]
    elif source_name == "nager_au_holidays":
        fields = [
            StructField("holiday_date", StringType(), False),
            StructField("region_code", StringType(), False),
            StructField("state_iso", StringType(), False),
            StructField("holiday_name", StringType(), False),
            StructField("is_national", BooleanType(), False),
            StructField("holiday_types", StringType(), True),
            StructField("ingested_at_utc", StringType(), True),
            StructField("source_mode", StringType(), True),
        ]
    elif source_name == "erp_job_invoices":
        fields = [
            StructField("invoice_id", StringType(), False),
            StructField("project_id", StringType(), False),
            StructField("region_code", StringType(), False),
            StructField("invoice_date", StringType(), False),
            StructField("due_date", StringType(), False),
            StructField("batch_month", StringType(), False),
            StructField("subtotal_aud", DoubleType(), False),
            StructField("gst_flag", BooleanType(), False),
            StructField("gst_aud", DoubleType(), False),
            StructField("total_aud", DoubleType(), False),
            StructField("invoice_status", StringType(), False),
            StructField("updated_at_utc", StringType(), False),
        ]
    elif source_name == "field_work_orders_api":
        fields = [
            StructField("work_order_id", StringType(), False),
            StructField("project_id", StringType(), False),
            StructField("crew_id", StringType(), False),
            StructField("region_code", StringType(), False),
            StructField("scheduled_date", StringType(), False),
            StructField("completed_date", StringType(), True),
            StructField("work_status", StringType(), False),
            StructField("estimated_cost_aud", DoubleType(), False),
            StructField("actual_cost_aud", DoubleType(), False),
            StructField("weather_delay_flag", BooleanType(), False),
            StructField("updated_at_utc", StringType(), False),
            StructField("batch_month", StringType(), False),
        ]
    elif source_name == "subcontractor_timesheets":
        fields = [
            StructField("timesheet_id", StringType(), False),
            StructField("work_order_id", StringType(), False),
            StructField("project_id", StringType(), False),
            StructField("crew_id", StringType(), False),
            StructField("region_code", StringType(), False),
            StructField("work_date", StringType(), False),
            StructField("hours_worked", DoubleType(), False),
            StructField("overtime_hours", DoubleType(), False),
            StructField("batch_month", StringType(), False),
            StructField("submitted_at_utc", StringType(), False),
            StructField("field_notes", StringType(), True),
        ]
    else:
        raise KeyError(f"Unsupported Silver schema source: '{source_name}'")

    return StructType(fields + metadata_fields)


def _get_quarantine_spark_schema() -> StructType:
    """Return explicit PySpark StructType for the silver_quarantine Delta table."""
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    return StructType(
        [
            StructField("_quarantine_record_id", StringType(), False),
            StructField("_quarantine_reason", StringType(), False),
            StructField("_failed_checks", StringType(), False),
            StructField("_quarantined_at_utc", StringType(), False),
            StructField("_ingest_run_id", StringType(), False),
            StructField("_source_system", StringType(), False),
            StructField("_raw_payload_json", StringType(), False),
            StructField("batch_month", StringType(), True),
            StructField("financial_impact_aud", DoubleType(), True),
        ]
    )


def _pandas_to_spark_df(
    spark: SparkSession,
    df: pd.DataFrame,
    schema: StructType,
) -> DataFrame:
    """Sanitize pandas records and construct a Spark DataFrame with an explicit schema."""
    col_order = [field.name for field in schema.fields]
    records = sanitize_dataframe_records(df, column_order=col_order)
    return spark.createDataFrame(records, schema=schema)


def merge_dataframe_to_delta(
    spark: SparkSession,
    df: DataFrame,
    target_path: Path,
    primary_keys: list[str],
    update_on_match: bool = True,
) -> int:
    """Write a Spark DataFrame to Delta using idempotent MERGE INTO when target exists."""
    from delta.tables import DeltaTable

    row_count = int(df.count())
    if row_count == 0:
        return 0

    path_str = str(target_path)
    if DeltaTable.isDeltaTable(spark, path_str):
        delta_target = DeltaTable.forPath(spark, path_str)
        merge_builder = delta_target.alias("target").merge(
            df.alias("source"),
            build_merge_condition(primary_keys),
        )
        if update_on_match:
            merge_builder = merge_builder.whenMatchedUpdateAll()
        merge_builder.whenNotMatchedInsertAll().execute()
    else:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        df.write.format("delta").mode("overwrite").save(path_str)

    return row_count


def _load_valid_work_order_ids_from_silver(
    spark: SparkSession,
    paths: LakehousePaths,
    config: dict[str, Any],
) -> set[str] | None:
    """Load valid work_order_id values from silver_field_work_orders if populated."""
    from delta.tables import DeltaTable

    wo_cfg = get_source_config("field_work_orders_api", config=config)
    wo_silver_path = paths.silver_table_path(wo_cfg["silver_table"])
    if not DeltaTable.isDeltaTable(spark, str(wo_silver_path)):
        return None
    rows = (
        spark.read.format("delta")
        .load(str(wo_silver_path))
        .select("work_order_id")
        .distinct()
        .collect()
    )
    return {str(row["work_order_id"]) for row in rows if row["work_order_id"] is not None}


def process_source_to_silver(
    spark: SparkSession,
    paths: LakehousePaths,
    source_name: str,
    source_cfg: dict[str, Any],
    run_id: str,
    config: dict[str, Any] | None = None,
    valid_project_ids: set[str] | None = None,
    valid_work_order_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Read a Bronze Delta table, validate, deduplicate, and MERGE into Silver & DLQ."""
    cfg = config if config is not None else load_config()
    started_at = utc_now_iso()

    bronze_path = paths.bronze_table_path(source_cfg["bronze_table"])
    bronze_pd = spark.read.format("delta").load(str(bronze_path)).toPandas()

    batch = prepare_silver_batch(
        source_name=source_name,
        bronze_df=bronze_pd,
        run_id=run_id,
        config=cfg,
        valid_project_ids=valid_project_ids,
        valid_work_order_ids=valid_work_order_ids,
    )

    rows_merged = 0
    if not batch["valid_df"].empty:
        silver_schema = _get_silver_spark_schema(source_name)
        valid_spark_df = _pandas_to_spark_df(spark, batch["valid_df"], silver_schema)
        rows_merged = merge_dataframe_to_delta(
            spark=spark,
            df=valid_spark_df,
            target_path=paths.silver_table_path(source_cfg["silver_table"]),
            primary_keys=list(source_cfg["primary_keys"]),
            update_on_match=True,
        )

    if not batch["quarantined_df"].empty:
        quarantine_schema = _get_quarantine_spark_schema()
        quarantine_spark_df = _pandas_to_spark_df(
            spark, batch["quarantined_df"], quarantine_schema
        )
        merge_dataframe_to_delta(
            spark=spark,
            df=quarantine_spark_df,
            target_path=paths.silver_quarantine_table,
            primary_keys=["_quarantine_record_id"],
            update_on_match=False,
        )

    return build_silver_audit_record(
        run_id=run_id,
        source_name=source_name,
        status="SUCCESS",
        rows_read=batch["rows_read"],
        rows_deduplicated=batch["rows_deduplicated"],
        rows_valid=batch["rows_valid"],
        rows_quarantined=batch["rows_quarantined"],
        rows_merged=rows_merged,
        started_at_utc=started_at,
        finished_at_utc=utc_now_iso(),
    )


def _order_sources_for_fk(source_names: list[str]) -> list[str]:
    """Ensure field_work_orders_api executes before subcontractor_timesheets."""
    ordered = list(source_names)
    if "field_work_orders_api" in ordered and "subcontractor_timesheets" in ordered:
        wo_idx = ordered.index("field_work_orders_api")
        ts_idx = ordered.index("subcontractor_timesheets")
        if wo_idx > ts_idx:
            ordered.remove("field_work_orders_api")
            ordered.insert(ts_idx, "field_work_orders_api")
    return ordered


def run_silver_pipeline(
    spark: SparkSession,
    paths: LakehousePaths,
    config: dict[str, Any] | None = None,
    source_names: list[str] | None = None,
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    """Run Silver validation, DLQ routing, and idempotent Delta MERGE for all sources."""
    cfg = config if config is not None else load_config()
    enabled_sources = get_enabled_sources(cfg)
    if source_names is not None:
        unknown = [name for name in source_names if name not in enabled_sources]
        if unknown:
            raise KeyError(f"Unknown or disabled source(s): {unknown}")
        selected_names = _order_sources_for_fk(source_names)
    else:
        selected_names = _order_sources_for_fk(list(enabled_sources.keys()))

    active_run_id = run_id or generate_run_id(prefix="silver")
    valid_project_ids = load_valid_project_ids(paths)
    audit_records: list[dict[str, Any]] = []

    for source_name in selected_names:
        source_cfg = enabled_sources[source_name]
        source_started_at = utc_now_iso()
        try:
            valid_wo_ids: set[str] | None = None
            if source_name == "subcontractor_timesheets":
                valid_wo_ids = _load_valid_work_order_ids_from_silver(
                    spark=spark, paths=paths, config=cfg
                )
            audit_record = process_source_to_silver(
                spark=spark,
                paths=paths,
                source_name=source_name,
                source_cfg=source_cfg,
                run_id=active_run_id,
                config=cfg,
                valid_project_ids=valid_project_ids,
                valid_work_order_ids=valid_wo_ids,
            )
            audit_records.append(audit_record)
        except Exception as exc:
            audit_records.append(
                build_silver_audit_record(
                    run_id=active_run_id,
                    source_name=source_name,
                    status="FAILED",
                    rows_read=0,
                    rows_deduplicated=0,
                    rows_valid=0,
                    rows_quarantined=0,
                    rows_merged=0,
                    started_at_utc=source_started_at,
                    finished_at_utc=utc_now_iso(),
                    error_message=str(exc),
                )
            )
            write_audit_records(audit_records, paths.pipeline_audit_table, spark=spark)
            raise

    write_audit_records(audit_records, paths.pipeline_audit_table, spark=spark)
    return audit_records
