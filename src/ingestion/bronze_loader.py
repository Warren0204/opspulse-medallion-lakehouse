"""Metadata-driven immutable Bronze ingestion with SHA-256 watermarks and 429 retry."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.paths import LakehousePaths
from src.utils.audit import (
    build_audit_record,
    compute_file_sha256,
    generate_run_id,
    is_file_ingested,
    load_watermarks,
    record_file_watermark,
    save_watermarks,
    utc_now_iso,
    write_audit_records,
)
from src.utils.config_loader import get_enabled_sources, load_config

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

logger = logging.getLogger(__name__)

BRONZE_METADATA_COLUMNS = (
    "_ingest_run_id",
    "_ingested_at_utc",
    "_source_file",
    "_file_sha256",
    "_source_system",
)


def discover_source_files(
    paths: LakehousePaths,
    source_cfg: dict[str, Any],
) -> list[Path]:
    """Discover raw source files matching config raw_subdir and file_pattern."""
    raw_dir = paths.raw_source_dir(source_cfg["raw_subdir"])
    if not raw_dir.exists():
        return []
    pattern = source_cfg["file_pattern"]
    matched = [path for path in raw_dir.glob(pattern) if path.is_file()]
    return sorted(matched, key=lambda p: p.relative_to(paths.raw).as_posix())


def plan_pending_files(
    paths: LakehousePaths,
    source_name: str,
    source_cfg: dict[str, Any],
    watermarks: dict[str, Any],
) -> tuple[list[tuple[Path, str, str]], list[str]]:
    """Filter discovered files against SHA-256 watermarks for idempotent ingestion."""
    discovered = discover_source_files(paths, source_cfg)
    pending: list[tuple[Path, str, str]] = []
    skipped: list[str] = []

    for file_path in discovered:
        rel_path = file_path.relative_to(paths.raw).as_posix()
        file_sha = compute_file_sha256(file_path)
        if is_file_ingested(watermarks, source_name, rel_path, file_sha):
            skipped.append(rel_path)
        else:
            pending.append((file_path, rel_path, file_sha))

    return pending, skipped


def extract_json_records(payload: Any) -> list[dict[str, Any]]:
    """Extract a flat list of record dicts from a JSON list or wrapper object."""
    if isinstance(payload, list):
        return [dict(item) for item in payload]
    if isinstance(payload, dict):
        for key in ("records", "data"):
            wrapped = payload.get(key)
            if isinstance(wrapped, list):
                return [dict(item) for item in wrapped]
        return [dict(payload)]
    raise ValueError(f"Unsupported JSON payload type for Bronze ingestion: {type(payload)!r}")


def _attach_metadata(
    record: dict[str, Any],
    run_id: str,
    ingested_at_utc: str,
    source_file: str,
    file_sha256: str,
    source_system: str,
) -> dict[str, Any]:
    """Return a copy of a raw record with standard Bronze ingestion metadata."""
    enriched = dict(record)
    enriched["_ingest_run_id"] = run_id
    enriched["_ingested_at_utc"] = ingested_at_utc
    enriched["_source_file"] = source_file
    enriched["_file_sha256"] = file_sha256
    enriched["_source_system"] = source_system
    return enriched


def load_json_records_from_files(
    pending_files: list[tuple[Path, str, str]],
    run_id: str,
    ingested_at_utc: str,
    source_name: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load JSON files into metadata-tagged record dicts without altering raw fields."""
    all_records: list[dict[str, Any]] = []
    file_row_counts: dict[str, int] = {}

    for file_path, rel_path, file_sha in pending_files:
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        records = extract_json_records(payload)
        for record in records:
            all_records.append(
                _attach_metadata(
                    record=record,
                    run_id=run_id,
                    ingested_at_utc=ingested_at_utc,
                    source_file=rel_path,
                    file_sha256=file_sha,
                    source_system=source_name,
                )
            )
        file_row_counts[rel_path] = len(records)

    return all_records, file_row_counts


def fetch_work_order_page_with_retry(
    page_path: Path,
    max_retries: int = 5,
    base_backoff_sec: float = 0.25,
    simulated_failures_when_flagged: int = 1,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Read a work order JSON page, simulating HTTP 429 backoff when flagged."""
    path = Path(page_path)
    with path.open("r", encoding="utf-8") as handle:
        payload: dict[str, Any] = json.load(handle)

    simulate_429 = bool(payload.get("simulate_http_429", False))
    remaining_failures = simulated_failures_when_flagged if simulate_429 else 0
    retries = 0
    recoveries = 0

    for attempt in range(max_retries + 1):
        if remaining_failures > 0:
            remaining_failures -= 1
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Simulated HTTP 429 exhausted max_retries={max_retries} for {path}"
                )
            retries += 1
            delay = base_backoff_sec * (2**attempt)
            logger.warning(
                "HTTP 429 simulated for %s (attempt %d/%d); retrying in %.3fs",
                path.name,
                attempt + 1,
                max_retries,
                delay,
            )
            if delay > 0:
                sleep_fn(delay)
            continue

        if simulate_429 and retries > 0:
            recoveries = 1
            logger.info(
                "Recovered from simulated HTTP 429 for %s after %d retry(ies)",
                path.name,
                retries,
            )
        records = extract_json_records(payload)
        return {
            "page_path": str(path),
            "records": records,
            "record_count": len(records),
            "simulate_http_429": simulate_429,
            "http_429_retries": retries,
            "http_429_recoveries": recoveries,
        }

    raise RuntimeError(
        f"Simulated HTTP 429 exhausted max_retries={max_retries} for {path}"
    )


def load_work_order_pages_with_retry(
    pending_files: list[tuple[Path, str, str]],
    max_retries: int = 5,
    base_backoff_sec: float = 0.25,
    simulated_failures_when_flagged: int = 1,
    sleep_fn: Callable[[float], None] = time.sleep,
    run_id: str | None = None,
    ingested_at_utc: str | None = None,
    source_name: str = "field_work_orders_api",
) -> dict[str, Any]:
    """Load paginated work order JSON files with bounded HTTP 429 retry tracking."""
    timestamp = ingested_at_utc or utc_now_iso()
    all_records: list[dict[str, Any]] = []
    file_row_counts: dict[str, int] = {}
    flagged_pages: list[str] = []
    total_retries = 0
    total_recoveries = 0

    for file_path, rel_path, file_sha in pending_files:
        page_result = fetch_work_order_page_with_retry(
            page_path=file_path,
            max_retries=max_retries,
            base_backoff_sec=base_backoff_sec,
            simulated_failures_when_flagged=simulated_failures_when_flagged,
            sleep_fn=sleep_fn,
        )
        records = page_result["records"]
        if run_id is not None:
            records = [
                _attach_metadata(
                    record=record,
                    run_id=run_id,
                    ingested_at_utc=timestamp,
                    source_file=rel_path,
                    file_sha256=file_sha,
                    source_system=source_name,
                )
                for record in records
            ]
        all_records.extend(records)
        file_row_counts[rel_path] = page_result["record_count"]
        total_retries += page_result["http_429_retries"]
        total_recoveries += page_result["http_429_recoveries"]
        if page_result["simulate_http_429"]:
            flagged_pages.append(rel_path)

    return {
        "records": all_records,
        "file_row_counts": file_row_counts,
        "http_429_retries": total_retries,
        "http_429_recoveries": total_recoveries,
        "flagged_pages": flagged_pages,
    }


def _records_to_spark_df(spark: SparkSession, records: list[dict[str, Any]]) -> DataFrame:
    """Convert raw record dicts to a Spark DataFrame via JSON strings."""
    json_lines = [json.dumps(record) for record in records]
    rdd = spark.sparkContext.parallelize(json_lines)
    return spark.read.json(rdd)


def _read_csv_files_to_spark_df(
    spark: SparkSession,
    pending_files: list[tuple[Path, str, str]],
    run_id: str,
    ingested_at_utc: str,
    source_name: str,
) -> tuple[DataFrame | None, dict[str, int]]:
    """Read raw CSV files as strings and union by name to preserve schema drift."""
    from pyspark.sql import functions as F

    combined_df: DataFrame | None = None
    file_row_counts: dict[str, int] = {}

    for file_path, rel_path, file_sha in pending_files:
        df = (
            spark.read.option("header", "true")
            .option("inferSchema", "false")
            .csv(str(file_path))
        )
        row_count = df.count()
        file_row_counts[rel_path] = row_count
        if row_count == 0:
            continue
        tagged_df = (
            df.withColumn("_ingest_run_id", F.lit(run_id))
            .withColumn("_ingested_at_utc", F.lit(ingested_at_utc))
            .withColumn("_source_file", F.lit(rel_path))
            .withColumn("_file_sha256", F.lit(file_sha))
            .withColumn("_source_system", F.lit(source_name))
        )
        combined_df = (
            tagged_df
            if combined_df is None
            else combined_df.unionByName(tagged_df, allowMissingColumns=True)
        )

    return combined_df, file_row_counts


def ingest_source_to_bronze(
    spark: SparkSession,
    paths: LakehousePaths,
    source_name: str,
    source_cfg: dict[str, Any],
    watermarks: dict[str, Any],
    run_id: str,
    config: dict[str, Any] | None = None,
    base_backoff_sec: float | None = None,
) -> dict[str, Any]:
    """Ingest one configured source into its immutable Bronze Delta table."""
    started_at = utc_now_iso()
    pending, skipped = plan_pending_files(paths, source_name, source_cfg, watermarks)

    if not pending:
        return build_audit_record(
            run_id=run_id,
            stage="bronze",
            source_name=source_name,
            status="SKIPPED",
            files_processed=0,
            files_skipped=len(skipped),
            rows_ingested=0,
            http_429_retries=0,
            http_429_recoveries=0,
            started_at_utc=started_at,
            finished_at_utc=utc_now_iso(),
        )

    source_format = source_cfg["format"]
    ingested_at = utc_now_iso()
    http_429_retries = 0
    http_429_recoveries = 0
    bronze_df: DataFrame | None = None
    file_row_counts: dict[str, int] = {}

    if source_format == "csv":
        bronze_df, file_row_counts = _read_csv_files_to_spark_df(
            spark=spark,
            pending_files=pending,
            run_id=run_id,
            ingested_at_utc=ingested_at,
            source_name=source_name,
        )
    elif source_format == "json":
        records, file_row_counts = load_json_records_from_files(
            pending_files=pending,
            run_id=run_id,
            ingested_at_utc=ingested_at,
            source_name=source_name,
        )
        if records:
            bronze_df = _records_to_spark_df(spark, records)
    elif source_format == "json_pages":
        cfg = config if config is not None else load_config()
        mock_cfg = cfg.get("mock_api", {})
        max_retries = int(mock_cfg.get("max_retries", 5))
        backoff_sec = (
            float(base_backoff_sec)
            if base_backoff_sec is not None
            else float(mock_cfg.get("backoff_base_seconds", 0.25))
        )
        page_bundle = load_work_order_pages_with_retry(
            pending_files=pending,
            max_retries=max_retries,
            base_backoff_sec=backoff_sec,
            run_id=run_id,
            ingested_at_utc=ingested_at,
            source_name=source_name,
        )
        file_row_counts = page_bundle["file_row_counts"]
        http_429_retries = page_bundle["http_429_retries"]
        http_429_recoveries = page_bundle["http_429_recoveries"]
        if page_bundle["records"]:
            bronze_df = _records_to_spark_df(spark, page_bundle["records"])
    else:
        raise ValueError(f"Unsupported source format '{source_format}' for '{source_name}'")

    total_rows = sum(file_row_counts.values())
    if bronze_df is not None and total_rows > 0:
        bronze_path = paths.bronze_table_path(source_cfg["bronze_table"])
        (
            bronze_df.write.format("delta")
            .mode("append")
            .option("mergeSchema", "true")
            .save(str(bronze_path))
        )

    # Persist watermarks only after the Delta write has succeeded.
    for _, rel_path, file_sha in pending:
        record_file_watermark(
            watermarks=watermarks,
            source_name=source_name,
            relative_path=rel_path,
            file_sha256=file_sha,
            row_count=file_row_counts.get(rel_path, 0),
            run_id=run_id,
            ingested_at_utc=ingested_at,
        )
    save_watermarks(paths.watermarks_file, watermarks)

    return build_audit_record(
        run_id=run_id,
        stage="bronze",
        source_name=source_name,
        status="SUCCESS",
        files_processed=len(pending),
        files_skipped=len(skipped),
        rows_ingested=total_rows,
        http_429_retries=http_429_retries,
        http_429_recoveries=http_429_recoveries,
        started_at_utc=started_at,
        finished_at_utc=utc_now_iso(),
    )


def run_bronze_ingestion(
    spark: SparkSession,
    paths: LakehousePaths,
    config: dict[str, Any] | None = None,
    source_names: list[str] | None = None,
    run_id: str | None = None,
    base_backoff_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Run metadata-driven Bronze ingestion across enabled sources and write audit logs."""
    cfg = config if config is not None else load_config()
    enabled_sources = get_enabled_sources(cfg)
    if source_names is not None:
        unknown = [name for name in source_names if name not in enabled_sources]
        if unknown:
            raise KeyError(f"Unknown or disabled source(s): {unknown}")
        selected_sources = {name: enabled_sources[name] for name in source_names}
    else:
        selected_sources = enabled_sources

    active_run_id = run_id or generate_run_id(prefix="bronze")
    watermarks = load_watermarks(paths.watermarks_file)
    audit_records: list[dict[str, Any]] = []

    for source_name, source_cfg in selected_sources.items():
        source_started_at = utc_now_iso()
        try:
            audit_record = ingest_source_to_bronze(
                spark=spark,
                paths=paths,
                source_name=source_name,
                source_cfg=source_cfg,
                watermarks=watermarks,
                run_id=active_run_id,
                config=cfg,
                base_backoff_sec=base_backoff_sec,
            )
            audit_records.append(audit_record)
        except Exception as exc:
            audit_records.append(
                build_audit_record(
                    run_id=active_run_id,
                    stage="bronze",
                    source_name=source_name,
                    status="FAILED",
                    files_processed=0,
                    files_skipped=0,
                    rows_ingested=0,
                    http_429_retries=0,
                    http_429_recoveries=0,
                    started_at_utc=source_started_at,
                    finished_at_utc=utc_now_iso(),
                    error_message=str(exc),
                )
            )
            write_audit_records(audit_records, paths.pipeline_audit_table, spark=spark)
            raise

    write_audit_records(audit_records, paths.pipeline_audit_table, spark=spark)
    return audit_records
