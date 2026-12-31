"""SHA-256 hashing, atomic watermark registry, and pipeline audit helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

AUDIT_RECORD_FIELDS = (
    "run_id",
    "stage",
    "source_name",
    "status",
    "files_processed",
    "files_skipped",
    "rows_ingested",
    "http_429_retries",
    "http_429_recoveries",
    "started_at_utc",
    "finished_at_utc",
    "error_message",
)


def _normalize_rel_path(relative_path: str) -> str:
    """Normalize a relative file path to POSIX forward slashes."""
    return relative_path.replace("\\", "/")


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_run_id(prefix: str = "bronze") -> str:
    """Generate a unique run identifier with a UTC timestamp and short suffix."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}_{uuid.uuid4().hex[:8]}"


def compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute the deterministic lowercase hex SHA-256 hash of a file."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_watermarks(watermarks_path: Path) -> dict[str, Any]:
    """Load control/watermarks.json, returning an empty registry if missing."""
    path = Path(watermarks_path)
    if not path.exists():
        return {
            "schema_version": 1,
            "updated_at_utc": None,
            "sources": {},
        }
    with path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    data.setdefault("schema_version", 1)
    data.setdefault("updated_at_utc", None)
    data.setdefault("sources", {})
    return data


def save_watermarks(watermarks_path: Path, watermarks: dict[str, Any]) -> None:
    """Atomically write control/watermarks.json via temp file and os.replace."""
    path = Path(watermarks_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    watermarks["updated_at_utc"] = utc_now_iso()

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(watermarks, tmp_file, indent=2)
            tmp_file.write("\n")
            tmp_file.flush()
            try:
                os.fsync(tmp_file.fileno())
            except OSError:
                # Google Drive FUSE mounts in Colab may raise EINVAL on fsync.
                pass
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def is_file_ingested(
    watermarks: dict[str, Any],
    source_name: str,
    relative_path: str,
    file_sha256: str,
) -> bool:
    """Return True if relative_path and file_sha256 match a recorded watermark."""
    norm_path = _normalize_rel_path(relative_path)
    source_entry = watermarks.get("sources", {}).get(source_name, {})
    file_entry = source_entry.get("files", {}).get(norm_path)
    if not file_entry:
        return False
    return file_entry.get("sha256") == file_sha256


def record_file_watermark(
    watermarks: dict[str, Any],
    source_name: str,
    relative_path: str,
    file_sha256: str,
    row_count: int,
    run_id: str,
    ingested_at_utc: str | None = None,
) -> dict[str, Any]:
    """Record a successfully ingested file's watermark metadata in memory."""
    norm_path = _normalize_rel_path(relative_path)
    timestamp = ingested_at_utc or utc_now_iso()
    sources = watermarks.setdefault("sources", {})
    source_entry = sources.setdefault(
        source_name,
        {
            "last_run_id": None,
            "last_ingested_at_utc": None,
            "total_files_tracked": 0,
            "files": {},
        },
    )
    files = source_entry.setdefault("files", {})
    files[norm_path] = {
        "relative_path": norm_path,
        "sha256": file_sha256,
        "row_count": int(row_count),
        "run_id": run_id,
        "ingested_at_utc": timestamp,
    }
    source_entry["last_run_id"] = run_id
    source_entry["last_ingested_at_utc"] = timestamp
    source_entry["total_files_tracked"] = len(files)
    return watermarks


def build_audit_record(
    run_id: str,
    source_name: str,
    status: str,
    files_processed: int,
    files_skipped: int,
    rows_ingested: int,
    stage: str = "bronze",
    http_429_retries: int = 0,
    http_429_recoveries: int = 0,
    started_at_utc: str | None = None,
    finished_at_utc: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    """Build a standardized pipeline run audit dictionary."""
    now_iso = utc_now_iso()
    return {
        "run_id": str(run_id),
        "stage": str(stage),
        "source_name": str(source_name),
        "status": str(status),
        "files_processed": int(files_processed),
        "files_skipped": int(files_skipped),
        "rows_ingested": int(rows_ingested),
        "http_429_retries": int(http_429_retries),
        "http_429_recoveries": int(http_429_recoveries),
        "started_at_utc": str(started_at_utc or now_iso),
        "finished_at_utc": str(finished_at_utc or now_iso),
        "error_message": None if error_message is None else str(error_message),
    }


def serialize_audit_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate and normalize audit records into canonical field order."""
    int_fields = {
        "files_processed",
        "files_skipped",
        "rows_ingested",
        "http_429_retries",
        "http_429_recoveries",
    }
    serialized: list[dict[str, Any]] = []
    for record in records:
        missing = [field for field in AUDIT_RECORD_FIELDS if field not in record]
        if missing:
            raise ValueError(f"Audit record missing required fields: {missing}")
        normalized: dict[str, Any] = {}
        for field in AUDIT_RECORD_FIELDS:
            value = record[field]
            if field in int_fields:
                normalized[field] = int(value)
            elif field == "error_message":
                normalized[field] = None if value is None else str(value)
            else:
                normalized[field] = str(value)
        serialized.append(normalized)
    return serialized


def write_audit_records(
    records: list[dict[str, Any]],
    audit_table_path: Path,
    spark: SparkSession | None = None,
) -> list[dict[str, Any]]:
    """Serialize audit records and append them to the Delta audit table when spark is given."""
    serialized = serialize_audit_records(records)
    if spark is None or not serialized:
        return serialized

    from pyspark.sql.types import LongType, StringType, StructField, StructType

    schema = StructType(
        [
            StructField("run_id", StringType(), False),
            StructField("stage", StringType(), False),
            StructField("source_name", StringType(), False),
            StructField("status", StringType(), False),
            StructField("files_processed", LongType(), False),
            StructField("files_skipped", LongType(), False),
            StructField("rows_ingested", LongType(), False),
            StructField("http_429_retries", LongType(), False),
            StructField("http_429_recoveries", LongType(), False),
            StructField("started_at_utc", StringType(), False),
            StructField("finished_at_utc", StringType(), False),
            StructField("error_message", StringType(), True),
        ]
    )

    df = spark.createDataFrame(serialized, schema=schema)
    (
        df.write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .save(str(audit_table_path))
    )
    return serialized
