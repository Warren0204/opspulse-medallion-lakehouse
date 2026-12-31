"""Unit tests for SHA-256 hashing, atomic watermarks, and audit helpers."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest

from src.utils.audit import (
    AUDIT_RECORD_FIELDS,
    build_audit_record,
    compute_file_sha256,
    is_file_ingested,
    load_watermarks,
    record_file_watermark,
    save_watermarks,
    serialize_audit_records,
    write_audit_records,
)


def test_compute_file_sha256_deterministic_and_sensitive(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("id,val\n1,100\n", encoding="utf-8")

    h1 = compute_file_sha256(sample)
    h2 = compute_file_sha256(sample)
    assert h1 == h2
    assert len(h1) == 64

    sample.write_text("id,val\n1,101\n", encoding="utf-8")
    h3 = compute_file_sha256(sample)
    assert h3 != h1


def test_watermarks_load_save_skip_and_changed_detection(tmp_path: Path) -> None:
    wm_path = tmp_path / "control" / "watermarks.json"
    wm = load_watermarks(wm_path)
    assert wm["sources"] == {}
    assert not is_file_ingested(wm, "erp_job_invoices", "erp_job_invoices/invoices_2025_01.csv", "abc")

    record_file_watermark(
        watermarks=wm,
        source_name="erp_job_invoices",
        relative_path=r"erp_job_invoices\invoices_2025_01.csv",
        file_sha256="a" * 64,
        row_count=244,
        run_id="bronze_test_001",
    )
    save_watermarks(wm_path, wm)
    assert wm_path.exists()
    leftover_tmps = list(wm_path.parent.glob("*.tmp"))
    assert leftover_tmps == []

    reloaded = load_watermarks(wm_path)
    assert reloaded["updated_at_utc"] is not None
    assert reloaded["sources"]["erp_job_invoices"]["total_files_tracked"] == 1
    assert is_file_ingested(
        reloaded,
        "erp_job_invoices",
        "erp_job_invoices/invoices_2025_01.csv",
        "a" * 64,
    )
    # Windows backslash lookup matches normalized POSIX key.
    assert is_file_ingested(
        reloaded,
        "erp_job_invoices",
        r"erp_job_invoices\invoices_2025_01.csv",
        "a" * 64,
    )
    # Changed SHA-256 must trigger re-ingestion.
    assert not is_file_ingested(
        reloaded,
        "erp_job_invoices",
        "erp_job_invoices/invoices_2025_01.csv",
        "b" * 64,
    )


def test_save_watermarks_tolerates_fsync_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wm_path = tmp_path / "control" / "watermarks.json"
    wm = load_watermarks(wm_path)

    def fake_fsync(_fd: int) -> None:
        raise OSError(errno.EINVAL, "Invalid argument on FUSE mount")

    monkeypatch.setattr(os, "fsync", fake_fsync)
    save_watermarks(wm_path, wm)

    loaded = json.loads(wm_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == 1
    assert loaded["updated_at_utc"] is not None


def test_audit_record_structure_and_serialization(tmp_path: Path) -> None:
    rec = build_audit_record(
        run_id="bronze_run_1",
        source_name="field_work_orders_api",
        status="SUCCESS",
        files_processed=70,
        files_skipped=0,
        rows_ingested=3300,
        http_429_retries=14,
        http_429_recoveries=14,
    )
    assert tuple(rec.keys()) == AUDIT_RECORD_FIELDS
    assert rec["stage"] == "bronze"
    assert rec["error_message"] is None

    serialized = serialize_audit_records([rec])
    assert json.loads(json.dumps(serialized)) == serialized

    written = write_audit_records([rec], tmp_path / "pipeline_run_audit", spark=None)
    assert written == serialized

    with pytest.raises(ValueError, match="missing required fields"):
        serialize_audit_records([{"run_id": "incomplete"}])
