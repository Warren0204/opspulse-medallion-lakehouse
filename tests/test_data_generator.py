"""Unit tests for deterministic synthetic data generation and planted defects."""

from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.data_generator import generate_all_sources
from src.paths import get_paths


def test_generate_all_sources_full_year(tmp_path: Path) -> None:
    paths = get_paths(tmp_path, create=True)
    manifest = generate_all_sources(paths)
    defects = manifest["planted_defects"]

    assert manifest["seed"] == 42
    assert manifest["reference_counts"]["projects"] == 24
    assert manifest["reference_counts"]["crews"] == 20
    assert manifest["reference_counts"]["crew_rate_history_rows"] == 40
    assert len(defects) == 6

    assert defects["1_schema_drift"]["affected_file_count"] == 11
    assert defects["2_api_429_and_overlap"]["http_429_page_count"] == 14
    assert defects["3_cross_batch_duplicates"]["total_duplicates"] == 55
    assert defects["4_orphan_foreign_keys"]["orphan_invoice_count"] == 24
    assert defects["5_domain_null_status_corruption"]["null_invoice_id_count"] == 12
    assert defects["5_domain_null_status_corruption"]["negative_hours_count"] == 12
    assert defects["5_domain_null_status_corruption"]["impossible_hours_count"] == 12
    assert (
        defects["6_scd2_rate_hike_and_late_june"][
            "late_june_timesheets_in_july_count"
        ]
        == 15
    )

    manifest_file = paths.control / "planted_defects_manifest.json"
    assert manifest_file.exists()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["source_counts"] == manifest["source_counts"]


def test_generate_all_sources_deterministic(tmp_path: Path) -> None:
    p1 = get_paths(tmp_path / "run1", create=True)
    p2 = get_paths(tmp_path / "run2", create=True)

    m1 = generate_all_sources(p1, months=[1, 2])
    m2 = generate_all_sources(p2, months=[1, 2])

    assert m1["source_counts"] == m2["source_counts"]
    assert m1["planted_defects"] == m2["planted_defects"]
