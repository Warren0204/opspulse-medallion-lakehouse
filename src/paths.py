"""Centralized Google Drive Lakehouse path management for OpsPulse."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/opspulse_lakehouse"
SILVER_QUARANTINE_TABLE = "silver_quarantine"


@dataclass(frozen=True)
class LakehousePaths:
    """Resolved directory and file paths for the OpsPulse Medallion Lakehouse."""

    root: Path
    raw: Path
    control: Path
    delta_bronze: Path
    delta_silver: Path
    delta_gold: Path
    gold_exports: Path

    @classmethod
    def from_base(cls, base_dir: str | Path | None = None) -> LakehousePaths:
        """Build paths from explicit base_dir, OPSPULSE_BASE_DIR env var, or Drive root."""
        resolved_root = Path(
            base_dir or os.environ.get("OPSPULSE_BASE_DIR", DEFAULT_DRIVE_ROOT)
        )
        return cls(
            root=resolved_root,
            raw=resolved_root / "raw",
            control=resolved_root / "control",
            delta_bronze=resolved_root / "delta" / "bronze",
            delta_silver=resolved_root / "delta" / "silver",
            delta_gold=resolved_root / "delta" / "gold",
            gold_exports=resolved_root / "gold_exports",
        )

    def ensure_directories(self) -> LakehousePaths:
        """Create all required Lakehouse directories on persistent storage."""
        directories = [
            self.root,
            self.raw,
            self.raw / "api_cache",
            self.raw / "erp_job_invoices",
            self.raw / "field_work_orders_api",
            self.raw / "subcontractor_timesheets",
            self.control,
            self.delta_bronze,
            self.delta_silver,
            self.delta_gold,
            self.gold_exports,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        return self

    def raw_source_dir(self, subdir: str) -> Path:
        """Return raw landing folder for a specific source."""
        return self.raw / subdir

    def bronze_table_path(self, table_name: str) -> Path:
        """Return Delta path for a Bronze table."""
        return self.delta_bronze / table_name

    def silver_table_path(self, table_name: str) -> Path:
        """Return Delta path for a Silver table."""
        return self.delta_silver / table_name

    def gold_table_path(self, table_name: str) -> Path:
        """Return Delta path for a Gold table."""
        return self.delta_gold / table_name

    def gold_export_path(self, table_name: str) -> Path:
        """Return coalesced Parquet export path for Power BI consumption."""
        return self.gold_exports / f"{table_name}.parquet"

    def gold_artifact_path(self, filename: str) -> Path:
        """Return artifact file path under gold_exports (e.g., charts)."""
        return self.gold_exports / filename

    @property
    def watermarks_file(self) -> Path:
        return self.control / "watermarks.json"

    @property
    def defects_manifest_file(self) -> Path:
        return self.control / "planted_defects_manifest.json"

    @property
    def pipeline_audit_table(self) -> Path:
        return self.control / "pipeline_run_audit"

    @property
    def analytics_audit_file(self) -> Path:
        return self.control / "analytics_run_audit.json"

    @property
    def reconciliation_report_file(self) -> Path:
        return self.control / "reconciliation_report.json"

    @property
    def silver_quarantine_table(self) -> Path:
        return self.silver_table_path(SILVER_QUARANTINE_TABLE)


def get_paths(
    base_dir: str | Path | None = None,
    create: bool = True,
) -> LakehousePaths:
    """Return LakehousePaths and optionally initialize all directories."""
    paths = LakehousePaths.from_base(base_dir=base_dir)
    if create:
        paths.ensure_directories()
    return paths
