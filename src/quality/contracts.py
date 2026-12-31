"""Pure-Python pandas + Pandera (lazy=True) contracts and drift normalization."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa

from src.paths import LakehousePaths
from src.utils.config_loader import get_source_config, load_config

BRONZE_SYSTEM_COLUMNS = (
    "_ingest_run_id",
    "_ingested_at_utc",
    "_source_file",
    "_file_sha256",
    "_source_system",
)

QUARANTINE_COLUMNS = (
    "_quarantine_record_id",
    "_quarantine_reason",
    "_failed_checks",
    "_quarantined_at_utc",
    "_ingest_run_id",
    "_source_system",
    "_raw_payload_json",
    "batch_month",
    "financial_impact_aud",
)

VALID_INVOICE_STATUSES = ("ISSUED", "PAID", "APPROVED")
GST_TRUE_VALUES = frozenset({"y", "yes", "1", "true"})
GST_FALSE_VALUES = frozenset({"n", "no", "0", "false"})
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

BOOLEAN_COLUMNS_BY_SOURCE: dict[str, tuple[str, ...]] = {
    "open_meteo_weather": (),
    "nager_au_holidays": ("is_national",),
    "erp_job_invoices": ("gst_flag",),
    "field_work_orders_api": ("weather_delay_flag",),
    "subcontractor_timesheets": (),
}

FINANCIAL_IMPACT_COLUMN_BY_SOURCE: dict[str, str] = {
    "erp_job_invoices": "total_aud",
    "field_work_orders_api": "actual_cost_aud",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_scalar_for_json(value: Any) -> Any:
    """Convert numpy/pandas scalars and NA values into JSON-safe Python primitives."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        return value.item()
    return value


def _clean_string_value(value: Any) -> str | None:
    """Normalize blank/NA values to None and strip surrounding whitespace."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text if text != "" else None


def _normalize_bool_value(value: Any) -> bool | None:
    """Normalize mixed boolean flags (Y/YES/1/true, N/NO/0/false) to bool or None."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    token = str(value).strip().lower()
    if token in GST_TRUE_VALUES:
        return True
    if token in GST_FALSE_VALUES:
        return False
    return None


def _is_non_empty_string_series(series: pd.Series) -> pd.Series:
    return series.map(lambda v: isinstance(v, str) and len(v) >= 1)


def _is_optional_string_series(series: pd.Series) -> pd.Series:
    return series.map(lambda v: v is None or pd.isna(v) or isinstance(v, str))


def _is_valid_iso_date_series(series: pd.Series) -> pd.Series:
    def _check_one(value: Any) -> bool:
        if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
            return False
        parsed = pd.to_datetime(value, format="%Y-%m-%d", errors="coerce")
        return bool(pd.notna(parsed))

    return series.map(_check_one)


def _build_raw_payload_json(row_dict: dict[str, Any]) -> str:
    """Serialize business columns only so quarantine IDs remain stable across runs."""
    business_payload = {
        key: _clean_scalar_for_json(val)
        for key, val in row_dict.items()
        if key not in BRONZE_SYSTEM_COLUMNS
    }
    return json.dumps(business_payload, sort_keys=True, separators=(",", ":"))


def _compute_quarantine_record_id(
    source_name: str,
    source_file: str,
    raw_payload_json: str,
    occurrence_idx: int,
) -> str:
    digest_input = f"{source_name}|{source_file}|{raw_payload_json}|{occurrence_idx}"
    return hashlib.sha256(digest_input.encode("utf-8")).hexdigest()


def load_valid_project_ids(paths: LakehousePaths) -> set[str]:
    """Load valid project_id values from raw/reference/projects.csv."""
    projects_path = paths.raw_source_dir("reference") / "projects.csv"
    if not projects_path.exists():
        raise FileNotFoundError(f"Reference projects file not found: {projects_path}")
    valid_ids: set[str] = set()
    with projects_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pid = (row.get("project_id") or "").strip()
            if pid:
                valid_ids.add(pid)
    return valid_ids


def _clean_string_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    for col in columns:
        if col in df.columns:
            df[col] = df[col].map(_clean_string_value).astype(object)


def _coerce_numeric_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")


def _normalize_bool_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    for col in columns:
        if col in df.columns:
            df[col] = df[col].map(_normalize_bool_value).astype(object)


def normalize_timesheets_schema_drift(
    df: pd.DataFrame,
    source_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Coalesce Month 2+ schema drift aliases (logged_hrs -> hours_worked)."""
    cfg = (
        source_cfg
        if source_cfg is not None
        else get_source_config("subcontractor_timesheets")
    )
    aliases: dict[str, str] = cfg.get("column_aliases", {"logged_hrs": "hours_worked"})
    out = df.copy()

    string_cols = (
        "timesheet_id",
        "work_order_id",
        "project_id",
        "crew_id",
        "region_code",
        "work_date",
        "batch_month",
        "submitted_at_utc",
        "field_notes",
    )
    _clean_string_columns(out, string_cols)

    for alias_col, canonical_col in aliases.items():
        if alias_col not in out.columns:
            continue
        alias_numeric = pd.to_numeric(
            out[alias_col].map(_clean_string_value), errors="coerce"
        ).astype("float64")
        if canonical_col in out.columns:
            canonical_numeric = pd.to_numeric(
                out[canonical_col].map(_clean_string_value), errors="coerce"
            ).astype("float64")
            out[canonical_col] = canonical_numeric.combine_first(alias_numeric).astype(
                "float64"
            )
        else:
            out[canonical_col] = alias_numeric
        out = out.drop(columns=[alias_col])

    if "field_notes" not in out.columns:
        out["field_notes"] = pd.Series([None] * len(out), index=out.index, dtype=object)

    _coerce_numeric_columns(out, ("hours_worked", "overtime_hours"))
    return out


def normalize_source_dataframe(
    source_name: str,
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply source-specific schema drift, string, boolean, and numeric normalization."""
    cfg = config if config is not None else load_config()
    source_cfg = get_source_config(source_name, config=cfg)

    if source_name == "subcontractor_timesheets":
        return normalize_timesheets_schema_drift(df, source_cfg=source_cfg)

    out = df.copy()
    if source_name == "open_meteo_weather":
        _clean_string_columns(
            out,
            ("weather_date", "region_code", "city", "state_iso", "ingested_at_utc", "source_mode"),
        )
        _coerce_numeric_columns(out, ("precipitation_mm", "wind_speed_max_kmh", "temp_max_c"))
    elif source_name == "nager_au_holidays":
        _clean_string_columns(
            out,
            (
                "holiday_date",
                "region_code",
                "state_iso",
                "holiday_name",
                "holiday_types",
                "ingested_at_utc",
                "source_mode",
            ),
        )
        _normalize_bool_columns(out, ("is_national",))
    elif source_name == "erp_job_invoices":
        _clean_string_columns(
            out,
            (
                "invoice_id",
                "project_id",
                "region_code",
                "invoice_date",
                "due_date",
                "batch_month",
                "invoice_status",
                "updated_at_utc",
            ),
        )
        _normalize_bool_columns(out, ("gst_flag",))
        _coerce_numeric_columns(out, ("subtotal_aud", "gst_aud", "total_aud"))
    elif source_name == "field_work_orders_api":
        _clean_string_columns(
            out,
            (
                "work_order_id",
                "project_id",
                "crew_id",
                "region_code",
                "scheduled_date",
                "completed_date",
                "work_status",
                "updated_at_utc",
                "batch_month",
            ),
        )
        _normalize_bool_columns(out, ("weather_delay_flag",))
        _coerce_numeric_columns(out, ("estimated_cost_aud", "actual_cost_aud"))
    else:
        raise KeyError(f"Unsupported source for normalization: '{source_name}'")

    return out


def _required_string_column(checks: list[pa.Check] | None = None) -> pa.Column:
    base_checks = [
        pa.Check(
            _is_non_empty_string_series,
            element_wise=False,
            name="non_empty_str",
            error="non_empty_str",
        )
    ]
    if checks:
        base_checks.extend(checks)
    return pa.Column(object, nullable=False, checks=base_checks)


def _optional_string_column(checks: list[pa.Check] | None = None) -> pa.Column:
    base_checks = [
        pa.Check(
            _is_optional_string_series,
            element_wise=False,
            name="optional_str",
            error="optional_str",
        )
    ]
    if checks:
        base_checks.extend(checks)
    return pa.Column(object, nullable=True, checks=base_checks)


def _required_iso_date_column() -> pa.Column:
    return pa.Column(
        object,
        nullable=False,
        checks=[
            pa.Check(
                _is_valid_iso_date_series,
                element_wise=False,
                name="valid_iso_date",
                error="valid_iso_date",
            )
        ],
    )


def _optional_iso_date_column() -> pa.Column:
    return pa.Column(
        object,
        nullable=True,
        checks=[
            pa.Check(
                _is_valid_iso_date_series,
                element_wise=False,
                name="valid_iso_date",
                error="valid_iso_date",
            )
        ],
    )


def _required_bool_column(valid_flags: list[bool]) -> pa.Column:
    return pa.Column(
        object,
        nullable=False,
        checks=[
            pa.Check.isin(
                valid_flags,
                name="valid_bool_flag",
                error="valid_bool_flag",
            )
        ],
    )


def build_source_contract(
    source_name: str,
    config: dict[str, Any] | None = None,
    valid_project_ids: set[str] | None = None,
    valid_work_order_ids: set[str] | None = None,
) -> pa.DataFrameSchema:
    """Build the Pandera DataFrameSchema contract for a configured source."""
    cfg = config if config is not None else load_config()
    get_source_config(source_name, config=cfg)

    hubs = cfg["hubs"]
    valid_regions = sorted({h["region_code"] for h in hubs})
    valid_states = sorted({h["state_iso"] for h in hubs})
    quality_cfg = cfg["quality"]
    valid_wo_statuses = list(quality_cfg["valid_work_order_statuses"])
    valid_gst_flags = [bool(flag) for flag in quality_cfg.get("valid_gst_flags", [True, False])]
    hours_min = float(quality_cfg["hours_worked_min"])
    hours_max = float(quality_cfg["hours_worked_max"])

    if source_name == "open_meteo_weather":
        return pa.DataFrameSchema(
            {
                "weather_date": _required_iso_date_column(),
                "region_code": _required_string_column(
                    [
                        pa.Check.isin(
                            valid_regions,
                            name="valid_region_code",
                            error="valid_region_code",
                        )
                    ]
                ),
                "city": _required_string_column(),
                "state_iso": _required_string_column(
                    [
                        pa.Check.isin(
                            valid_states,
                            name="valid_state_iso",
                            error="valid_state_iso",
                        )
                    ]
                ),
                "precipitation_mm": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.ge(
                            0.0,
                            name="non_negative_precipitation",
                            error="non_negative_precipitation",
                        )
                    ],
                ),
                "wind_speed_max_kmh": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.ge(
                            0.0,
                            name="non_negative_wind",
                            error="non_negative_wind",
                        )
                    ],
                ),
                "temp_max_c": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.in_range(
                            -20.0,
                            60.0,
                            name="valid_temp_range",
                            error="valid_temp_range",
                        )
                    ],
                ),
                "ingested_at_utc": _optional_string_column(),
                "source_mode": _optional_string_column(),
            },
            strict=False,
            coerce=False,
        )

    if source_name == "nager_au_holidays":
        return pa.DataFrameSchema(
            {
                "holiday_date": _required_iso_date_column(),
                "region_code": _required_string_column(
                    [
                        pa.Check.isin(
                            valid_regions,
                            name="valid_region_code",
                            error="valid_region_code",
                        )
                    ]
                ),
                "state_iso": _required_string_column(
                    [
                        pa.Check.isin(
                            valid_states,
                            name="valid_state_iso",
                            error="valid_state_iso",
                        )
                    ]
                ),
                "holiday_name": _required_string_column(),
                "is_national": _required_bool_column([True, False]),
                "holiday_types": _optional_string_column(),
                "ingested_at_utc": _optional_string_column(),
                "source_mode": _optional_string_column(),
            },
            strict=False,
            coerce=False,
        )

    if source_name == "erp_job_invoices":
        project_checks = (
            [
                pa.Check.isin(
                    sorted(valid_project_ids),
                    name="orphan_project_id",
                    error="orphan_project_id",
                )
            ]
            if valid_project_ids is not None
            else []
        )
        return pa.DataFrameSchema(
            {
                "invoice_id": _required_string_column(),
                "project_id": _required_string_column(project_checks),
                "region_code": _required_string_column(
                    [
                        pa.Check.isin(
                            valid_regions,
                            name="valid_region_code",
                            error="valid_region_code",
                        )
                    ]
                ),
                "invoice_date": _required_iso_date_column(),
                "due_date": _required_iso_date_column(),
                "batch_month": _required_string_column(),
                "subtotal_aud": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.gt(
                            0.0,
                            name="positive_subtotal_aud",
                            error="positive_subtotal_aud",
                        )
                    ],
                ),
                "gst_flag": _required_bool_column(valid_gst_flags),
                "gst_aud": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.ge(
                            0.0,
                            name="non_negative_gst_aud",
                            error="non_negative_gst_aud",
                        )
                    ],
                ),
                "total_aud": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.gt(
                            0.0,
                            name="positive_total_aud",
                            error="positive_total_aud",
                        )
                    ],
                ),
                "invoice_status": _required_string_column(
                    [
                        pa.Check.isin(
                            list(VALID_INVOICE_STATUSES),
                            name="valid_invoice_status",
                            error="valid_invoice_status",
                        )
                    ]
                ),
                "updated_at_utc": _required_string_column(),
            },
            strict=False,
            coerce=False,
        )

    if source_name == "field_work_orders_api":
        project_checks = (
            [
                pa.Check.isin(
                    sorted(valid_project_ids),
                    name="orphan_project_id",
                    error="orphan_project_id",
                )
            ]
            if valid_project_ids is not None
            else []
        )
        return pa.DataFrameSchema(
            {
                "work_order_id": _required_string_column(),
                "project_id": _required_string_column(project_checks),
                "crew_id": _required_string_column(),
                "region_code": _required_string_column(
                    [
                        pa.Check.isin(
                            valid_regions,
                            name="valid_region_code",
                            error="valid_region_code",
                        )
                    ]
                ),
                "scheduled_date": _required_iso_date_column(),
                "completed_date": _optional_iso_date_column(),
                "work_status": _required_string_column(
                    [
                        pa.Check.isin(
                            valid_wo_statuses,
                            name="valid_work_order_status",
                            error="valid_work_order_status",
                        )
                    ]
                ),
                "estimated_cost_aud": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.gt(
                            0.0,
                            name="positive_estimated_cost",
                            error="positive_estimated_cost",
                        )
                    ],
                ),
                "actual_cost_aud": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.gt(
                            0.0,
                            name="positive_actual_cost",
                            error="positive_actual_cost",
                        )
                    ],
                ),
                "weather_delay_flag": _required_bool_column([True, False]),
                "updated_at_utc": _required_string_column(),
                "batch_month": _required_string_column(),
            },
            strict=False,
            coerce=False,
        )

    if source_name == "subcontractor_timesheets":
        project_checks = (
            [
                pa.Check.isin(
                    sorted(valid_project_ids),
                    name="orphan_project_id",
                    error="orphan_project_id",
                )
            ]
            if valid_project_ids is not None
            else []
        )
        wo_checks = (
            [
                pa.Check.isin(
                    sorted(valid_work_order_ids),
                    name="orphan_work_order_id",
                    error="orphan_work_order_id",
                )
            ]
            if valid_work_order_ids is not None
            else []
        )
        return pa.DataFrameSchema(
            {
                "timesheet_id": _required_string_column(),
                "work_order_id": _required_string_column(wo_checks),
                "project_id": _required_string_column(project_checks),
                "crew_id": _required_string_column(),
                "region_code": _required_string_column(
                    [
                        pa.Check.isin(
                            valid_regions,
                            name="valid_region_code",
                            error="valid_region_code",
                        )
                    ]
                ),
                "work_date": _required_iso_date_column(),
                "hours_worked": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.in_range(
                            hours_min,
                            hours_max,
                            name="valid_hours_worked_range",
                            error="valid_hours_worked_range",
                        )
                    ],
                ),
                "overtime_hours": pa.Column(
                    float,
                    nullable=False,
                    checks=[
                        pa.Check.in_range(
                            0.0,
                            hours_max,
                            name="valid_overtime_hours_range",
                            error="valid_overtime_hours_range",
                        )
                    ],
                ),
                "batch_month": _required_string_column(),
                "submitted_at_utc": _required_string_column(),
                "field_notes": _optional_string_column(),
            },
            strict=False,
            coerce=False,
        )

    raise KeyError(f"Unsupported source contract: '{source_name}'")


def _empty_quarantine_df() -> pd.DataFrame:
    return pd.DataFrame(columns=list(QUARANTINE_COLUMNS))


def _extract_financial_impact(source_name: str, row_dict: dict[str, Any]) -> float | None:
    impact_col = FINANCIAL_IMPACT_COLUMN_BY_SOURCE.get(source_name)
    if impact_col is None or impact_col not in row_dict:
        return None
    val = pd.to_numeric(row_dict.get(impact_col), errors="coerce")
    if pd.isna(val):
        return None
    return float(val)


def validate_and_split_dataframe(
    source_name: str,
    df: pd.DataFrame,
    run_id: str,
    config: dict[str, Any] | None = None,
    valid_project_ids: set[str] | None = None,
    valid_work_order_ids: set[str] | None = None,
    quarantined_at_utc: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Normalize, validate with Pandera lazy=True, and split valid vs quarantined rows."""
    cfg = config if config is not None else load_config()
    get_source_config(source_name, config=cfg)
    timestamp = quarantined_at_utc or _utc_now_iso()

    raw_df = df.reset_index(drop=True).copy()
    if raw_df.empty:
        norm_empty = normalize_source_dataframe(source_name, raw_df, config=cfg)
        summary = {
            "source_name": source_name,
            "rows_evaluated": 0,
            "rows_valid": 0,
            "rows_quarantined": 0,
            "check_failure_counts": {},
        }
        return norm_empty, _empty_quarantine_df(), summary

    raw_records = raw_df.to_dict(orient="records")
    norm_df = normalize_source_dataframe(source_name, raw_df, config=cfg)
    schema = build_source_contract(
        source_name=source_name,
        config=cfg,
        valid_project_ids=valid_project_ids,
        valid_work_order_ids=valid_work_order_ids,
    )

    row_failures: dict[int, set[str]] = {}
    check_failure_counts: dict[str, int] = {}

    try:
        schema.validate(norm_df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        failure_cases = exc.failure_cases
        for _, frow in failure_cases.iterrows():
            check_name = str(frow.get("check", "unknown_check"))
            col_name = frow.get("column")
            col_label = "dataframe" if pd.isna(col_name) else str(col_name)
            row_idx = frow.get("index")
            if check_name == "column_in_dataframe" or pd.isna(row_idx):
                raise ValueError(
                    f"Schema-level contract error for '{source_name}': "
                    f"column={col_label}, check={check_name}"
                ) from exc
            idx_int = int(row_idx)
            check_label = f"{col_label}:{check_name}"
            row_failures.setdefault(idx_int, set()).add(check_label)
            check_failure_counts[check_label] = check_failure_counts.get(check_label, 0) + 1

    failed_indices = sorted(row_failures.keys())
    failed_set = set(failed_indices)
    valid_mask = [idx not in failed_set for idx in range(len(norm_df))]
    valid_df = norm_df.loc[valid_mask].reset_index(drop=True).copy()

    for bool_col in BOOLEAN_COLUMNS_BY_SOURCE.get(source_name, ()):
        if bool_col in valid_df.columns and not valid_df.empty:
            valid_df[bool_col] = valid_df[bool_col].astype(bool)

    quarantine_rows: list[dict[str, Any]] = []
    if failed_indices:
        # Compute per-(source_name, source_file, raw_payload_json) occurrence ordinal
        # across the batch so identical duplicate corrupt rows get stable unique IDs.
        occurrence_counts: dict[tuple[str, str, str], int] = {}
        occurrence_by_idx: dict[int, tuple[str, str, str, int]] = {}
        for idx, rec in enumerate(raw_records):
            source_file = _clean_string_value(rec.get("_source_file")) or ""
            raw_payload_json = _build_raw_payload_json(rec)
            key = (source_name, source_file, raw_payload_json)
            occ = occurrence_counts.get(key, 0)
            occurrence_counts[key] = occ + 1
            if idx in failed_set:
                occurrence_by_idx[idx] = (source_name, source_file, raw_payload_json, occ)

        for idx in failed_indices:
            rec = raw_records[idx]
            src_name, src_file, raw_payload_json, occ = occurrence_by_idx[idx]
            checks_sorted = sorted(row_failures[idx])
            quarantine_rows.append(
                {
                    "_quarantine_record_id": _compute_quarantine_record_id(
                        source_name=src_name,
                        source_file=src_file,
                        raw_payload_json=raw_payload_json,
                        occurrence_idx=occ,
                    ),
                    "_quarantine_reason": checks_sorted[0],
                    "_failed_checks": json.dumps(checks_sorted),
                    "_quarantined_at_utc": timestamp,
                    "_ingest_run_id": str(run_id),
                    "_source_system": _clean_string_value(rec.get("_source_system")) or source_name,
                    "_raw_payload_json": raw_payload_json,
                    "batch_month": _clean_string_value(rec.get("batch_month")),
                    "financial_impact_aud": _extract_financial_impact(source_name, rec),
                }
            )

    quarantined_df = (
        pd.DataFrame(quarantine_rows, columns=list(QUARANTINE_COLUMNS))
        if quarantine_rows
        else _empty_quarantine_df()
    )

    summary = {
        "source_name": source_name,
        "rows_evaluated": int(len(raw_df)),
        "rows_valid": int(len(valid_df)),
        "rows_quarantined": int(len(quarantined_df)),
        "check_failure_counts": dict(sorted(check_failure_counts.items())),
    }
    return valid_df, quarantined_df, summary
