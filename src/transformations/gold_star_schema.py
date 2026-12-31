"""Gold Star Schema, SCD Type 2 crew rate history, and Parquet export layer."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.paths import LakehousePaths
from src.transformations.silver_merge import sanitize_dataframe_records
from src.utils.audit import (
    build_gold_audit_record,
    generate_run_id,
    utc_now_iso,
    write_audit_records,
)
from src.utils.config_loader import get_source_config, load_config

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession
    from pyspark.sql.types import StructType

GOLD_TABLES: tuple[str, ...] = (
    "dim_date",
    "dim_region",
    "dim_project",
    "dim_crew_scd2",
    "fact_job_financials",
    "fact_field_timesheets",
)

OPERATIONAL_EXPORT_TABLES: tuple[str, ...] = (
    "silver_quarantine",
    "pipeline_run_audit",
)

DIM_REGION_COLUMNS: tuple[str, ...] = (
    "region_sk",
    "region_code",
    "state_iso",
    "city",
    "country",
    "timezone",
    "latitude",
    "longitude",
    "rls_role_code",
)

DIM_DATE_COLUMNS: tuple[str, ...] = (
    "date_key",
    "full_date",
    "year",
    "quarter",
    "quarter_label",
    "month",
    "month_name",
    "year_month",
    "week_of_year",
    "day_of_month",
    "day_of_week",
    "day_name",
    "is_weekend",
    "au_fiscal_year",
    "au_fiscal_quarter",
    "is_au_public_holiday",
    "is_au_national_holiday",
    "holiday_region_count",
    "holiday_regions",
    "holiday_names",
)

DIM_PROJECT_COLUMNS: tuple[str, ...] = (
    "project_sk",
    "project_id",
    "project_name",
    "region_code",
    "city",
    "client_sector",
    "contract_value_aud",
    "budget_aud",
    "planned_margin_aud",
    "start_date",
    "planned_end_date",
    "status",
)

DIM_CREW_SCD2_COLUMNS: tuple[str, ...] = (
    "crew_sk",
    "crew_id",
    "crew_name",
    "region_code",
    "trade_specialty",
    "hourly_rate_aud",
    "effective_from",
    "effective_to",
    "is_current",
    "version_number",
    "rate_change_pct",
)

FACT_JOB_FINANCIALS_COLUMNS: tuple[str, ...] = (
    "financial_record_id",
    "record_type",
    "date_key",
    "region_sk",
    "project_sk",
    "event_date",
    "due_date",
    "completed_date",
    "batch_month",
    "invoice_id",
    "work_order_id",
    "invoice_status",
    "work_status",
    "gst_flag",
    "subtotal_aud",
    "gst_aud",
    "total_aud",
    "estimated_cost_aud",
    "actual_cost_aud",
    "cost_variance_aud",
    "gross_margin_aud",
    "weather_delay_flag",
    "is_region_public_holiday",
    "precipitation_mm",
    "wind_speed_max_kmh",
    "temp_max_c",
)

FACT_FIELD_TIMESHEETS_COLUMNS: tuple[str, ...] = (
    "timesheet_id",
    "work_order_id",
    "date_key",
    "region_sk",
    "project_sk",
    "crew_sk",
    "crew_id",
    "work_date",
    "batch_month",
    "submitted_at_utc",
    "crew_rate_version",
    "hourly_rate_aud",
    "hours_worked",
    "regular_hours",
    "overtime_hours",
    "labor_cost_aud",
    "is_late_arrival",
    "is_region_public_holiday",
    "precipitation_mm",
    "wind_speed_max_kmh",
    "temp_max_c",
    "field_notes",
)

ADDITIVE_CURRENCY_COLUMNS: tuple[str, ...] = (
    "subtotal_aud",
    "gst_aud",
    "total_aud",
    "estimated_cost_aud",
    "actual_cost_aud",
    "cost_variance_aud",
    "gross_margin_aud",
)

_TRUE_TOKENS = frozenset({"true", "1", "yes", "y"})
_FALSE_TOKENS = frozenset({"false", "0", "no", "n"})


def _to_bool(value: Any, field_name: str = "boolean") -> bool:
    """Convert bool or common string boolean representations strictly to bool."""
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise ValueError(f"Null value encountered for required boolean field '{field_name}'.")
    if isinstance(value, (int,)):
        if value in (0, 1):
            return bool(value)
    token = str(value).strip().lower()
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    raise ValueError(f"Invalid boolean value {value!r} for field '{field_name}'.")


def _clean_optional_str(value: Any) -> str | None:
    """Normalize blank or NA values to None and strip non-empty strings."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text if text else None


def _clean_required_str(value: Any, field_name: str) -> str:
    cleaned = _clean_optional_str(value)
    if cleaned is None:
        raise ValueError(f"Missing required string value for field '{field_name}'.")
    return cleaned


def load_reference_dataframe(paths: LakehousePaths, filename: str) -> pd.DataFrame:
    """Load a CSV reference table from raw/reference/ as strings without NA mangling."""
    file_path = paths.raw_source_dir("reference") / filename
    if not file_path.exists():
        raise FileNotFoundError(f"Reference file not found: {file_path}")
    return pd.read_csv(file_path, dtype=str, keep_default_na=False)


def build_dim_region(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Build deterministic dim_region from config/sources_config.json hubs."""
    cfg = config if config is not None else load_config()
    hubs = sorted(cfg["hubs"], key=lambda h: str(h["region_code"]).strip())
    if not hubs:
        raise ValueError("No operating hubs configured in sources_config.json.")

    rows: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    for sk, hub in enumerate(hubs, start=1):
        region_code = _clean_required_str(hub.get("region_code"), "region_code")
        if region_code in seen_codes:
            raise ValueError(f"Duplicate region_code in config hubs: '{region_code}'.")
        seen_codes.add(region_code)
        rows.append(
            {
                "region_sk": int(sk),
                "region_code": region_code,
                "state_iso": _clean_required_str(hub.get("state_iso"), "state_iso"),
                "city": _clean_required_str(hub.get("city"), "city"),
                "country": "Australia",
                "timezone": _clean_required_str(hub.get("timezone"), "timezone"),
                "latitude": float(hub["latitude"]),
                "longitude": float(hub["longitude"]),
                "rls_role_code": region_code,
            }
        )

    df = pd.DataFrame(rows, columns=list(DIM_REGION_COLUMNS))
    df["region_sk"] = df["region_sk"].astype("int64")
    df["latitude"] = df["latitude"].astype("float64")
    df["longitude"] = df["longitude"].astype("float64")
    return df


def build_dim_date(
    holidays_df: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build full calendar spine enriched with AU fiscal calendar and public holidays."""
    cfg = config if config is not None else load_config()
    project_cfg = cfg["project"]
    start_dt = date.fromisoformat(str(project_cfg["start_date"]))
    end_dt = date.fromisoformat(str(project_cfg["end_date"]))
    if start_dt > end_dt:
        raise ValueError(f"Invalid date range: start_date {start_dt} > end_date {end_dt}.")

    holiday_summary: dict[str, dict[str, Any]] = {}
    if holidays_df is not None and not holidays_df.empty:
        grouped: dict[str, dict[str, Any]] = {}
        for _, hrow in holidays_df.iterrows():
            h_date = _clean_required_str(hrow.get("holiday_date"), "holiday_date")
            h_region = _clean_required_str(hrow.get("region_code"), "region_code")
            h_name = _clean_required_str(hrow.get("holiday_name"), "holiday_name")
            h_national = _to_bool(hrow.get("is_national", False), "is_national")
            entry = grouped.setdefault(
                h_date,
                {"regions": set(), "names": set(), "is_national": False},
            )
            entry["regions"].add(h_region)
            entry["names"].add(h_name)
            entry["is_national"] = bool(entry["is_national"] or h_national)

        for h_date, info in grouped.items():
            sorted_regions = sorted(info["regions"])
            sorted_names = sorted(info["names"])
            holiday_summary[h_date] = {
                "is_au_public_holiday": True,
                "is_au_national_holiday": bool(info["is_national"]),
                "holiday_region_count": len(sorted_regions),
                "holiday_regions": ",".join(sorted_regions),
                "holiday_names": "; ".join(sorted_names),
            }

    date_index = pd.date_range(start=start_dt, end=end_dt, freq="D")
    rows: list[dict[str, Any]] = []
    for ts in date_index:
        dt = ts.date()
        iso_str = dt.isoformat()
        year = dt.year
        month = dt.month
        quarter = ((month - 1) // 3) + 1
        iso_cal = dt.isocalendar()
        day_of_week = dt.isoweekday()

        if month >= 7:
            au_fiscal_year = f"FY{year + 1}"
            au_fiscal_quarter = f"Q{((month - 7) // 3) + 1}"
        else:
            au_fiscal_year = f"FY{year}"
            au_fiscal_quarter = f"Q{((month - 1) // 3) + 3}"

        h_info = holiday_summary.get(iso_str)
        rows.append(
            {
                "date_key": int(dt.strftime("%Y%m%d")),
                "full_date": iso_str,
                "year": int(year),
                "quarter": int(quarter),
                "quarter_label": f"Q{quarter}",
                "month": int(month),
                "month_name": dt.strftime("%B"),
                "year_month": dt.strftime("%Y-%m"),
                "week_of_year": int(iso_cal.week),
                "day_of_month": int(dt.day),
                "day_of_week": int(day_of_week),
                "day_name": dt.strftime("%A"),
                "is_weekend": bool(day_of_week >= 6),
                "au_fiscal_year": au_fiscal_year,
                "au_fiscal_quarter": au_fiscal_quarter,
                "is_au_public_holiday": bool(h_info["is_au_public_holiday"]) if h_info else False,
                "is_au_national_holiday": (
                    bool(h_info["is_au_national_holiday"]) if h_info else False
                ),
                "holiday_region_count": int(h_info["holiday_region_count"]) if h_info else 0,
                "holiday_regions": h_info["holiday_regions"] if h_info else None,
                "holiday_names": h_info["holiday_names"] if h_info else None,
            }
        )

    df = pd.DataFrame(rows, columns=list(DIM_DATE_COLUMNS))
    for col in ("date_key", "year", "quarter", "month", "week_of_year", "day_of_month", "day_of_week", "holiday_region_count"):
        df[col] = df[col].astype("int64")
    for col in ("is_weekend", "is_au_public_holiday", "is_au_national_holiday"):
        df[col] = df[col].astype(bool)
    df["holiday_regions"] = df["holiday_regions"].astype(object)
    df["holiday_names"] = df["holiday_names"].astype(object)
    return df


def build_dim_project(
    projects_df: pd.DataFrame,
    dim_region_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build deterministic dim_project with surrogate key project_sk."""
    if projects_df.empty:
        raise ValueError("projects_df must not be empty.")

    valid_regions = set(dim_region_df["region_code"].astype(str))
    working = projects_df.copy()
    working["project_id"] = working["project_id"].map(
        lambda v: _clean_required_str(v, "project_id")
    )
    if working["project_id"].duplicated().any():
        dups = sorted(working.loc[working["project_id"].duplicated(), "project_id"].unique())
        raise ValueError(f"Duplicate project_id values in projects_df: {dups}")

    working["region_code"] = working["region_code"].map(
        lambda v: _clean_required_str(v, "region_code")
    )
    invalid_regions = sorted(set(working["region_code"]) - valid_regions)
    if invalid_regions:
        raise ValueError(f"Unknown region_code(s) in projects_df: {invalid_regions}")

    working = working.sort_values(by=["project_id"], kind="mergesort").reset_index(drop=True)
    contract_val = pd.to_numeric(working["contract_value_aud"], errors="raise").round(2)
    budget_val = pd.to_numeric(working["budget_aud"], errors="raise").round(2)

    out = pd.DataFrame(
        {
            "project_sk": pd.Series(range(1, len(working) + 1), dtype="int64"),
            "project_id": working["project_id"].astype(str),
            "project_name": working["project_name"].map(
                lambda v: _clean_required_str(v, "project_name")
            ),
            "region_code": working["region_code"].astype(str),
            "city": working["city"].map(lambda v: _clean_required_str(v, "city")),
            "client_sector": working["client_sector"].map(
                lambda v: _clean_required_str(v, "client_sector")
            ),
            "contract_value_aud": contract_val.astype("float64"),
            "budget_aud": budget_val.astype("float64"),
            "planned_margin_aud": (contract_val - budget_val).round(2).astype("float64"),
            "start_date": working["start_date"].map(
                lambda v: _clean_required_str(v, "start_date")
            ),
            "planned_end_date": working["planned_end_date"].map(
                lambda v: _clean_required_str(v, "planned_end_date")
            ),
            "status": working["status"].map(lambda v: _clean_required_str(v, "status")),
        },
        columns=list(DIM_PROJECT_COLUMNS),
    )
    return out


def _validate_scd2_intervals(df: pd.DataFrame) -> None:
    """Assert valid date ordering, non-overlapping intervals, and single current row per crew."""
    if df.empty:
        raise ValueError("dim_crew_scd2 must not be empty.")

    for crew_id, group in df.groupby("crew_id", sort=True):
        ordered = group.sort_values(by=["effective_from"], kind="mergesort")
        prev_end: date | None = None
        current_count = 0

        for _, row in ordered.iterrows():
            eff_from = date.fromisoformat(str(row["effective_from"]))
            eff_to = date.fromisoformat(str(row["effective_to"]))
            if eff_from > eff_to:
                raise ValueError(
                    f"Inverted SCD2 interval for crew_id='{crew_id}': "
                    f"{eff_from.isoformat()} > {eff_to.isoformat()}."
                )
            if prev_end is not None and eff_from <= prev_end:
                raise ValueError(
                    f"Overlapping SCD2 interval for crew_id='{crew_id}': "
                    f"effective_from={eff_from.isoformat()} <= previous effective_to={prev_end.isoformat()}."
                )
            if bool(row["is_current"]):
                current_count += 1
            prev_end = eff_to

        if current_count != 1:
            raise ValueError(
                f"SCD2 integrity error for crew_id='{crew_id}': "
                f"expected exactly 1 is_current=True row, found {current_count}."
            )


def build_dim_crew_scd2(
    crew_rate_history_df: pd.DataFrame,
    dim_region_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build deterministic SCD Type 2 crew dimension with validated non-overlapping windows."""
    if crew_rate_history_df.empty:
        raise ValueError("crew_rate_history_df must not be empty.")

    working = crew_rate_history_df.copy()
    working["crew_id"] = working["crew_id"].map(lambda v: _clean_required_str(v, "crew_id"))
    working["crew_name"] = working["crew_name"].map(
        lambda v: _clean_required_str(v, "crew_name")
    )
    working["region_code"] = working["region_code"].map(
        lambda v: _clean_required_str(v, "region_code")
    )
    working["trade_specialty"] = working["trade_specialty"].map(
        lambda v: _clean_required_str(v, "trade_specialty")
    )
    working["effective_from"] = working["effective_from"].map(
        lambda v: date.fromisoformat(_clean_required_str(v, "effective_from")).isoformat()
    )
    working["effective_to"] = working["effective_to"].map(
        lambda v: date.fromisoformat(_clean_required_str(v, "effective_to")).isoformat()
    )
    working["hourly_rate_aud"] = pd.to_numeric(
        working["hourly_rate_aud"], errors="raise"
    ).round(2).astype("float64")
    if (working["hourly_rate_aud"] <= 0.0).any():
        raise ValueError("All hourly_rate_aud values in crew_rate_history_df must be > 0.")

    working["is_current"] = working["is_current"].map(
        lambda v: _to_bool(v, "is_current")
    ).astype(bool)

    if dim_region_df is not None:
        valid_regions = set(dim_region_df["region_code"].astype(str))
        invalid_regions = sorted(set(working["region_code"]) - valid_regions)
        if invalid_regions:
            raise ValueError(f"Unknown region_code(s) in crew_rate_history_df: {invalid_regions}")

    working = working.sort_values(
        by=["crew_id", "effective_from"], kind="mergesort"
    ).reset_index(drop=True)

    _validate_scd2_intervals(working)

    version_numbers: list[int] = []
    rate_changes: list[float] = []
    prev_crew_id: str | None = None
    prev_rate: float | None = None
    version = 0

    for _, row in working.iterrows():
        crew_id = str(row["crew_id"])
        curr_rate = float(row["hourly_rate_aud"])
        if crew_id != prev_crew_id:
            version = 1
            rate_change_pct = 0.0
        else:
            version += 1
            assert prev_rate is not None and prev_rate > 0.0
            rate_change_pct = round(((curr_rate / prev_rate) - 1.0) * 100.0, 2)
        version_numbers.append(version)
        rate_changes.append(rate_change_pct)
        prev_crew_id = crew_id
        prev_rate = curr_rate

    out = pd.DataFrame(
        {
            "crew_sk": pd.Series(range(1, len(working) + 1), dtype="int64"),
            "crew_id": working["crew_id"].astype(str),
            "crew_name": working["crew_name"].astype(str),
            "region_code": working["region_code"].astype(str),
            "trade_specialty": working["trade_specialty"].astype(str),
            "hourly_rate_aud": working["hourly_rate_aud"].astype("float64"),
            "effective_from": working["effective_from"].astype(str),
            "effective_to": working["effective_to"].astype(str),
            "is_current": working["is_current"].astype(bool),
            "version_number": pd.Series(version_numbers, dtype="int64"),
            "rate_change_pct": pd.Series(rate_changes, dtype="float64"),
        },
        columns=list(DIM_CREW_SCD2_COLUMNS),
    )
    return out


def _prepare_weather_and_holiday_lookups(
    weather_df: pd.DataFrame | None,
    holidays_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Build 1-to-1 deduplicated daily regional weather and holiday lookup tables."""
    weather_lookup: pd.DataFrame | None = None
    if weather_df is not None and not weather_df.empty:
        wl = weather_df.copy()
        wl["_lookup_date"] = wl["weather_date"].map(
            lambda v: _clean_required_str(v, "weather_date")
        )
        wl["region_code"] = wl["region_code"].map(
            lambda v: _clean_required_str(v, "region_code")
        )
        for col in ("precipitation_mm", "wind_speed_max_kmh", "temp_max_c"):
            wl[col] = pd.to_numeric(wl[col], errors="coerce").astype("float64")
        weather_lookup = (
            wl[
                [
                    "_lookup_date",
                    "region_code",
                    "precipitation_mm",
                    "wind_speed_max_kmh",
                    "temp_max_c",
                ]
            ]
            .sort_values(by=["_lookup_date", "region_code"], kind="mergesort")
            .drop_duplicates(subset=["_lookup_date", "region_code"], keep="first")
            .reset_index(drop=True)
        )

    holiday_lookup: pd.DataFrame | None = None
    if holidays_df is not None and not holidays_df.empty:
        hl = holidays_df.copy()
        hl["_lookup_date"] = hl["holiday_date"].map(
            lambda v: _clean_required_str(v, "holiday_date")
        )
        hl["region_code"] = hl["region_code"].map(
            lambda v: _clean_required_str(v, "region_code")
        )
        holiday_lookup = (
            hl[["_lookup_date", "region_code"]]
            .drop_duplicates(subset=["_lookup_date", "region_code"], keep="first")
            .reset_index(drop=True)
        )
        holiday_lookup["is_region_public_holiday"] = True

    return weather_lookup, holiday_lookup


def _attach_conformed_keys(
    df: pd.DataFrame,
    date_col: str,
    dim_date_df: pd.DataFrame,
    dim_region_df: pd.DataFrame,
    dim_project_df: pd.DataFrame,
    table_label: str,
) -> pd.DataFrame:
    """Attach date_key, region_sk, and project_sk with strict zero-orphan checks."""
    date_map = dict(
        zip(dim_date_df["full_date"].astype(str), dim_date_df["date_key"].astype("int64"), strict=True)
    )
    region_map = dict(
        zip(dim_region_df["region_code"].astype(str), dim_region_df["region_sk"].astype("int64"), strict=True)
    )
    project_map = dict(
        zip(dim_project_df["project_id"].astype(str), dim_project_df["project_sk"].astype("int64"), strict=True)
    )

    out = df.copy()
    date_keys = out[date_col].map(date_map)
    if date_keys.isna().any():
        bad_dates = sorted(out.loc[date_keys.isna(), date_col].astype(str).unique())[:10]
        raise ValueError(f"Orphan {date_col} in {table_label} missing from dim_date: {bad_dates}")

    region_sks = out["region_code"].map(region_map)
    if region_sks.isna().any():
        bad_regions = sorted(out.loc[region_sks.isna(), "region_code"].astype(str).unique())[:10]
        raise ValueError(
            f"Orphan region_code in {table_label} missing from dim_region: {bad_regions}"
        )

    project_sks = out["project_id"].map(project_map)
    if project_sks.isna().any():
        bad_projects = sorted(out.loc[project_sks.isna(), "project_id"].astype(str).unique())[:10]
        raise ValueError(
            f"Orphan project_id in {table_label} missing from dim_project: {bad_projects}"
        )

    out["date_key"] = date_keys.astype("int64")
    out["region_sk"] = region_sks.astype("int64")
    out["project_sk"] = project_sks.astype("int64")
    return out


def _attach_weather_and_holidays(
    df: pd.DataFrame,
    date_col: str,
    weather_lookup: pd.DataFrame | None,
    holiday_lookup: pd.DataFrame | None,
) -> pd.DataFrame:
    """Left-join deduplicated daily weather and regional holiday flags without fan-out."""
    out = df.copy()
    out["_lookup_date"] = out[date_col].astype(str)

    if weather_lookup is not None:
        out = out.merge(weather_lookup, on=["_lookup_date", "region_code"], how="left")
    else:
        out["precipitation_mm"] = pd.Series([None] * len(out), index=out.index, dtype="float64")
        out["wind_speed_max_kmh"] = pd.Series([None] * len(out), index=out.index, dtype="float64")
        out["temp_max_c"] = pd.Series([None] * len(out), index=out.index, dtype="float64")

    if holiday_lookup is not None:
        out = out.merge(holiday_lookup, on=["_lookup_date", "region_code"], how="left")
        out["is_region_public_holiday"] = out["is_region_public_holiday"].eq(True).astype(bool)
    else:
        out["is_region_public_holiday"] = False

    for col in ("precipitation_mm", "wind_speed_max_kmh", "temp_max_c"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    return out.drop(columns=["_lookup_date"])


def build_fact_job_financials(
    invoices_df: pd.DataFrame,
    work_orders_df: pd.DataFrame,
    dim_date_df: pd.DataFrame,
    dim_region_df: pd.DataFrame,
    dim_project_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build unified fact_job_financials preserving exact additive AUD and 10% GST."""
    inv_frames: list[pd.DataFrame] = []

    if not invoices_df.empty:
        inv = invoices_df.copy()
        inv_id = inv["invoice_id"].map(lambda v: _clean_required_str(v, "invoice_id"))
        inv_sub = pd.to_numeric(inv["subtotal_aud"], errors="raise").round(2).astype("float64")
        inv_gst = pd.to_numeric(inv["gst_aud"], errors="raise").round(2).astype("float64")
        inv_total = pd.to_numeric(inv["total_aud"], errors="raise").round(2).astype("float64")
        inv_norm = pd.DataFrame(
            {
                "financial_record_id": inv_id.map(lambda v: f"INVOICE:{v}"),
                "record_type": "INVOICE",
                "event_date": inv["invoice_date"].map(
                    lambda v: _clean_required_str(v, "invoice_date")
                ),
                "due_date": inv["due_date"].map(_clean_optional_str),
                "completed_date": None,
                "batch_month": inv["batch_month"].map(
                    lambda v: _clean_required_str(v, "batch_month")
                ),
                "region_code": inv["region_code"].map(
                    lambda v: _clean_required_str(v, "region_code")
                ),
                "project_id": inv["project_id"].map(
                    lambda v: _clean_required_str(v, "project_id")
                ),
                "invoice_id": inv_id,
                "work_order_id": None,
                "invoice_status": inv["invoice_status"].map(_clean_optional_str),
                "work_status": None,
                "gst_flag": inv["gst_flag"].map(lambda v: _to_bool(v, "gst_flag")).astype(bool),
                "subtotal_aud": inv_sub,
                "gst_aud": inv_gst,
                "total_aud": inv_total,
                "estimated_cost_aud": pd.Series(0.0, index=inv.index, dtype="float64"),
                "actual_cost_aud": pd.Series(0.0, index=inv.index, dtype="float64"),
                "cost_variance_aud": pd.Series(0.0, index=inv.index, dtype="float64"),
                "gross_margin_aud": inv_sub.round(2).astype("float64"),
                "weather_delay_flag": pd.Series(False, index=inv.index, dtype=bool),
            }
        )
        inv_frames.append(inv_norm)

    if not work_orders_df.empty:
        wo = work_orders_df.copy()
        wo_id = wo["work_order_id"].map(lambda v: _clean_required_str(v, "work_order_id"))
        est_cost = pd.to_numeric(wo["estimated_cost_aud"], errors="raise").round(2).astype("float64")
        act_cost = pd.to_numeric(wo["actual_cost_aud"], errors="raise").round(2).astype("float64")
        cost_var = (act_cost - est_cost).round(2).astype("float64")
        wo_norm = pd.DataFrame(
            {
                "financial_record_id": wo_id.map(lambda v: f"WORK_ORDER:{v}"),
                "record_type": "WORK_ORDER",
                "event_date": wo["scheduled_date"].map(
                    lambda v: _clean_required_str(v, "scheduled_date")
                ),
                "due_date": None,
                "completed_date": wo["completed_date"].map(_clean_optional_str),
                "batch_month": wo["batch_month"].map(
                    lambda v: _clean_required_str(v, "batch_month")
                ),
                "region_code": wo["region_code"].map(
                    lambda v: _clean_required_str(v, "region_code")
                ),
                "project_id": wo["project_id"].map(
                    lambda v: _clean_required_str(v, "project_id")
                ),
                "invoice_id": None,
                "work_order_id": wo_id,
                "invoice_status": None,
                "work_status": wo["work_status"].map(_clean_optional_str),
                "gst_flag": pd.Series(False, index=wo.index, dtype=bool),
                "subtotal_aud": pd.Series(0.0, index=wo.index, dtype="float64"),
                "gst_aud": pd.Series(0.0, index=wo.index, dtype="float64"),
                "total_aud": pd.Series(0.0, index=wo.index, dtype="float64"),
                "estimated_cost_aud": est_cost,
                "actual_cost_aud": act_cost,
                "cost_variance_aud": cost_var,
                "gross_margin_aud": (0.0 - act_cost).round(2).astype("float64"),
                "weather_delay_flag": wo["weather_delay_flag"].map(
                    lambda v: _to_bool(v, "weather_delay_flag")
                ).astype(bool),
            }
        )
        inv_frames.append(wo_norm)

    if not inv_frames:
        return pd.DataFrame(columns=list(FACT_JOB_FINANCIALS_COLUMNS))

    combined = pd.concat(inv_frames, ignore_index=True)
    if combined["financial_record_id"].duplicated().any():
        dups = sorted(
            combined.loc[combined["financial_record_id"].duplicated(), "financial_record_id"].unique()
        )[:10]
        raise ValueError(f"Duplicate financial_record_id values detected: {dups}")

    combined = _attach_conformed_keys(
        combined,
        date_col="event_date",
        dim_date_df=dim_date_df,
        dim_region_df=dim_region_df,
        dim_project_df=dim_project_df,
        table_label="fact_job_financials",
    )
    weather_lookup, holiday_lookup = _prepare_weather_and_holiday_lookups(weather_df, holidays_df)
    combined = _attach_weather_and_holidays(
        combined,
        date_col="event_date",
        weather_lookup=weather_lookup,
        holiday_lookup=holiday_lookup,
    )

    for col in ADDITIVE_CURRENCY_COLUMNS:
        combined[col] = pd.to_numeric(combined[col], errors="raise").round(2).astype("float64")
        if combined[col].isna().any():
            raise ValueError(f"Null/NaN detected in additive currency column '{col}'.")

    for col in ("due_date", "completed_date", "invoice_id", "work_order_id", "invoice_status", "work_status"):
        combined[col] = combined[col].map(_clean_optional_str).astype(object)
    for col in ("date_key", "region_sk", "project_sk"):
        combined[col] = combined[col].astype("int64")
    for col in ("gst_flag", "weather_delay_flag", "is_region_public_holiday"):
        combined[col] = combined[col].astype(bool)

    result = (
        combined[list(FACT_JOB_FINANCIALS_COLUMNS)]
        .sort_values(by=["date_key", "record_type", "financial_record_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    return result


def build_fact_field_timesheets(
    timesheets_df: pd.DataFrame,
    dim_date_df: pd.DataFrame,
    dim_region_df: pd.DataFrame,
    dim_project_df: pd.DataFrame,
    dim_crew_scd2_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build fact_field_timesheets with exact point-in-time SCD Type 2 range join."""
    if timesheets_df.empty:
        return pd.DataFrame(columns=list(FACT_FIELD_TIMESHEETS_COLUMNS))

    _validate_scd2_intervals(dim_crew_scd2_df)

    ts = timesheets_df.copy()
    ts["timesheet_id"] = ts["timesheet_id"].map(lambda v: _clean_required_str(v, "timesheet_id"))
    if ts["timesheet_id"].duplicated().any():
        dups = sorted(ts.loc[ts["timesheet_id"].duplicated(), "timesheet_id"].unique())[:10]
        raise ValueError(f"Duplicate timesheet_id values in timesheets_df: {dups}")

    ts["work_order_id"] = ts["work_order_id"].map(lambda v: _clean_required_str(v, "work_order_id"))
    ts["project_id"] = ts["project_id"].map(lambda v: _clean_required_str(v, "project_id"))
    ts["crew_id"] = ts["crew_id"].map(lambda v: _clean_required_str(v, "crew_id"))
    ts["region_code"] = ts["region_code"].map(lambda v: _clean_required_str(v, "region_code"))
    ts["work_date"] = ts["work_date"].map(
        lambda v: date.fromisoformat(_clean_required_str(v, "work_date")).isoformat()
    )
    ts["batch_month"] = ts["batch_month"].map(lambda v: _clean_required_str(v, "batch_month"))
    ts["submitted_at_utc"] = ts["submitted_at_utc"].map(
        lambda v: _clean_required_str(v, "submitted_at_utc")
    )
    ts["hours_worked"] = pd.to_numeric(ts["hours_worked"], errors="raise").round(2).astype("float64")
    ts["overtime_hours"] = (
        pd.to_numeric(ts["overtime_hours"], errors="raise").round(2).astype("float64")
    )
    if "field_notes" in ts.columns:
        ts["field_notes"] = ts["field_notes"].map(_clean_optional_str).astype(object)
    else:
        ts["field_notes"] = pd.Series([None] * len(ts), index=ts.index, dtype=object)

    ts = _attach_conformed_keys(
        ts,
        date_col="work_date",
        dim_date_df=dim_date_df,
        dim_region_df=dim_region_df,
        dim_project_df=dim_project_df,
        table_label="fact_field_timesheets",
    )

    crew_lookup = dim_crew_scd2_df[
        [
            "crew_sk",
            "crew_id",
            "version_number",
            "hourly_rate_aud",
            "effective_from",
            "effective_to",
        ]
    ].copy()
    crew_lookup["effective_from"] = crew_lookup["effective_from"].astype(str)
    crew_lookup["effective_to"] = crew_lookup["effective_to"].astype(str)

    # Exact point-in-time SCD Type 2 range join: effective_from <= work_date <= effective_to
    candidates = ts.merge(crew_lookup, on="crew_id", how="inner")
    matched = candidates[
        (candidates["work_date"] >= candidates["effective_from"])
        & (candidates["work_date"] <= candidates["effective_to"])
    ].copy()

    match_counts = matched.groupby("timesheet_id").size()
    expected_ids = set(ts["timesheet_id"])
    matched_ids = set(match_counts.index)
    unmatched = sorted(expected_ids - matched_ids)
    if unmatched:
        raise ValueError(
            f"SCD2 point-in-time join failed: {len(unmatched)} timesheet(s) had no matching "
            f"crew rate window. Sample: {unmatched[:10]}"
        )
    multi_matched = sorted(match_counts[match_counts > 1].index)
    if multi_matched:
        raise ValueError(
            f"SCD2 point-in-time join failed: {len(multi_matched)} timesheet(s) matched "
            f"multiple crew rate windows. Sample: {multi_matched[:10]}"
        )

    matched["crew_sk"] = matched["crew_sk"].astype("int64")
    matched["crew_rate_version"] = matched["version_number"].astype("int64")
    matched["hourly_rate_aud"] = matched["hourly_rate_aud"].round(2).astype("float64")
    matched["regular_hours"] = (
        (matched["hours_worked"] - matched["overtime_hours"]).clip(lower=0.0).round(2).astype("float64")
    )
    matched["labor_cost_aud"] = (
        (matched["hours_worked"] * matched["hourly_rate_aud"]).round(2).astype("float64")
    )
    matched["is_late_arrival"] = (
        matched["work_date"].str.slice(0, 7) != matched["batch_month"]
    ).astype(bool)

    weather_lookup, holiday_lookup = _prepare_weather_and_holiday_lookups(weather_df, holidays_df)
    matched = _attach_weather_and_holidays(
        matched,
        date_col="work_date",
        weather_lookup=weather_lookup,
        holiday_lookup=holiday_lookup,
    )

    for col in ("date_key", "region_sk", "project_sk", "crew_sk", "crew_rate_version"):
        matched[col] = matched[col].astype("int64")
    for col in ("hourly_rate_aud", "hours_worked", "regular_hours", "overtime_hours", "labor_cost_aud"):
        matched[col] = matched[col].astype("float64")
    for col in ("is_late_arrival", "is_region_public_holiday"):
        matched[col] = matched[col].astype(bool)
    matched["field_notes"] = matched["field_notes"].map(_clean_optional_str).astype(object)

    result = (
        matched[list(FACT_FIELD_TIMESHEETS_COLUMNS)]
        .sort_values(by=["date_key", "timesheet_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    return result


def compute_scd2_rate_impact_summary(
    fact_timesheets_df: pd.DataFrame,
    dim_crew_scd2_df: pd.DataFrame,
    late_timesheet_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Quantify labor cost overstatement avoided by SCD2 vs naive current-rate join."""
    if late_timesheet_ids is not None:
        id_set = set(str(tid) for tid in late_timesheet_ids)
        subset = fact_timesheets_df[fact_timesheets_df["timesheet_id"].isin(id_set)].copy()
    else:
        subset = fact_timesheets_df[fact_timesheets_df["is_late_arrival"]].copy()

    if subset.empty:
        return {
            "late_timesheet_count": 0,
            "historical_rate_matches": 0,
            "current_rate_mismatches": 0,
            "historical_labor_cost_aud": 0.0,
            "naive_current_labor_cost_aud": 0.0,
            "overstatement_avoided_aud": 0.0,
            "overstatement_pct": 0.0,
        }

    matched_meta = dim_crew_scd2_df[["crew_sk", "is_current", "effective_to"]].rename(
        columns={"is_current": "_matched_is_current", "effective_to": "_matched_effective_to"}
    )
    current_rates = dim_crew_scd2_df[dim_crew_scd2_df["is_current"]][
        ["crew_id", "hourly_rate_aud"]
    ].rename(columns={"hourly_rate_aud": "_current_hourly_rate_aud"})

    joined = subset.merge(matched_meta, on="crew_sk", how="left").merge(
        current_rates, on="crew_id", how="left"
    )
    if joined["_matched_is_current"].isna().any() or joined["_current_hourly_rate_aud"].isna().any():
        raise ValueError("Missing crew rate metadata while computing SCD2 impact summary.")

    historical_cost = float(joined["labor_cost_aud"].sum().round(2))
    naive_costs = (joined["hours_worked"] * joined["_current_hourly_rate_aud"]).round(2)
    naive_total = round(float(naive_costs.sum()), 2)
    avoided = round(naive_total - historical_cost, 2)
    pct = round((avoided / historical_cost) * 100.0, 2) if historical_cost > 0.0 else 0.0
    hist_matches = int((~joined["_matched_is_current"].astype(bool)).sum())
    curr_mismatches = int(joined["_matched_is_current"].astype(bool).sum())

    return {
        "late_timesheet_count": int(len(joined)),
        "historical_rate_matches": hist_matches,
        "current_rate_mismatches": curr_mismatches,
        "historical_labor_cost_aud": round(historical_cost, 2),
        "naive_current_labor_cost_aud": naive_total,
        "overstatement_avoided_aud": avoided,
        "overstatement_pct": pct,
    }


def validate_star_schema_integrity(
    gold_tables: dict[str, pd.DataFrame],
    invoices_df: pd.DataFrame | None = None,
    work_orders_df: pd.DataFrame | None = None,
    timesheets_df: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate PK uniqueness, zero orphan SKs, SCD2 windows, and dollar conservation."""
    cfg = config if config is not None else load_config()
    tolerance = float(cfg["quality"]["dollar_conservation_tolerance_pct"])

    missing_tables = [name for name in GOLD_TABLES if name not in gold_tables]
    if missing_tables:
        raise ValueError(f"Missing required Gold table(s): {missing_tables}")

    pk_map = {
        "dim_date": "date_key",
        "dim_region": "region_sk",
        "dim_project": "project_sk",
        "dim_crew_scd2": "crew_sk",
        "fact_job_financials": "financial_record_id",
        "fact_field_timesheets": "timesheet_id",
    }
    row_counts: dict[str, int] = {}
    for table_name, pk_col in pk_map.items():
        df = gold_tables[table_name]
        row_counts[table_name] = int(len(df))
        if df[pk_col].isna().any():
            raise ValueError(f"Null primary key detected in {table_name}.{pk_col}.")
        if df[pk_col].duplicated().any():
            raise ValueError(f"Duplicate primary key detected in {table_name}.{pk_col}.")

    dim_date = gold_tables["dim_date"]
    dim_region = gold_tables["dim_region"]
    dim_project = gold_tables["dim_project"]
    dim_crew = gold_tables["dim_crew_scd2"]
    fact_fin = gold_tables["fact_job_financials"]
    fact_ts = gold_tables["fact_field_timesheets"]

    _validate_scd2_intervals(dim_crew)

    valid_dates = set(dim_date["date_key"])
    valid_regions = set(dim_region["region_sk"])
    valid_projects = set(dim_project["project_sk"])
    valid_crews = set(dim_crew["crew_sk"])

    for label, fact_df in (("fact_job_financials", fact_fin), ("fact_field_timesheets", fact_ts)):
        if not set(fact_df["date_key"]).issubset(valid_dates):
            raise ValueError(f"Orphan date_key detected in {label}.")
        if not set(fact_df["region_sk"]).issubset(valid_regions):
            raise ValueError(f"Orphan region_sk detected in {label}.")
        if not set(fact_df["project_sk"]).issubset(valid_projects):
            raise ValueError(f"Orphan project_sk detected in {label}.")

    if not set(fact_ts["crew_sk"]).issubset(valid_crews):
        raise ValueError("Orphan crew_sk detected in fact_field_timesheets.")

    for col in ADDITIVE_CURRENCY_COLUMNS:
        if fact_fin[col].isna().any():
            raise ValueError(f"Null/NaN value detected in fact_job_financials.{col}.")

    def _check_conservation(label: str, expected: float, actual: float) -> float:
        diff = abs(actual - expected)
        allowed = max(0.01, abs(expected) * tolerance)
        if diff > allowed:
            raise ValueError(
                f"Dollar conservation failed for {label}: "
                f"expected={expected:.2f}, actual={actual:.2f}, diff={diff:.4f}, allowed={allowed:.4f}."
            )
        return round(diff, 4)

    conservation_diffs: dict[str, float] = {}
    if invoices_df is not None and not invoices_df.empty:
        inv_rows = fact_fin[fact_fin["record_type"] == "INVOICE"]
        conservation_diffs["invoice_subtotal_aud"] = _check_conservation(
            "invoice_subtotal_aud",
            float(pd.to_numeric(invoices_df["subtotal_aud"], errors="raise").sum()),
            float(inv_rows["subtotal_aud"].sum()),
        )
        conservation_diffs["invoice_gst_aud"] = _check_conservation(
            "invoice_gst_aud",
            float(pd.to_numeric(invoices_df["gst_aud"], errors="raise").sum()),
            float(inv_rows["gst_aud"].sum()),
        )
        conservation_diffs["invoice_total_aud"] = _check_conservation(
            "invoice_total_aud",
            float(pd.to_numeric(invoices_df["total_aud"], errors="raise").sum()),
            float(inv_rows["total_aud"].sum()),
        )

    if work_orders_df is not None and not work_orders_df.empty:
        wo_rows = fact_fin[fact_fin["record_type"] == "WORK_ORDER"]
        conservation_diffs["work_order_estimated_cost_aud"] = _check_conservation(
            "work_order_estimated_cost_aud",
            float(pd.to_numeric(work_orders_df["estimated_cost_aud"], errors="raise").sum()),
            float(wo_rows["estimated_cost_aud"].sum()),
        )
        conservation_diffs["work_order_actual_cost_aud"] = _check_conservation(
            "work_order_actual_cost_aud",
            float(pd.to_numeric(work_orders_df["actual_cost_aud"], errors="raise").sum()),
            float(wo_rows["actual_cost_aud"].sum()),
        )

    if timesheets_df is not None and len(timesheets_df) != len(fact_ts):
        raise ValueError(
            f"Timesheet row count mismatch: silver={len(timesheets_df)}, gold={len(fact_ts)}."
        )

    return {
        "row_counts": row_counts,
        "orphan_sk_count": 0,
        "conservation_diffs_aud": conservation_diffs,
    }


def build_gold_star_schema(
    projects_df: pd.DataFrame,
    crew_rate_history_df: pd.DataFrame,
    invoices_df: pd.DataFrame,
    work_orders_df: pd.DataFrame,
    timesheets_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build and validate all 6 Gold Star Schema tables in pure Python."""
    cfg = config if config is not None else load_config()
    dim_region = build_dim_region(config=cfg)
    dim_date = build_dim_date(holidays_df=holidays_df, config=cfg)
    dim_project = build_dim_project(projects_df=projects_df, dim_region_df=dim_region)
    dim_crew_scd2 = build_dim_crew_scd2(
        crew_rate_history_df=crew_rate_history_df,
        dim_region_df=dim_region,
    )
    fact_job_financials = build_fact_job_financials(
        invoices_df=invoices_df,
        work_orders_df=work_orders_df,
        dim_date_df=dim_date,
        dim_region_df=dim_region,
        dim_project_df=dim_project,
        weather_df=weather_df,
        holidays_df=holidays_df,
    )
    fact_field_timesheets = build_fact_field_timesheets(
        timesheets_df=timesheets_df,
        dim_date_df=dim_date,
        dim_region_df=dim_region,
        dim_project_df=dim_project,
        dim_crew_scd2_df=dim_crew_scd2,
        weather_df=weather_df,
        holidays_df=holidays_df,
    )

    gold_tables: dict[str, pd.DataFrame] = {
        "dim_date": dim_date,
        "dim_region": dim_region,
        "dim_project": dim_project,
        "dim_crew_scd2": dim_crew_scd2,
        "fact_job_financials": fact_job_financials,
        "fact_field_timesheets": fact_field_timesheets,
    }
    validate_star_schema_integrity(
        gold_tables=gold_tables,
        invoices_df=invoices_df,
        work_orders_df=work_orders_df,
        timesheets_df=timesheets_df,
        config=cfg,
    )
    return gold_tables


def promote_staged_parquet(staging_dir: Path, target_file: Path) -> Path:
    """Atomically promote a single part-*.parquet file into target_file across filesystems."""
    staging_path = Path(staging_dir)
    dest_path = Path(target_file)
    tmp_target: Path | None = None

    try:
        part_files = sorted(staging_path.glob("part-*.parquet"))
        if len(part_files) != 1:
            raise ValueError(
                f"Expected exactly 1 part-*.parquet file in {staging_path}, "
                f"found {len(part_files)}: {[p.name for p in part_files]}"
            )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=str(dest_path.parent),
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_handle:
            tmp_target = Path(tmp_handle.name)

        shutil.copy2(part_files[0], tmp_target)
        if dest_path.is_dir():
            shutil.rmtree(dest_path)
        os.replace(tmp_target, dest_path)
        tmp_target = None
        return dest_path
    finally:
        if tmp_target is not None and tmp_target.exists():
            tmp_target.unlink()
        if staging_path.exists():
            shutil.rmtree(staging_path)


def _get_gold_spark_schema(table_name: str) -> StructType:
    """Return explicit PySpark StructType for each Gold Star Schema Delta table."""
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        LongType,
        StringType,
        StructField,
        StructType,
    )

    if table_name == "dim_region":
        return StructType(
            [
                StructField("region_sk", LongType(), False),
                StructField("region_code", StringType(), False),
                StructField("state_iso", StringType(), False),
                StructField("city", StringType(), False),
                StructField("country", StringType(), False),
                StructField("timezone", StringType(), False),
                StructField("latitude", DoubleType(), False),
                StructField("longitude", DoubleType(), False),
                StructField("rls_role_code", StringType(), False),
            ]
        )
    if table_name == "dim_date":
        return StructType(
            [
                StructField("date_key", LongType(), False),
                StructField("full_date", StringType(), False),
                StructField("year", LongType(), False),
                StructField("quarter", LongType(), False),
                StructField("quarter_label", StringType(), False),
                StructField("month", LongType(), False),
                StructField("month_name", StringType(), False),
                StructField("year_month", StringType(), False),
                StructField("week_of_year", LongType(), False),
                StructField("day_of_month", LongType(), False),
                StructField("day_of_week", LongType(), False),
                StructField("day_name", StringType(), False),
                StructField("is_weekend", BooleanType(), False),
                StructField("au_fiscal_year", StringType(), False),
                StructField("au_fiscal_quarter", StringType(), False),
                StructField("is_au_public_holiday", BooleanType(), False),
                StructField("is_au_national_holiday", BooleanType(), False),
                StructField("holiday_region_count", LongType(), False),
                StructField("holiday_regions", StringType(), True),
                StructField("holiday_names", StringType(), True),
            ]
        )
    if table_name == "dim_project":
        return StructType(
            [
                StructField("project_sk", LongType(), False),
                StructField("project_id", StringType(), False),
                StructField("project_name", StringType(), False),
                StructField("region_code", StringType(), False),
                StructField("city", StringType(), False),
                StructField("client_sector", StringType(), False),
                StructField("contract_value_aud", DoubleType(), False),
                StructField("budget_aud", DoubleType(), False),
                StructField("planned_margin_aud", DoubleType(), False),
                StructField("start_date", StringType(), False),
                StructField("planned_end_date", StringType(), False),
                StructField("status", StringType(), False),
            ]
        )
    if table_name == "dim_crew_scd2":
        return StructType(
            [
                StructField("crew_sk", LongType(), False),
                StructField("crew_id", StringType(), False),
                StructField("crew_name", StringType(), False),
                StructField("region_code", StringType(), False),
                StructField("trade_specialty", StringType(), False),
                StructField("hourly_rate_aud", DoubleType(), False),
                StructField("effective_from", StringType(), False),
                StructField("effective_to", StringType(), False),
                StructField("is_current", BooleanType(), False),
                StructField("version_number", LongType(), False),
                StructField("rate_change_pct", DoubleType(), False),
            ]
        )
    if table_name == "fact_job_financials":
        return StructType(
            [
                StructField("financial_record_id", StringType(), False),
                StructField("record_type", StringType(), False),
                StructField("date_key", LongType(), False),
                StructField("region_sk", LongType(), False),
                StructField("project_sk", LongType(), False),
                StructField("event_date", StringType(), False),
                StructField("due_date", StringType(), True),
                StructField("completed_date", StringType(), True),
                StructField("batch_month", StringType(), False),
                StructField("invoice_id", StringType(), True),
                StructField("work_order_id", StringType(), True),
                StructField("invoice_status", StringType(), True),
                StructField("work_status", StringType(), True),
                StructField("gst_flag", BooleanType(), False),
                StructField("subtotal_aud", DoubleType(), False),
                StructField("gst_aud", DoubleType(), False),
                StructField("total_aud", DoubleType(), False),
                StructField("estimated_cost_aud", DoubleType(), False),
                StructField("actual_cost_aud", DoubleType(), False),
                StructField("cost_variance_aud", DoubleType(), False),
                StructField("gross_margin_aud", DoubleType(), False),
                StructField("weather_delay_flag", BooleanType(), False),
                StructField("is_region_public_holiday", BooleanType(), False),
                StructField("precipitation_mm", DoubleType(), True),
                StructField("wind_speed_max_kmh", DoubleType(), True),
                StructField("temp_max_c", DoubleType(), True),
            ]
        )
    if table_name == "fact_field_timesheets":
        return StructType(
            [
                StructField("timesheet_id", StringType(), False),
                StructField("work_order_id", StringType(), False),
                StructField("date_key", LongType(), False),
                StructField("region_sk", LongType(), False),
                StructField("project_sk", LongType(), False),
                StructField("crew_sk", LongType(), False),
                StructField("crew_id", StringType(), False),
                StructField("work_date", StringType(), False),
                StructField("batch_month", StringType(), False),
                StructField("submitted_at_utc", StringType(), False),
                StructField("crew_rate_version", LongType(), False),
                StructField("hourly_rate_aud", DoubleType(), False),
                StructField("hours_worked", DoubleType(), False),
                StructField("regular_hours", DoubleType(), False),
                StructField("overtime_hours", DoubleType(), False),
                StructField("labor_cost_aud", DoubleType(), False),
                StructField("is_late_arrival", BooleanType(), False),
                StructField("is_region_public_holiday", BooleanType(), False),
                StructField("precipitation_mm", DoubleType(), True),
                StructField("wind_speed_max_kmh", DoubleType(), True),
                StructField("temp_max_c", DoubleType(), True),
                StructField("field_notes", StringType(), True),
            ]
        )
    raise KeyError(f"Unsupported Gold schema table: '{table_name}'")


def _pandas_to_spark_df(
    spark: SparkSession,
    df: pd.DataFrame,
    schema: StructType,
) -> DataFrame:
    """Sanitize pandas records and construct a Spark DataFrame with an explicit schema."""
    col_order = [field.name for field in schema.fields]
    records = sanitize_dataframe_records(df, column_order=col_order)
    return spark.createDataFrame(records, schema=schema)


def export_spark_df_to_parquet(
    df: DataFrame,
    target_file: Path,
    staging_dir: Path | None = None,
) -> Path:
    """Coalesce a Spark DataFrame to one Parquet file and atomically promote it."""
    active_staging = (
        Path(staging_dir)
        if staging_dir is not None
        else Path(tempfile.mkdtemp(prefix="opspulse_parquet_"))
    )
    df.coalesce(1).write.mode("overwrite").parquet(str(active_staging))
    return promote_staged_parquet(active_staging, Path(target_file))


def _read_silver_delta_as_pandas(
    spark: SparkSession,
    paths: LakehousePaths,
    source_name: str,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Read a configured Silver Delta table into a pandas DataFrame."""
    source_cfg = get_source_config(source_name, config=config)
    silver_path = paths.silver_table_path(source_cfg["silver_table"])
    return spark.read.format("delta").load(str(silver_path)).toPandas()


def run_gold_pipeline(
    spark: SparkSession,
    paths: LakehousePaths,
    config: dict[str, Any] | None = None,
    run_id: str | None = None,
    export_parquet: bool = True,
    include_operational_exports: bool = True,
) -> list[dict[str, Any]]:
    """Build all 6 Gold Delta tables, log stage='gold' audits, and export Parquet files."""
    from delta.tables import DeltaTable

    cfg = config if config is not None else load_config()
    active_run_id = run_id or generate_run_id(prefix="gold")
    pipeline_started_at = utc_now_iso()
    audit_records: list[dict[str, Any]] = []

    try:
        projects_df = load_reference_dataframe(paths, "projects.csv")
        crew_rate_history_df = load_reference_dataframe(paths, "crew_rate_history.csv")

        weather_df = _read_silver_delta_as_pandas(spark, paths, "open_meteo_weather", cfg)
        holidays_df = _read_silver_delta_as_pandas(spark, paths, "nager_au_holidays", cfg)
        invoices_df = _read_silver_delta_as_pandas(spark, paths, "erp_job_invoices", cfg)
        work_orders_df = _read_silver_delta_as_pandas(spark, paths, "field_work_orders_api", cfg)
        timesheets_df = _read_silver_delta_as_pandas(
            spark, paths, "subcontractor_timesheets", cfg
        )

        gold_tables = build_gold_star_schema(
            projects_df=projects_df,
            crew_rate_history_df=crew_rate_history_df,
            invoices_df=invoices_df,
            work_orders_df=work_orders_df,
            timesheets_df=timesheets_df,
            weather_df=weather_df,
            holidays_df=holidays_df,
            config=cfg,
        )

        for table_name in GOLD_TABLES:
            table_started_at = utc_now_iso()
            table_df = gold_tables[table_name]
            schema = _get_gold_spark_schema(table_name)
            spark_df = _pandas_to_spark_df(spark, table_df, schema)
            gold_path = paths.gold_table_path(table_name)
            gold_path.parent.mkdir(parents=True, exist_ok=True)
            (
                spark_df.write.format("delta")
                .mode("overwrite")
                .option("overwriteSchema", "true")
                .save(str(gold_path))
            )

            files_exported = 0
            if export_parquet:
                export_spark_df_to_parquet(
                    df=spark_df,
                    target_file=paths.gold_export_path(table_name),
                )
                files_exported = 1

            audit_records.append(
                build_gold_audit_record(
                    run_id=active_run_id,
                    table_name=table_name,
                    status="SUCCESS",
                    rows_written=len(table_df),
                    files_exported=files_exported,
                    started_at_utc=table_started_at,
                    finished_at_utc=utc_now_iso(),
                )
            )
    except Exception as exc:
        audit_records.append(
            build_gold_audit_record(
                run_id=active_run_id,
                table_name="gold_pipeline",
                status="FAILED",
                rows_written=0,
                files_exported=0,
                started_at_utc=pipeline_started_at,
                finished_at_utc=utc_now_iso(),
                error_message=str(exc),
            )
        )
        write_audit_records(audit_records, paths.pipeline_audit_table, spark=spark)
        raise

    # Append Gold audit rows BEFORE exporting pipeline_run_audit.parquet so counts match exactly.
    write_audit_records(audit_records, paths.pipeline_audit_table, spark=spark)

    if export_parquet and include_operational_exports:
        operational_paths = {
            "silver_quarantine": paths.silver_quarantine_table,
            "pipeline_run_audit": paths.pipeline_audit_table,
        }
        for op_name in OPERATIONAL_EXPORT_TABLES:
            op_delta_path = operational_paths[op_name]
            if DeltaTable.isDeltaTable(spark, str(op_delta_path)):
                op_df = spark.read.format("delta").load(str(op_delta_path))
                export_spark_df_to_parquet(
                    df=op_df,
                    target_file=paths.gold_export_path(op_name),
                )

    return audit_records
