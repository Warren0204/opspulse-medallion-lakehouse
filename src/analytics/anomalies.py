"""Past-only rolling z-score cost anomaly detection and manifest reconciliation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.config_loader import load_config

ANOMALY_OUTPUT_COLUMNS: tuple[str, ...] = (
    "date_key",
    "full_date",
    "region_sk",
    "region_code",
    "week_start_date",
    "actual_cost_aud",
    "estimated_cost_aud",
    "cost_variance_aud",
    "invoice_subtotal_aud",
    "work_order_count",
    "weather_delay_count",
    "rolling_14d_cost_mean_aud",
    "rolling_14d_cost_std_aud",
    "rolling_14d_cost_zscore",
    "rolling_14d_variance_zscore",
    "rolling_4w_cost_zscore",
    "rolling_4w_variance_zscore",
    "max_daily_zscore",
    "max_weekly_zscore",
    "max_anomaly_zscore",
    "is_daily_anomaly",
    "is_weekly_anomaly",
    "is_anomaly",
    "anomaly_severity",
    "anomaly_trigger_reason",
    "top_anomaly_work_order_id",
    "top_anomaly_project_id",
)


def _compute_past_rolling_zscore(
    series: pd.Series,
    window: int,
    min_periods: int,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute strictly past-only shift(1) rolling mean, sample std, and z-score."""
    shifted = series.shift(1)
    rolling_mean = shifted.rolling(window=window, min_periods=min_periods).mean()
    rolling_std = shifted.rolling(window=window, min_periods=min_periods).std(ddof=1)
    safe_std = rolling_std.where(rolling_std > 0.0, np.nan)
    zscore = (series - rolling_mean) / safe_std
    return rolling_mean, rolling_std, zscore


def build_daily_regional_cost_panel(
    fact_job_financials_df: pd.DataFrame,
    dim_date_df: pd.DataFrame,
    dim_region_df: pd.DataFrame,
    dim_project_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build complete daily regional cost and operational panel from Gold exports."""
    if dim_date_df.empty or dim_region_df.empty:
        raise ValueError("dim_date_df and dim_region_df must not be empty.")

    dates = dim_date_df[["date_key", "full_date"]].copy()
    dates["date_key"] = dates["date_key"].astype("int64")
    dates["full_date"] = dates["full_date"].astype(str)
    parsed_dt = pd.to_datetime(dates["full_date"], format="%Y-%m-%d")
    dates["week_start_date"] = (
        parsed_dt - pd.to_timedelta(parsed_dt.dt.weekday, unit="D")
    ).dt.strftime("%Y-%m-%d")

    regions = dim_region_df[["region_sk", "region_code"]].copy()
    regions["region_sk"] = regions["region_sk"].astype("int64")
    regions["region_code"] = regions["region_code"].astype(str)

    panel = dates.merge(regions, how="cross")

    if fact_job_financials_df.empty:
        panel["actual_cost_aud"] = 0.0
        panel["estimated_cost_aud"] = 0.0
        panel["cost_variance_aud"] = 0.0
        panel["invoice_subtotal_aud"] = 0.0
        panel["work_order_count"] = 0
        panel["weather_delay_count"] = 0
        panel["precipitation_mm"] = np.nan
        panel["wind_speed_max_kmh"] = np.nan
        panel["temp_max_c"] = np.nan
        panel["is_region_public_holiday"] = False
        panel["top_anomaly_work_order_id"] = None
        panel["top_anomaly_project_id"] = None
        return panel.sort_values(by=["region_sk", "date_key"], kind="mergesort").reset_index(
            drop=True
        )

    facts = fact_job_financials_df.copy()
    facts["date_key"] = facts["date_key"].astype("int64")
    facts["region_sk"] = facts["region_sk"].astype("int64")

    wo_facts = facts[facts["record_type"] == "WORK_ORDER"].copy()
    inv_facts = facts[facts["record_type"] == "INVOICE"].copy()

    if not wo_facts.empty:
        wo_facts["actual_cost_aud"] = pd.to_numeric(
            wo_facts["actual_cost_aud"], errors="coerce"
        ).fillna(0.0)
        wo_facts["estimated_cost_aud"] = pd.to_numeric(
            wo_facts["estimated_cost_aud"], errors="coerce"
        ).fillna(0.0)
        wo_facts["cost_variance_aud"] = pd.to_numeric(
            wo_facts["cost_variance_aud"], errors="coerce"
        ).fillna(0.0)
        wo_facts["_weather_delay_int"] = wo_facts["weather_delay_flag"].fillna(False).astype(bool).astype("int64")

        wo_agg = wo_facts.groupby(["region_sk", "date_key"], as_index=False).agg(
            actual_cost_aud=("actual_cost_aud", "sum"),
            estimated_cost_aud=("estimated_cost_aud", "sum"),
            cost_variance_aud=("cost_variance_aud", "sum"),
            work_order_count=("work_order_id", "count"),
            weather_delay_count=("_weather_delay_int", "sum"),
        )
        panel = panel.merge(wo_agg, on=["region_sk", "date_key"], how="left")

        ranked_wo = wo_facts.sort_values(
            by=["region_sk", "date_key", "cost_variance_aud", "actual_cost_aud", "work_order_id"],
            ascending=[True, True, False, False, True],
            kind="mergesort",
        ).drop_duplicates(subset=["region_sk", "date_key"], keep="first")

        top_wo = ranked_wo[["region_sk", "date_key", "work_order_id", "project_sk"]].rename(
            columns={"work_order_id": "top_anomaly_work_order_id"}
        )
        if dim_project_df is not None and not dim_project_df.empty:
            proj_map = dim_project_df[["project_sk", "project_id"]].copy()
            proj_map["project_sk"] = proj_map["project_sk"].astype("int64")
            proj_map["project_id"] = proj_map["project_id"].astype(str)
            top_wo["project_sk"] = top_wo["project_sk"].astype("int64")
            top_wo = top_wo.merge(proj_map, on="project_sk", how="left").rename(
                columns={"project_id": "top_anomaly_project_id"}
            )
        else:
            top_wo["top_anomaly_project_id"] = None

        panel = panel.merge(
            top_wo[
                ["region_sk", "date_key", "top_anomaly_work_order_id", "top_anomaly_project_id"]
            ],
            on=["region_sk", "date_key"],
            how="left",
        )
    else:
        panel["actual_cost_aud"] = 0.0
        panel["estimated_cost_aud"] = 0.0
        panel["cost_variance_aud"] = 0.0
        panel["work_order_count"] = 0
        panel["weather_delay_count"] = 0
        panel["top_anomaly_work_order_id"] = None
        panel["top_anomaly_project_id"] = None

    if not inv_facts.empty:
        inv_facts["subtotal_aud"] = pd.to_numeric(
            inv_facts["subtotal_aud"], errors="coerce"
        ).fillna(0.0)
        inv_agg = inv_facts.groupby(["region_sk", "date_key"], as_index=False).agg(
            invoice_subtotal_aud=("subtotal_aud", "sum"),
        )
        panel = panel.merge(inv_agg, on=["region_sk", "date_key"], how="left")
    else:
        panel["invoice_subtotal_aud"] = 0.0

    for col in ("precipitation_mm", "wind_speed_max_kmh", "temp_max_c"):
        if col in facts.columns:
            facts[col] = pd.to_numeric(facts[col], errors="coerce")
        else:
            facts[col] = np.nan

    if "is_region_public_holiday" in facts.columns:
        facts["_is_hol_bool"] = facts["is_region_public_holiday"].fillna(False).astype(bool)
    else:
        facts["_is_hol_bool"] = False

    env_agg = facts.groupby(["region_sk", "date_key"], as_index=False).agg(
        precipitation_mm=("precipitation_mm", "mean"),
        wind_speed_max_kmh=("wind_speed_max_kmh", "mean"),
        temp_max_c=("temp_max_c", "mean"),
        is_region_public_holiday=("_is_hol_bool", "any"),
    )
    panel = panel.merge(env_agg, on=["region_sk", "date_key"], how="left")

    for float_col in (
        "actual_cost_aud",
        "estimated_cost_aud",
        "cost_variance_aud",
        "invoice_subtotal_aud",
    ):
        panel[float_col] = pd.to_numeric(panel[float_col], errors="coerce").fillna(0.0).round(2).astype(
            "float64"
        )

    for int_col in ("work_order_count", "weather_delay_count"):
        panel[int_col] = pd.to_numeric(panel[int_col], errors="coerce").fillna(0).astype("int64")

    for env_col in ("precipitation_mm", "wind_speed_max_kmh", "temp_max_c"):
        panel[env_col] = pd.to_numeric(panel[env_col], errors="coerce").astype("float64")

    panel["is_region_public_holiday"] = (
        panel["is_region_public_holiday"].fillna(False).astype(bool)
    )
    for opt_col in ("top_anomaly_work_order_id", "top_anomaly_project_id"):
        panel[opt_col] = panel[opt_col].where(panel[opt_col].notna(), None).astype(object)

    return panel.sort_values(by=["region_sk", "date_key"], kind="mergesort").reset_index(drop=True)


def detect_cost_anomalies(
    daily_panel_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Detect daily (14-day) and weekly (4-week) cost anomalies using shift(1) z-scores."""
    cfg = config if config is not None else load_config()
    quality_cfg = cfg["quality"]
    window_days = int(quality_cfg["anomaly_rolling_window_days"])
    window_weeks = int(quality_cfg["anomaly_rolling_window_weeks"])
    threshold = float(quality_cfg["anomaly_zscore_threshold"])

    min_periods_daily = max(2, min(7, window_days))
    min_periods_weekly = max(2, min(3, window_weeks))

    df = daily_panel_df.copy()
    if df.empty:
        return pd.DataFrame(columns=list(ANOMALY_OUTPUT_COLUMNS))

    df = df.sort_values(by=["region_code", "full_date"], kind="mergesort").reset_index(drop=True)

    daily_cost_mean = pd.Series(np.nan, index=df.index, dtype="float64")
    daily_cost_std = pd.Series(np.nan, index=df.index, dtype="float64")
    daily_cost_z = pd.Series(np.nan, index=df.index, dtype="float64")
    daily_var_z = pd.Series(np.nan, index=df.index, dtype="float64")

    for _, group_idx in df.groupby("region_code", sort=False).groups.items():
        idx = pd.Index(group_idx)
        c_mean, c_std, c_z = _compute_past_rolling_zscore(
            df.loc[idx, "actual_cost_aud"].astype("float64"),
            window=window_days,
            min_periods=min_periods_daily,
        )
        _, _, v_z = _compute_past_rolling_zscore(
            df.loc[idx, "cost_variance_aud"].astype("float64"),
            window=window_days,
            min_periods=min_periods_daily,
        )
        daily_cost_mean.loc[idx] = c_mean
        daily_cost_std.loc[idx] = c_std
        daily_cost_z.loc[idx] = c_z
        daily_var_z.loc[idx] = v_z

    df["rolling_14d_cost_mean_aud"] = daily_cost_mean.round(2).astype("float64")
    df["rolling_14d_cost_std_aud"] = daily_cost_std.round(2).astype("float64")
    df["rolling_14d_cost_zscore"] = daily_cost_z.astype("float64")
    df["rolling_14d_variance_zscore"] = daily_var_z.astype("float64")

    weekly = (
        df.groupby(["region_code", "week_start_date"], as_index=False)
        .agg(
            _wk_actual_cost=("actual_cost_aud", "sum"),
            _wk_cost_variance=("cost_variance_aud", "sum"),
        )
        .sort_values(by=["region_code", "week_start_date"], kind="mergesort")
        .reset_index(drop=True)
    )

    wk_cost_z = pd.Series(np.nan, index=weekly.index, dtype="float64")
    wk_var_z = pd.Series(np.nan, index=weekly.index, dtype="float64")
    for _, group_idx in weekly.groupby("region_code", sort=False).groups.items():
        idx = pd.Index(group_idx)
        _, _, c_z = _compute_past_rolling_zscore(
            weekly.loc[idx, "_wk_actual_cost"].astype("float64"),
            window=window_weeks,
            min_periods=min_periods_weekly,
        )
        _, _, v_z = _compute_past_rolling_zscore(
            weekly.loc[idx, "_wk_cost_variance"].astype("float64"),
            window=window_weeks,
            min_periods=min_periods_weekly,
        )
        wk_cost_z.loc[idx] = c_z
        wk_var_z.loc[idx] = v_z

    weekly["rolling_4w_cost_zscore"] = wk_cost_z.astype("float64")
    weekly["rolling_4w_variance_zscore"] = wk_var_z.astype("float64")

    df = df.merge(
        weekly[
            [
                "region_code",
                "week_start_date",
                "rolling_4w_cost_zscore",
                "rolling_4w_variance_zscore",
            ]
        ],
        on=["region_code", "week_start_date"],
        how="left",
    )

    daily_cost_flag = (df["rolling_14d_cost_zscore"] > threshold).fillna(False).astype(bool)
    daily_var_flag = (df["rolling_14d_variance_zscore"] > threshold).fillna(False).astype(bool)
    weekly_cost_flag = (df["rolling_4w_cost_zscore"] > threshold).fillna(False).astype(bool)
    weekly_var_flag = (df["rolling_4w_variance_zscore"] > threshold).fillna(False).astype(bool)

    df["is_daily_anomaly"] = (daily_cost_flag | daily_var_flag).astype(bool)
    df["is_weekly_anomaly"] = (weekly_cost_flag | weekly_var_flag).astype(bool)
    # Prevent weekly broadcast across 7 days from flagging quiet days as daily anomalies.
    df["is_anomaly"] = df["is_daily_anomaly"].copy()

    df["max_daily_zscore"] = np.fmax(
        df["rolling_14d_cost_zscore"].to_numpy(dtype=np.float64),
        df["rolling_14d_variance_zscore"].to_numpy(dtype=np.float64),
    )
    df["max_weekly_zscore"] = np.fmax(
        df["rolling_4w_cost_zscore"].to_numpy(dtype=np.float64),
        df["rolling_4w_variance_zscore"].to_numpy(dtype=np.float64),
    )
    df["max_anomaly_zscore"] = np.fmax(
        df["max_daily_zscore"].to_numpy(dtype=np.float64),
        df["max_weekly_zscore"].to_numpy(dtype=np.float64),
    )

    severities: list[str] = []
    reasons: list[str] = []
    for is_d, is_w, dc, dv, max_dz in zip(
        df["is_daily_anomaly"].tolist(),
        df["is_weekly_anomaly"].tolist(),
        daily_cost_flag.tolist(),
        daily_var_flag.tolist(),
        df["max_daily_zscore"].tolist(),
        strict=True,
    ):
        if not is_d:
            severities.append("NONE")
            reasons.append("WEEKLY_CONTEXT_ONLY" if is_w else "NONE")
            continue

        if np.isfinite(max_dz) and max_dz >= 10.0:
            severities.append("CRITICAL")
        elif np.isfinite(max_dz) and max_dz >= 5.0:
            severities.append("HIGH")
        else:
            severities.append("ELEVATED")

        if dc and dv:
            base = "DAILY_COST_AND_VARIANCE"
        elif dc:
            base = "DAILY_COST_SPIKE"
        else:
            base = "DAILY_VARIANCE_SPIKE"
        reasons.append(f"{base}+WEEKLY" if is_w else base)

    df["anomaly_severity"] = severities
    df["anomaly_trigger_reason"] = reasons

    for opt_col in ("top_anomaly_work_order_id", "top_anomaly_project_id"):
        if opt_col not in df.columns:
            df[opt_col] = None
        df[opt_col] = df[opt_col].where(df[opt_col].notna(), None).astype(object)

    result = (
        df[list(ANOMALY_OUTPUT_COLUMNS)]
        .sort_values(by=["date_key", "region_sk"], kind="mergesort")
        .reset_index(drop=True)
    )
    return result


def reconcile_planted_anomalies(
    anomalies_df: pd.DataFrame,
    planted_anomalies: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reconcile detected daily and weekly anomalies against planted ground truth."""
    if not planted_anomalies:
        return {
            "planted_count": 0,
            "daily_matched_count": 0,
            "daily_recall": 0.0,
            "weekly_matched_count": 0,
            "weekly_recall": 0.0,
            "both_matched_count": 0,
            "both_recall": 0.0,
            "top_work_order_matched_count": 0,
            "missing_daily_work_order_ids": [],
            "missing_weekly_work_order_ids": [],
            "details": [],
        }

    lookup = anomalies_df.set_index(["region_code", "full_date"], drop=False)
    details: list[dict[str, Any]] = []
    daily_hits = 0
    weekly_hits = 0
    both_hits = 0
    top_wo_hits = 0
    missing_daily: list[str] = []
    missing_weekly: list[str] = []

    for item in planted_anomalies:
        wo_id = str(item["work_order_id"])
        region = str(item["region_code"])
        sched_date = str(item["scheduled_date"])
        key = (region, sched_date)

        if key not in lookup.index:
            missing_daily.append(wo_id)
            missing_weekly.append(wo_id)
            details.append(
                {
                    "work_order_id": wo_id,
                    "region_code": region,
                    "scheduled_date": sched_date,
                    "found_in_panel": False,
                    "is_daily_anomaly": False,
                    "is_weekly_anomaly": False,
                    "top_wo_matched": False,
                    "rolling_14d_cost_zscore": None,
                    "rolling_14d_variance_zscore": None,
                    "rolling_4w_cost_zscore": None,
                    "rolling_4w_variance_zscore": None,
                }
            )
            continue

        row = lookup.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        is_daily = bool(row["is_daily_anomaly"])
        is_weekly = bool(row["is_weekly_anomaly"])
        top_wo = row["top_anomaly_work_order_id"]
        top_wo_matched = str(top_wo) == wo_id if top_wo is not None else False

        if is_daily:
            daily_hits += 1
        else:
            missing_daily.append(wo_id)
        if is_weekly:
            weekly_hits += 1
        else:
            missing_weekly.append(wo_id)
        if is_daily and is_weekly:
            both_hits += 1
        if top_wo_matched:
            top_wo_hits += 1

        def _round_or_none(val: Any) -> float | None:
            fval = float(val)
            return round(fval, 2) if np.isfinite(fval) else None

        details.append(
            {
                "work_order_id": wo_id,
                "region_code": region,
                "scheduled_date": sched_date,
                "found_in_panel": True,
                "is_daily_anomaly": is_daily,
                "is_weekly_anomaly": is_weekly,
                "top_wo_matched": top_wo_matched,
                "rolling_14d_cost_zscore": _round_or_none(row["rolling_14d_cost_zscore"]),
                "rolling_14d_variance_zscore": _round_or_none(row["rolling_14d_variance_zscore"]),
                "rolling_4w_cost_zscore": _round_or_none(row["rolling_4w_cost_zscore"]),
                "rolling_4w_variance_zscore": _round_or_none(row["rolling_4w_variance_zscore"]),
            }
        )

    total = len(planted_anomalies)
    return {
        "planted_count": total,
        "daily_matched_count": daily_hits,
        "daily_recall": round(daily_hits / total, 4),
        "weekly_matched_count": weekly_hits,
        "weekly_recall": round(weekly_hits / total, 4),
        "both_matched_count": both_hits,
        "both_recall": round(both_hits / total, 4),
        "top_work_order_matched_count": top_wo_hits,
        "missing_daily_work_order_ids": missing_daily,
        "missing_weekly_work_order_ids": missing_weekly,
        "details": details,
    }
