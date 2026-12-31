"""Leakage-free walk-forward LightGBM forecasting, TreeSHAP explainability, and exports."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import shap
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.analytics.anomalies import (
    build_daily_regional_cost_panel,
    detect_cost_anomalies,
    reconcile_planted_anomalies,
)
from src.paths import LakehousePaths
from src.utils.audit import (
    build_analytics_audit_record,
    generate_run_id,
    utc_now_iso,
    write_json_atomic,
)
from src.utils.config_loader import load_config

matplotlib.use("Agg")

FORBIDDEN_SAME_DAY_COLUMNS: frozenset[str] = frozenset(
    {
        "actual_cost_aud",
        "estimated_cost_aud",
        "cost_variance_aud",
        "work_order_count",
        "weather_delay_count",
        "invoice_subtotal_aud",
    }
)

FEATURE_COLUMNS: tuple[str, ...] = (
    # Known calendar, region, project capacity, and weather covariates
    "region_sk",
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "week_of_year",
    "is_weekend",
    "is_au_public_holiday",
    "is_region_public_holiday",
    "region_active_project_count",
    "region_total_budget_aud",
    "precipitation_mm",
    "wind_speed_max_kmh",
    "temp_max_c",
    # Strictly past-only shift(1) operational lags and rolling statistics
    "cost_lag_1d",
    "cost_lag_7d",
    "cost_lag_14d",
    "cost_lag_28d",
    "cost_roll_7d_mean",
    "cost_roll_14d_mean",
    "cost_roll_14d_std",
    "cost_roll_28d_mean",
    "cost_roll_28d_std",
    "variance_roll_14d_mean",
    "wo_count_roll_7d_mean",
    "wo_count_roll_14d_mean",
    "weather_delay_rate_14d",
    "invoice_roll_14d_mean",
)

FORECAST_ANOMALY_EXPORT_COLUMNS: tuple[str, ...] = (
    "date_key",
    "full_date",
    "region_sk",
    "region_code",
    "week_start_date",
    "record_split",
    "cv_fold",
    "actual_cost_aud",
    "estimated_cost_aud",
    "cost_variance_aud",
    "invoice_subtotal_aud",
    "work_order_count",
    "weather_delay_count",
    "lgbm_pred_cost_aud",
    "seasonal_naive_pred_cost_aud",
    "lgbm_abs_error_aud",
    "seasonal_naive_abs_error_aud",
    "rolling_14d_cost_mean_aud",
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
    "top_shap_feature",
    "top_shap_impact_aud",
)

SHAP_IMPORTANCE_COLUMNS: tuple[str, ...] = (
    "feature_rank",
    "feature_name",
    "mean_abs_shap_aud",
    "mean_shap_aud",
    "std_abs_shap_aud",
    "pct_total_importance",
    "direction_sign",
)

CV_METRICS_COLUMNS: tuple[str, ...] = (
    "fold_id",
    "model_name",
    "train_start_date",
    "train_end_date",
    "val_start_date",
    "val_end_date",
    "n_obs",
    "wape",
    "mape",
    "mae_aud",
    "rmse_aud",
)


def _atomic_copy_replace(local_source: Path, target_file: Path) -> Path:
    """Copy a local temp artifact into target_file.parent and atomically os.replace it."""
    dest_path = Path(target_file)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    sibling_tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(dest_path.parent),
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_handle:
            sibling_tmp = Path(tmp_handle.name)

        shutil.copy2(local_source, sibling_tmp)
        if dest_path.is_dir():
            shutil.rmtree(dest_path)
        os.replace(sibling_tmp, dest_path)
        sibling_tmp = None
        return dest_path
    finally:
        if sibling_tmp is not None and sibling_tmp.exists():
            sibling_tmp.unlink()


def load_gold_export_tables(
    paths: LakehousePaths,
    table_names: Sequence[str] = (
        "fact_job_financials",
        "dim_date",
        "dim_region",
        "dim_project",
    ),
) -> dict[str, pd.DataFrame]:
    """Load Milestone 4 Gold Parquet exports into pandas DataFrames via DuckDB."""
    tables: dict[str, pd.DataFrame] = {}
    conn = duckdb.connect(database=":memory:")
    try:
        for table_name in table_names:
            pq_path = paths.gold_export_path(table_name)
            if not pq_path.is_file():
                raise FileNotFoundError(f"Required Gold Parquet export not found: {pq_path}")
            escaped = pq_path.as_posix().replace("'", "''")
            tables[table_name] = conn.execute(
                f"SELECT * FROM read_parquet('{escaped}')"
            ).fetchdf()
    finally:
        conn.close()
    return tables


def write_parquet_atomic(df: pd.DataFrame, target_file: Path) -> Path:
    """Write a DataFrame to SNAPPY Parquet via local DuckDB temp file and atomic replace."""
    dest_path = Path(target_file)
    local_dir = Path(tempfile.mkdtemp(prefix="opspulse_pq_"))
    local_pq = local_dir / "export.parquet"
    conn = duckdb.connect(database=":memory:")
    try:
        conn.register("_export_df", df)
        escaped = local_pq.as_posix().replace("'", "''")
        conn.execute(
            f"COPY _export_df TO '{escaped}' (FORMAT PARQUET, COMPRESSION SNAPPY)"
        )
        conn.unregister("_export_df")
        conn.close()
        return _atomic_copy_replace(local_pq, dest_path)
    finally:
        try:
            conn.close()
        except Exception:
            pass
        if local_dir.exists():
            shutil.rmtree(local_dir, ignore_errors=True)


def build_forecasting_features(
    daily_panel_df: pd.DataFrame,
    dim_date_df: pd.DataFrame,
    dim_region_df: pd.DataFrame,
    dim_project_df: pd.DataFrame,
) -> pd.DataFrame:
    """Engineer strictly causal features with past-only shift(1) lags and rolling windows."""
    leaked = set(FEATURE_COLUMNS) & FORBIDDEN_SAME_DAY_COLUMNS
    if leaked:
        raise ValueError(f"Forbidden same-day columns present in FEATURE_COLUMNS: {sorted(leaked)}")

    if daily_panel_df.empty:
        raise ValueError("daily_panel_df must not be empty.")

    df = daily_panel_df.copy()

    date_cols = [
        "date_key",
        "day_of_week",
        "day_of_month",
        "month",
        "quarter",
        "week_of_year",
        "is_weekend",
        "is_au_public_holiday",
    ]
    date_meta = dim_date_df[date_cols].copy()
    date_meta["date_key"] = date_meta["date_key"].astype("int64")
    df["date_key"] = df["date_key"].astype("int64")
    df = df.merge(date_meta, on="date_key", how="left")

    if not dim_region_df.empty:
        valid_region_sks = set(dim_region_df["region_sk"].astype("int64"))
        missing_regions = sorted(set(df["region_sk"].astype("int64")) - valid_region_sks)
        if missing_regions:
            raise ValueError(f"Unknown region_sk values in daily_panel_df: {missing_regions}")

    if not dim_project_df.empty:
        proj_agg = dim_project_df.groupby("region_code", as_index=False).agg(
            region_active_project_count=("project_id", "count"),
            region_total_budget_aud=("budget_aud", "sum"),
        )
        df = df.merge(proj_agg, on="region_code", how="left")
    else:
        df["region_active_project_count"] = 0
        df["region_total_budget_aud"] = 0.0

    df["region_active_project_count"] = (
        pd.to_numeric(df["region_active_project_count"], errors="coerce").fillna(0).astype("int64")
    )
    df["region_total_budget_aud"] = (
        pd.to_numeric(df["region_total_budget_aud"], errors="coerce").fillna(0.0).astype("float64")
    )

    for bool_col in ("is_weekend", "is_au_public_holiday", "is_region_public_holiday"):
        if bool_col in df.columns:
            df[bool_col] = df[bool_col].fillna(False).astype(bool).astype("int64")
        else:
            df[bool_col] = 0

    for env_col in ("precipitation_mm", "wind_speed_max_kmh", "temp_max_c"):
        if env_col in df.columns:
            df[env_col] = pd.to_numeric(df[env_col], errors="coerce").astype("float64")
        else:
            df[env_col] = np.nan

    df = df.sort_values(by=["region_code", "full_date"], kind="mergesort").reset_index(drop=True)

    lag_cols = [
        "cost_lag_1d",
        "cost_lag_7d",
        "cost_lag_14d",
        "cost_lag_28d",
        "cost_roll_7d_mean",
        "cost_roll_14d_mean",
        "cost_roll_14d_std",
        "cost_roll_28d_mean",
        "cost_roll_28d_std",
        "variance_roll_14d_mean",
        "wo_count_roll_7d_mean",
        "wo_count_roll_14d_mean",
        "weather_delay_rate_14d",
        "invoice_roll_14d_mean",
    ]
    for col in lag_cols:
        df[col] = np.nan

    for _, group_idx in df.groupby("region_code", sort=False).groups.items():
        idx = pd.Index(group_idx)
        cost = df.loc[idx, "actual_cost_aud"].astype("float64")
        variance = df.loc[idx, "cost_variance_aud"].astype("float64")
        wo_cnt = df.loc[idx, "work_order_count"].astype("float64")
        delay_cnt = df.loc[idx, "weather_delay_count"].astype("float64")
        invoice = df.loc[idx, "invoice_subtotal_aud"].astype("float64")

        cost_shift1 = cost.shift(1)
        var_shift1 = variance.shift(1)
        wo_shift1 = wo_cnt.shift(1)
        delay_shift1 = delay_cnt.shift(1)
        inv_shift1 = invoice.shift(1)

        df.loc[idx, "cost_lag_1d"] = cost.shift(1)
        df.loc[idx, "cost_lag_7d"] = cost.shift(7)
        df.loc[idx, "cost_lag_14d"] = cost.shift(14)
        df.loc[idx, "cost_lag_28d"] = cost.shift(28)

        df.loc[idx, "cost_roll_7d_mean"] = cost_shift1.rolling(7, min_periods=1).mean()
        df.loc[idx, "cost_roll_14d_mean"] = cost_shift1.rolling(14, min_periods=1).mean()
        df.loc[idx, "cost_roll_14d_std"] = cost_shift1.rolling(14, min_periods=2).std(ddof=1)
        df.loc[idx, "cost_roll_28d_mean"] = cost_shift1.rolling(28, min_periods=1).mean()
        df.loc[idx, "cost_roll_28d_std"] = cost_shift1.rolling(28, min_periods=2).std(ddof=1)
        df.loc[idx, "variance_roll_14d_mean"] = var_shift1.rolling(14, min_periods=1).mean()
        df.loc[idx, "wo_count_roll_7d_mean"] = wo_shift1.rolling(7, min_periods=1).mean()
        df.loc[idx, "wo_count_roll_14d_mean"] = wo_shift1.rolling(14, min_periods=1).mean()
        df.loc[idx, "invoice_roll_14d_mean"] = inv_shift1.rolling(14, min_periods=1).mean()

        delays_14d = delay_shift1.rolling(14, min_periods=1).sum()
        wos_14d = wo_shift1.rolling(14, min_periods=1).sum()
        delay_rate = delays_14d / wos_14d.where(wos_14d > 0.0, np.nan)
        delay_rate = delay_rate.where(wos_14d.isna() | (wos_14d > 0.0), 0.0)
        df.loc[idx, "weather_delay_rate_14d"] = delay_rate

    for col in ("region_sk", "day_of_week", "day_of_month", "month", "quarter", "week_of_year"):
        df[col] = df[col].astype("int64")

    return df.sort_values(by=["date_key", "region_sk"], kind="mergesort").reset_index(drop=True)


def compute_forecast_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute WAPE, positive-actual MAPE, MAE, and RMSE."""
    actual = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if actual.shape != pred.shape or actual.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of matching shape.")

    errors = np.abs(actual - pred)
    total_abs_actual = float(np.sum(np.abs(actual)))
    wape = float(np.sum(errors) / total_abs_actual) if total_abs_actual > 0.0 else 0.0

    pos_mask = actual > 0.0
    n_pos = int(np.sum(pos_mask))
    mape = float(np.mean(errors[pos_mask] / actual[pos_mask])) if n_pos > 0 else float("nan")
    mae = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))

    return {
        "wape": round(wape, 6),
        "mape": round(mape, 6) if np.isfinite(mape) else float("nan"),
        "mae_aud": round(mae, 2),
        "rmse_aud": round(rmse, 2),
        "n_obs": int(actual.size),
        "n_positive_actuals": n_pos,
    }


def generate_walk_forward_folds(
    dates: Sequence[str],
    n_folds: int = 4,
    fold_days: int = 7,
) -> list[dict[str, Any]]:
    """Generate expanding-window non-overlapping chronological walk-forward folds."""
    unique_dates = sorted(set(str(d) for d in dates))
    total_val_days = n_folds * fold_days
    if len(unique_dates) <= total_val_days:
        raise ValueError(
            f"Need strictly more than {total_val_days} unique dates for {n_folds} folds "
            f"of {fold_days} days; got {len(unique_dates)}."
        )

    train_start_date = unique_dates[0]
    first_val_idx = len(unique_dates) - total_val_days
    folds: list[dict[str, Any]] = []

    for fold_num in range(1, n_folds + 1):
        val_start_idx = first_val_idx + (fold_num - 1) * fold_days
        val_end_idx = val_start_idx + fold_days - 1
        train_end_idx = val_start_idx - 1

        train_end_date = unique_dates[train_end_idx]
        val_start_date = unique_dates[val_start_idx]
        val_end_date = unique_dates[val_end_idx]

        if not (train_end_date < val_start_date <= val_end_date):
            raise ValueError(
                f"Invalid fold ordering in fold_{fold_num}: "
                f"train_end={train_end_date}, val_start={val_start_date}, val_end={val_end_date}"
            )
        if folds and not (folds[-1]["val_end_date"] < val_start_date):
            raise ValueError(f"Overlapping walk-forward validation window in fold_{fold_num}.")

        folds.append(
            {
                "fold_number": fold_num,
                "fold_id": f"fold_{fold_num}",
                "train_start_date": train_start_date,
                "train_end_date": train_end_date,
                "val_start_date": val_start_date,
                "val_end_date": val_end_date,
            }
        )

    return folds


def _summarize_shap_matrix(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Aggregate a TreeSHAP attribution matrix into global importance rankings."""
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    mean_signed = np.mean(shap_values, axis=0)
    std_abs = np.std(np.abs(shap_values), axis=0, ddof=0)
    total_abs = float(np.sum(mean_abs))

    rows: list[dict[str, Any]] = []
    for fname, m_abs, m_signed, s_abs in zip(
        feature_names, mean_abs, mean_signed, std_abs, strict=True
    ):
        pct = (float(m_abs) / total_abs * 100.0) if total_abs > 0.0 else 0.0
        if m_signed > 1e-6:
            direction = "POSITIVE"
        elif m_signed < -1e-6:
            direction = "NEGATIVE"
        else:
            direction = "NEUTRAL"
        rows.append(
            {
                "feature_name": str(fname),
                "mean_abs_shap_aud": round(float(m_abs), 4),
                "mean_shap_aud": round(float(m_signed), 4),
                "std_abs_shap_aud": round(float(s_abs), 4),
                "pct_total_importance": round(pct, 4),
                "direction_sign": direction,
            }
        )

    imp_df = pd.DataFrame(rows)
    imp_df = imp_df.sort_values(
        by=["mean_abs_shap_aud", "feature_name"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    imp_df.insert(0, "feature_rank", pd.Series(range(1, len(imp_df) + 1), dtype="int64"))
    return imp_df[list(SHAP_IMPORTANCE_COLUMNS)]


def compute_shap_explanations(model: Any, X: pd.DataFrame) -> dict[str, Any]:
    """Compute cross-version safe TreeSHAP explanations and assert exact additivity."""
    if X.empty:
        raise ValueError("Feature matrix X must not be empty for SHAP computation.")

    explainer = shap.TreeExplainer(model)
    expected_value = float(np.ravel(explainer.expected_value)[0])
    raw_shap = explainer.shap_values(X)
    if isinstance(raw_shap, list):
        raw_shap = raw_shap[0]
    shap_values = np.asarray(raw_shap, dtype=np.float64)

    expected_shape = (len(X), len(X.columns))
    if shap_values.shape != expected_shape:
        raise ValueError(
            f"SHAP matrix shape mismatch: expected {expected_shape}, got {shap_values.shape}."
        )

    raw_preds = np.asarray(model.predict(X), dtype=np.float64)
    if not np.allclose(expected_value + shap_values.sum(axis=1), raw_preds, atol=1e-3):
        max_diff = float(np.max(np.abs((expected_value + shap_values.sum(axis=1)) - raw_preds)))
        raise ValueError(f"TreeSHAP additivity check failed (max_diff={max_diff:.6f} > 1e-3).")

    feature_names = list(X.columns)
    importance_df = _summarize_shap_matrix(shap_values, feature_names)

    top_idx = np.argmax(np.abs(shap_values), axis=1)
    top_features = [feature_names[int(col_i)] for col_i in top_idx]
    top_impacts = [
        round(float(shap_values[row_i, int(col_i)]), 2)
        for row_i, col_i in enumerate(top_idx)
    ]
    row_top_drivers_df = pd.DataFrame(
        {
            "top_shap_feature": top_features,
            "top_shap_impact_aud": pd.Series(top_impacts, dtype="float64"),
        },
        index=X.index,
    )

    return {
        "expected_value": expected_value,
        "shap_values": shap_values,
        "importance_df": importance_df,
        "row_top_drivers_df": row_top_drivers_df,
    }


def run_walk_forward_cv(
    features_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Execute 4-week expanding-window CV comparing LightGBM vs. seasonal naive."""
    cfg = config if config is not None else load_config()
    n_folds = int(cfg["quality"]["forecast_horizon_weeks"])
    active_seed = int(seed if seed is not None else cfg["project"]["seed"])

    df = features_df.sort_values(by=["date_key", "region_sk"], kind="mergesort").reset_index(
        drop=True
    )
    folds = generate_walk_forward_folds(df["full_date"].tolist(), n_folds=n_folds, fold_days=7)

    pred_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    oof_shap_blocks: list[np.ndarray] = []
    row_shap_frames: list[pd.DataFrame] = []

    last_model: lgb.LGBMRegressor | None = None
    last_X_val: pd.DataFrame | None = None

    for fold in folds:
        train_mask = df["full_date"] <= fold["train_end_date"]
        val_mask = (df["full_date"] >= fold["val_start_date"]) & (
            df["full_date"] <= fold["val_end_date"]
        )
        train_df = df.loc[train_mask].copy()
        val_df = df.loc[val_mask].copy()

        if train_df.empty or val_df.empty:
            raise ValueError(f"Empty train or validation partition in {fold['fold_id']}.")

        X_train = train_df[list(FEATURE_COLUMNS)].astype("float64")
        y_train = train_df["actual_cost_aud"].to_numpy(dtype=np.float64)
        X_val = val_df[list(FEATURE_COLUMNS)].astype("float64")
        y_val = val_df["actual_cost_aud"].to_numpy(dtype=np.float64)

        model = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=active_seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbose=-1,
        )
        model.fit(X_train, y_train)

        lgbm_pred = np.clip(np.asarray(model.predict(X_val), dtype=np.float64), 0.0, None)
        naive_series = (
            val_df["cost_lag_7d"].fillna(val_df["cost_roll_28d_mean"]).fillna(0.0)
        )
        naive_pred = np.clip(naive_series.to_numpy(dtype=np.float64), 0.0, None)

        shap_result = compute_shap_explanations(model, X_val)
        oof_shap_blocks.append(shap_result["shap_values"])

        row_shap_block = pd.DataFrame(
            {
                "date_key": val_df["date_key"].astype("int64").to_numpy(),
                "region_sk": val_df["region_sk"].astype("int64").to_numpy(),
                "top_shap_feature": shap_result["row_top_drivers_df"]["top_shap_feature"].to_numpy(),
                "top_shap_impact_aud": shap_result["row_top_drivers_df"][
                    "top_shap_impact_aud"
                ].to_numpy(dtype=np.float64),
            }
        )
        row_shap_frames.append(row_shap_block)

        pred_block = pd.DataFrame(
            {
                "date_key": val_df["date_key"].astype("int64").to_numpy(),
                "full_date": val_df["full_date"].astype(str).to_numpy(),
                "region_sk": val_df["region_sk"].astype("int64").to_numpy(),
                "region_code": val_df["region_code"].astype(str).to_numpy(),
                "cv_fold": np.full(len(val_df), fold["fold_number"], dtype=np.int64),
                "actual_cost_aud": np.round(y_val, 2),
                "lgbm_pred_cost_aud": np.round(lgbm_pred, 2),
                "seasonal_naive_pred_cost_aud": np.round(naive_pred, 2),
            }
        )
        pred_frames.append(pred_block)

        for model_name, preds in (("lightgbm", lgbm_pred), ("seasonal_naive", naive_pred)):
            metrics = compute_forecast_metrics(y_val, preds)
            metric_rows.append(
                {
                    "fold_id": fold["fold_id"],
                    "model_name": model_name,
                    "train_start_date": fold["train_start_date"],
                    "train_end_date": fold["train_end_date"],
                    "val_start_date": fold["val_start_date"],
                    "val_end_date": fold["val_end_date"],
                    "n_obs": metrics["n_obs"],
                    "wape": metrics["wape"],
                    "mape": metrics["mape"],
                    "mae_aud": metrics["mae_aud"],
                    "rmse_aud": metrics["rmse_aud"],
                }
            )

        last_model = model
        last_X_val = X_val.copy()

    predictions_df = (
        pd.concat(pred_frames, ignore_index=True)
        .sort_values(by=["date_key", "region_sk"], kind="mergesort")
        .reset_index(drop=True)
    )
    row_shap_df = (
        pd.concat(row_shap_frames, ignore_index=True)
        .sort_values(by=["date_key", "region_sk"], kind="mergesort")
        .reset_index(drop=True)
    )

    overall_metrics: dict[str, dict[str, float]] = {}
    overall_y = predictions_df["actual_cost_aud"].to_numpy(dtype=np.float64)
    for model_name, pred_col in (
        ("lightgbm", "lgbm_pred_cost_aud"),
        ("seasonal_naive", "seasonal_naive_pred_cost_aud"),
    ):
        metrics = compute_forecast_metrics(
            overall_y, predictions_df[pred_col].to_numpy(dtype=np.float64)
        )
        overall_metrics[model_name] = metrics
        metric_rows.append(
            {
                "fold_id": "overall",
                "model_name": model_name,
                "train_start_date": folds[0]["train_start_date"],
                "train_end_date": folds[-1]["train_end_date"],
                "val_start_date": folds[0]["val_start_date"],
                "val_end_date": folds[-1]["val_end_date"],
                "n_obs": metrics["n_obs"],
                "wape": metrics["wape"],
                "mape": metrics["mape"],
                "mae_aud": metrics["mae_aud"],
                "rmse_aud": metrics["rmse_aud"],
            }
        )

    cv_metrics_df = pd.DataFrame(metric_rows, columns=list(CV_METRICS_COLUMNS))
    oof_shap_matrix = np.vstack(oof_shap_blocks)
    shap_importance_df = _summarize_shap_matrix(oof_shap_matrix, FEATURE_COLUMNS)

    return {
        "folds": folds,
        "predictions_df": predictions_df,
        "cv_metrics_df": cv_metrics_df,
        "overall_metrics": overall_metrics,
        "shap_importance_df": shap_importance_df,
        "row_shap_df": row_shap_df,
        "last_model": last_model,
        "last_X_val": last_X_val,
    }


def export_shap_driver_chart(
    importance_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 12,
) -> Path:
    """Render top SHAP feature drivers to PNG atomically via local temp and os.replace."""
    if importance_df.empty:
        raise ValueError("importance_df must not be empty for chart export.")

    plot_df = (
        importance_df.sort_values(by=["mean_abs_shap_aud", "feature_name"], ascending=[False, True])
        .head(top_n)
        .iloc[::-1]
        .copy()
    )

    color_map = {
        "POSITIVE": "#1f77b4",
        "NEGATIVE": "#d62728",
        "NEUTRAL": "#7f7f7f",
    }
    colors = [color_map.get(str(sign), "#1f77b4") for sign in plot_df["direction_sign"]]

    fig = Figure(figsize=(10, 6), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.barh(plot_df["feature_name"], plot_df["mean_abs_shap_aud"], color=colors)
    ax.set_title("OpsPulse Daily Regional Cost Forecast - Top SHAP Drivers (OOF)")
    ax.set_xlabel("Mean |SHAP| Impact (AUD)")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()

    local_dir = Path(tempfile.mkdtemp(prefix="opspulse_chart_"))
    local_png = local_dir / "shap_feature_drivers.png"
    try:
        fig.savefig(local_png, format="png", dpi=150)
        return _atomic_copy_replace(local_png, Path(output_path))
    finally:
        if local_dir.exists():
            shutil.rmtree(local_dir, ignore_errors=True)


def assemble_gold_forecast_and_anomalies(
    features_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    cv_predictions_df: pd.DataFrame,
    row_shap_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble the unified daily regional forecast, anomaly, and SHAP Gold mart."""
    merged = anomalies_df.copy()
    merged["date_key"] = merged["date_key"].astype("int64")
    merged["region_sk"] = merged["region_sk"].astype("int64")

    if not features_df.empty:
        expected_keys = features_df[["date_key", "region_sk"]].drop_duplicates()
        if len(expected_keys) != len(merged):
            raise ValueError(
                f"Spine mismatch between features_df ({len(expected_keys)}) "
                f"and anomalies_df ({len(merged)})."
            )

    preds = cv_predictions_df[
        [
            "date_key",
            "region_sk",
            "cv_fold",
            "lgbm_pred_cost_aud",
            "seasonal_naive_pred_cost_aud",
        ]
    ].copy()
    preds["date_key"] = preds["date_key"].astype("int64")
    preds["region_sk"] = preds["region_sk"].astype("int64")

    merged = merged.merge(preds, on=["date_key", "region_sk"], how="left")
    merged["record_split"] = np.where(merged["cv_fold"].notna(), "BACKTEST", "HISTORY")
    merged["cv_fold"] = pd.array(merged["cv_fold"], dtype="Int64")

    is_backtest = merged["record_split"] == "BACKTEST"
    merged["lgbm_abs_error_aud"] = np.where(
        is_backtest,
        np.round(
            np.abs(
                merged["actual_cost_aud"].astype("float64")
                - merged["lgbm_pred_cost_aud"].astype("float64")
            ),
            2,
        ),
        np.nan,
    )
    merged["seasonal_naive_abs_error_aud"] = np.where(
        is_backtest,
        np.round(
            np.abs(
                merged["actual_cost_aud"].astype("float64")
                - merged["seasonal_naive_pred_cost_aud"].astype("float64")
            ),
            2,
        ),
        np.nan,
    )

    if row_shap_df is not None and not row_shap_df.empty:
        shap_cols = row_shap_df[
            ["date_key", "region_sk", "top_shap_feature", "top_shap_impact_aud"]
        ].copy()
        shap_cols["date_key"] = shap_cols["date_key"].astype("int64")
        shap_cols["region_sk"] = shap_cols["region_sk"].astype("int64")
        merged = merged.merge(shap_cols, on=["date_key", "region_sk"], how="left")
    else:
        merged["top_shap_feature"] = None
        merged["top_shap_impact_aud"] = np.nan

    merged["top_shap_feature"] = (
        merged["top_shap_feature"].where(merged["top_shap_feature"].notna(), None).astype(object)
    )
    merged["top_shap_impact_aud"] = pd.to_numeric(
        merged["top_shap_impact_aud"], errors="coerce"
    ).astype("float64")

    for opt_col in ("top_anomaly_work_order_id", "top_anomaly_project_id"):
        merged[opt_col] = merged[opt_col].where(merged[opt_col].notna(), None).astype(object)

    result = (
        merged[list(FORECAST_ANOMALY_EXPORT_COLUMNS)]
        .sort_values(by=["date_key", "region_sk"], kind="mergesort")
        .reset_index(drop=True)
    )
    return result


def run_milestone5_analytics(
    paths: LakehousePaths,
    config: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run forecasting, anomaly detection, TreeSHAP explainability, and atomic exports."""
    cfg = config if config is not None else load_config()
    active_run_id = run_id or generate_run_id(prefix="analytics")
    started_at = utc_now_iso()

    try:
        tables = load_gold_export_tables(paths)
        daily_panel = build_daily_regional_cost_panel(
            fact_job_financials_df=tables["fact_job_financials"],
            dim_date_df=tables["dim_date"],
            dim_region_df=tables["dim_region"],
            dim_project_df=tables["dim_project"],
        )
        anomalies_df = detect_cost_anomalies(daily_panel, config=cfg)
        features_df = build_forecasting_features(
            daily_panel_df=daily_panel,
            dim_date_df=tables["dim_date"],
            dim_region_df=tables["dim_region"],
            dim_project_df=tables["dim_project"],
        )
        cv_result = run_walk_forward_cv(features_df, config=cfg, seed=int(cfg["project"]["seed"]))
        export_df = assemble_gold_forecast_and_anomalies(
            features_df=features_df,
            anomalies_df=anomalies_df,
            cv_predictions_df=cv_result["predictions_df"],
            row_shap_df=cv_result["row_shap_df"],
        )

        anomaly_reconciliation: dict[str, Any] | None = None
        if paths.defects_manifest_file.is_file():
            manifest = json.loads(paths.defects_manifest_file.read_text(encoding="utf-8"))
            planted = manifest.get("planted_cost_anomalies", [])
            anomaly_reconciliation = reconcile_planted_anomalies(anomalies_df, planted)

        forecast_pq = write_parquet_atomic(
            export_df, paths.gold_export_path("gold_forecast_and_anomalies")
        )
        shap_pq = write_parquet_atomic(
            cv_result["shap_importance_df"],
            paths.gold_export_path("gold_shap_feature_importance"),
        )
        metrics_pq = write_parquet_atomic(
            cv_result["cv_metrics_df"],
            paths.gold_export_path("gold_forecast_cv_metrics"),
        )
        chart_path = export_shap_driver_chart(
            cv_result["shap_importance_df"],
            paths.gold_artifact_path("shap_feature_drivers.png"),
        )

        exported_files = {
            "gold_forecast_and_anomalies": str(forecast_pq),
            "gold_shap_feature_importance": str(shap_pq),
            "gold_forecast_cv_metrics": str(metrics_pq),
            "shap_feature_drivers_chart": str(chart_path),
        }

        audit_record = build_analytics_audit_record(
            run_id=active_run_id,
            source_name="milestone5_forecast_anomalies_shap",
            status="SUCCESS",
            rows_written=len(export_df),
            files_exported=len(exported_files),
            started_at_utc=started_at,
            finished_at_utc=utc_now_iso(),
        )
        audit_payload = {
            "status": "SUCCESS",
            "run_id": active_run_id,
            "record": audit_record,
            "overall_metrics": cv_result["overall_metrics"],
            "anomaly_counts": {
                "daily_anomaly_days": int(anomalies_df["is_daily_anomaly"].sum()),
                "weekly_anomaly_rows": int(anomalies_df["is_weekly_anomaly"].sum()),
                "primary_is_anomaly_count": int(anomalies_df["is_anomaly"].sum()),
            },
            "anomaly_reconciliation": anomaly_reconciliation,
            "top_5_shap_features": cv_result["shap_importance_df"].head(5).to_dict(
                orient="records"
            ),
            "exported_files": exported_files,
        }
        audit_path = write_json_atomic(paths.analytics_audit_file, audit_payload)

        return {
            "run_id": active_run_id,
            "export_df": export_df,
            "anomalies_df": anomalies_df,
            "cv_metrics_df": cv_result["cv_metrics_df"],
            "overall_metrics": cv_result["overall_metrics"],
            "shap_importance_df": cv_result["shap_importance_df"],
            "anomaly_reconciliation": anomaly_reconciliation,
            "exported_files": exported_files,
            "audit_path": str(audit_path),
            "audit_payload": audit_payload,
        }
    except Exception as exc:
        failed_record = build_analytics_audit_record(
            run_id=active_run_id,
            source_name="milestone5_forecast_anomalies_shap",
            status="FAILED",
            rows_written=0,
            files_exported=0,
            started_at_utc=started_at,
            finished_at_utc=utc_now_iso(),
            error_message=str(exc),
        )
        write_json_atomic(
            paths.analytics_audit_file,
            {
                "status": "FAILED",
                "run_id": active_run_id,
                "record": failed_record,
                "error_message": str(exc),
            },
        )
        raise
