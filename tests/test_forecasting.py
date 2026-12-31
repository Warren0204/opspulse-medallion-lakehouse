"""Zero-PySpark unit tests for walk-forward LightGBM forecasting, SHAP, and exports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.analytics.anomalies import build_daily_regional_cost_panel
from src.analytics.forecasting import (
    CV_METRICS_COLUMNS,
    FEATURE_COLUMNS,
    FORBIDDEN_SAME_DAY_COLUMNS,
    FORECAST_ANOMALY_EXPORT_COLUMNS,
    SHAP_IMPORTANCE_COLUMNS,
    build_forecasting_features,
    compute_shap_explanations,
    generate_walk_forward_folds,
    run_milestone5_analytics,
    run_walk_forward_cv,
    write_parquet_atomic,
)
from src.ingestion.data_generator import generate_all_sources
from src.paths import get_paths
from src.quality.contracts import load_valid_project_ids
from src.transformations.gold_star_schema import (
    build_gold_star_schema,
    load_reference_dataframe,
)
from src.transformations.silver_merge import prepare_silver_batch
from src.utils.config_loader import load_config


def _read_csv_bronze(paths, subdir: str, pattern: str, source_name: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(paths.raw_source_dir(subdir).glob(pattern)):
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        df["_ingest_run_id"] = "bronze_001"
        df["_ingested_at_utc"] = "2025-12-31T23:59:59Z"
        df["_source_file"] = csv_path.relative_to(paths.raw).as_posix()
        df["_file_sha256"] = "a" * 64
        df["_source_system"] = source_name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _read_work_orders_bronze(paths) -> pd.DataFrame:
    rows: list[dict] = []
    for json_path in sorted(paths.raw_source_dir("field_work_orders_api").glob("**/page_*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        rel_path = json_path.relative_to(paths.raw).as_posix()
        for rec in payload["records"]:
            enriched = dict(rec)
            enriched["_ingest_run_id"] = "bronze_001"
            enriched["_ingested_at_utc"] = "2025-12-31T23:59:59Z"
            enriched["_source_file"] = rel_path
            enriched["_file_sha256"] = "b" * 64
            enriched["_source_system"] = "field_work_orders_api"
            rows.append(enriched)
    return pd.DataFrame(rows)


def _build_full_2025_lakehouse(tmp_path: Path) -> tuple[object, dict, dict, dict]:
    paths = get_paths(tmp_path, create=True)
    config = load_config()
    manifest = generate_all_sources(paths, config=config)
    valid_project_ids = load_valid_project_ids(paths)

    inv_silver = prepare_silver_batch(
        source_name="erp_job_invoices",
        bronze_df=_read_csv_bronze(paths, "erp_job_invoices", "invoices_*.csv", "erp_job_invoices"),
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
    )["valid_df"]
    wo_silver = prepare_silver_batch(
        source_name="field_work_orders_api",
        bronze_df=_read_work_orders_bronze(paths),
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
    )["valid_df"]
    ts_silver = prepare_silver_batch(
        source_name="subcontractor_timesheets",
        bronze_df=_read_csv_bronze(
            paths, "subcontractor_timesheets", "timesheets_*.csv", "subcontractor_timesheets"
        ),
        run_id="silver_001",
        config=config,
        valid_project_ids=valid_project_ids,
        valid_work_order_ids=set(wo_silver["work_order_id"]),
    )["valid_df"]

    gold = build_gold_star_schema(
        projects_df=load_reference_dataframe(paths, "projects.csv"),
        crew_rate_history_df=load_reference_dataframe(paths, "crew_rate_history.csv"),
        invoices_df=inv_silver,
        work_orders_df=wo_silver,
        timesheets_df=ts_silver,
        config=config,
    )
    return paths, config, manifest, gold


def test_no_pyspark_or_delta_imported() -> None:
    assert "pyspark" not in sys.modules
    assert "delta" not in sys.modules


def test_feature_columns_exclude_same_day_realized_columns() -> None:
    assert set(FEATURE_COLUMNS).isdisjoint(FORBIDDEN_SAME_DAY_COLUMNS)
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS))


def test_zero_future_target_leakage_bit_for_bit(tmp_path: Path) -> None:
    _, _, _, gold = _build_full_2025_lakehouse(tmp_path)
    base_panel = build_daily_regional_cost_panel(
        fact_job_financials_df=gold["fact_job_financials"],
        dim_date_df=gold["dim_date"],
        dim_region_df=gold["dim_region"],
        dim_project_df=gold["dim_project"],
    )

    cutoff_date = "2025-09-15"
    mutated_panel = base_panel.copy()
    future_mask = mutated_panel["full_date"] > cutoff_date
    for col in (
        "actual_cost_aud",
        "estimated_cost_aud",
        "cost_variance_aud",
        "invoice_subtotal_aud",
    ):
        mutated_panel.loc[future_mask, col] = mutated_panel.loc[future_mask, col] * 10.0 + 5000.0
    for col in ("work_order_count", "weather_delay_count"):
        mutated_panel.loc[future_mask, col] = mutated_panel.loc[future_mask, col] + 99

    base_feats = build_forecasting_features(
        base_panel, gold["dim_date"], gold["dim_region"], gold["dim_project"]
    )
    mut_feats = build_forecasting_features(
        mutated_panel, gold["dim_date"], gold["dim_region"], gold["dim_project"]
    )

    cols_to_check = ["date_key", "region_sk", *FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(
        base_feats.loc[base_feats["full_date"] <= cutoff_date, cols_to_check].reset_index(
            drop=True
        ),
        mut_feats.loc[mut_feats["full_date"] <= cutoff_date, cols_to_check].reset_index(drop=True),
    )

    # Also prove mutating realized operational columns ON cutoff_date leaves features ON cutoff_date unchanged.
    same_day_mut = base_panel.copy()
    on_cutoff = same_day_mut["full_date"] == cutoff_date
    same_day_mut.loc[on_cutoff, "actual_cost_aud"] += 999999.0
    same_day_mut.loc[on_cutoff, "cost_variance_aud"] += 999999.0
    same_day_mut.loc[on_cutoff, "work_order_count"] += 500
    same_day_mut.loc[on_cutoff, "weather_delay_count"] += 500
    same_day_mut.loc[on_cutoff, "invoice_subtotal_aud"] += 999999.0

    same_day_feats = build_forecasting_features(
        same_day_mut, gold["dim_date"], gold["dim_region"], gold["dim_project"]
    )
    pd.testing.assert_frame_equal(
        base_feats.loc[base_feats["full_date"] == cutoff_date, cols_to_check].reset_index(
            drop=True
        ),
        same_day_feats.loc[same_day_feats["full_date"] == cutoff_date, cols_to_check].reset_index(
            drop=True
        ),
    )


def test_walk_forward_folds_temporal_order_and_metrics(tmp_path: Path) -> None:
    _, config, _, gold = _build_full_2025_lakehouse(tmp_path)
    panel = build_daily_regional_cost_panel(
        fact_job_financials_df=gold["fact_job_financials"],
        dim_date_df=gold["dim_date"],
        dim_region_df=gold["dim_region"],
        dim_project_df=gold["dim_project"],
    )
    features = build_forecasting_features(
        panel, gold["dim_date"], gold["dim_region"], gold["dim_project"]
    )

    folds = generate_walk_forward_folds(features["full_date"].tolist(), n_folds=4, fold_days=7)
    assert len(folds) == 4
    for idx, fold in enumerate(folds):
        assert fold["train_start_date"] <= fold["train_end_date"]
        assert fold["train_end_date"] < fold["val_start_date"]
        assert fold["val_start_date"] <= fold["val_end_date"]
        if idx > 0:
            assert folds[idx - 1]["val_end_date"] < fold["val_start_date"]

    run_a = run_walk_forward_cv(features, config=config, seed=42)
    run_b = run_walk_forward_cv(features, config=config, seed=42)

    assert tuple(run_a["cv_metrics_df"].columns) == CV_METRICS_COLUMNS
    assert len(run_a["predictions_df"]) == 4 * 7 * 4
    assert (run_a["predictions_df"]["lgbm_pred_cost_aud"] >= 0.0).all()
    assert (run_a["predictions_df"]["seasonal_naive_pred_cost_aud"] >= 0.0).all()

    for model_name in ("lightgbm", "seasonal_naive"):
        metrics = run_a["overall_metrics"][model_name]
        assert np.isfinite(metrics["wape"])
        assert np.isfinite(metrics["mape"])
        assert np.isfinite(metrics["mae_aud"])
        assert np.isfinite(metrics["rmse_aud"])
        assert metrics["wape"] >= 0.0
        assert metrics["mape"] >= 0.0

    # Determinism check
    pd.testing.assert_frame_equal(run_a["predictions_df"], run_b["predictions_df"])
    pd.testing.assert_frame_equal(run_a["cv_metrics_df"], run_b["cv_metrics_df"])


def test_shap_additivity_shape_and_determinism(tmp_path: Path) -> None:
    _, config, _, gold = _build_full_2025_lakehouse(tmp_path)
    panel = build_daily_regional_cost_panel(
        fact_job_financials_df=gold["fact_job_financials"],
        dim_date_df=gold["dim_date"],
        dim_region_df=gold["dim_region"],
        dim_project_df=gold["dim_project"],
    )
    features = build_forecasting_features(
        panel, gold["dim_date"], gold["dim_region"], gold["dim_project"]
    )
    cv = run_walk_forward_cv(features, config=config, seed=42)

    model = cv["last_model"]
    X_val = cv["last_X_val"]
    shap_1 = compute_shap_explanations(model, X_val)
    shap_2 = compute_shap_explanations(model, X_val)

    assert isinstance(shap_1["expected_value"], float)
    assert shap_1["shap_values"].shape == (len(X_val), len(FEATURE_COLUMNS))
    np.testing.assert_allclose(
        shap_1["expected_value"] + shap_1["shap_values"].sum(axis=1),
        np.asarray(model.predict(X_val), dtype=np.float64),
        atol=1e-3,
    )
    np.testing.assert_allclose(shap_1["shap_values"], shap_2["shap_values"], atol=1e-12)

    imp = shap_1["importance_df"]
    assert tuple(imp.columns) == SHAP_IMPORTANCE_COLUMNS
    assert not imp.isna().any().any()
    assert abs(float(imp["pct_total_importance"].sum()) - 100.0) < 0.05
    pd.testing.assert_frame_equal(imp, shap_2["importance_df"])


def test_end_to_end_milestone5_pipeline_and_parquet_exports(tmp_path: Path) -> None:
    paths, config, _, gold = _build_full_2025_lakehouse(tmp_path)

    for table_name in ("fact_job_financials", "dim_date", "dim_region", "dim_project"):
        write_parquet_atomic(gold[table_name], paths.gold_export_path(table_name))

    result = run_milestone5_analytics(paths, config=config)

    forecast_pq = paths.gold_export_path("gold_forecast_and_anomalies")
    shap_pq = paths.gold_export_path("gold_shap_feature_importance")
    metrics_pq = paths.gold_export_path("gold_forecast_cv_metrics")
    chart_png = paths.gold_artifact_path("shap_feature_drivers.png")
    audit_json = paths.analytics_audit_file

    for artifact in (forecast_pq, shap_pq, metrics_pq, chart_png, audit_json):
        assert artifact.is_file(), f"Missing Milestone 5 artifact: {artifact}"
        assert artifact.stat().st_size > 0

    assert chart_png.stat().st_size > 1000

    # Verify via DuckDB (schema, row count, uniqueness, zero orphan FKs)
    conn = duckdb.connect(database=":memory:")
    try:
        fp = forecast_pq.as_posix().replace("'", "''")
        dp = paths.gold_export_path("dim_date").as_posix().replace("'", "''")
        rp = paths.gold_export_path("dim_region").as_posix().replace("'", "''")
        sp = shap_pq.as_posix().replace("'", "''")
        mp = metrics_pq.as_posix().replace("'", "''")

        export_check = conn.execute(f"SELECT * FROM read_parquet('{fp}')").fetchdf()
        assert tuple(export_check.columns) == FORECAST_ANOMALY_EXPORT_COLUMNS
        assert len(export_check) == 365 * 4

        dup_keys = conn.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT date_key, region_sk, COUNT(*) AS cnt
                FROM read_parquet('{fp}')
                GROUP BY date_key, region_sk
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
        assert dup_keys == 0

        orphan_dates = conn.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{fp}') f
            LEFT JOIN read_parquet('{dp}') d ON f.date_key = d.date_key
            WHERE d.date_key IS NULL
            """
        ).fetchone()[0]
        orphan_regions = conn.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{fp}') f
            LEFT JOIN read_parquet('{rp}') r ON f.region_sk = r.region_sk
            WHERE r.region_sk IS NULL
            """
        ).fetchone()[0]
        assert orphan_dates == 0
        assert orphan_regions == 0

        shap_df = conn.execute(f"SELECT * FROM read_parquet('{sp}')").fetchdf()
        assert tuple(shap_df.columns) == SHAP_IMPORTANCE_COLUMNS
        assert abs(float(shap_df["pct_total_importance"].sum()) - 100.0) < 0.05

        metrics_df = conn.execute(f"SELECT * FROM read_parquet('{mp}')").fetchdf()
        assert tuple(metrics_df.columns) == CV_METRICS_COLUMNS
        assert len(metrics_df) == 10  # 4 folds x 2 models + overall x 2 models
    finally:
        conn.close()

    # Cross-check Parquet readability with pandas/pyarrow
    pd_check = pd.read_parquet(forecast_pq)
    assert len(pd_check) == 365 * 4
    assert (pd_check["is_anomaly"] == pd_check["is_daily_anomaly"]).all()

    rec = result["anomaly_reconciliation"]
    assert rec is not None
    assert rec["daily_matched_count"] == 6
    assert rec["daily_recall"] == 1.0
    assert rec["weekly_matched_count"] == 6
    assert rec["weekly_recall"] == 1.0

    audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
    assert audit_data["status"] == "SUCCESS"
    assert audit_data["record"]["status"] == "SUCCESS"
    assert audit_data["record"]["stage"] == "analytics"
