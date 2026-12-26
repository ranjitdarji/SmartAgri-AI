import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor


DATA_PATH = os.path.join("data", "processed", "gujarat_apy_master_clean.csv")
MODEL_DIR = "models"
REPORT_DIR = "reports"

CAT_FEATURES = ["district", "zone_code", "climate_type", "season", "crop", "gw_status"]
NUM_FEATURES = [
    "year_start",
    "rainfall_min_mm",
    "rainfall_mid_mm",
    "fert_n_score",
    "fert_p_score",
    "fert_k_score",
    "gw_extraction_pct",
]


def evaluate_predictions(y_true_raw, pred_log, y_true_log):
    pred_raw = np.maximum(np.expm1(pred_log), 0.0)
    return {
        "r2_raw": round(float(r2_score(y_true_raw, pred_raw)), 4),
        "r2_log": round(float(r2_score(y_true_log, pred_log)), 4),
        "rmse_t_ha": round(float(np.sqrt(mean_squared_error(y_true_raw, pred_raw))), 3),
        "mae_t_ha": round(float(mean_absolute_error(y_true_raw, pred_raw)), 3),
    }


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    # Exclude flagged anomalies (e.g., 2022-23 Potato district-swap anomaly)
    ml_df = df[~df["is_anomaly_flag"]].copy()

    # Strict Temporal Split (No future leakage)
    train_df = ml_df[ml_df["year_start"] <= 2018].copy()
    test_df = ml_df[ml_df["year_start"] >= 2019].copy()

    X_train = train_df[CAT_FEATURES + NUM_FEATURES]
    y_train_log = np.log1p(train_df["yield_t_ha"].values)

    X_test = test_df[CAT_FEATURES + NUM_FEATURES]
    y_test_raw = test_df["yield_t_ha"].values
    y_test_log = np.log1p(y_test_raw)

    print(f"Dataset loaded: {len(ml_df):,} clean rows (anomalies excluded)")
    print(f"Train (<=2018): {len(train_df):,} rows | Test (>=2019): {len(test_df):,} rows\n")

    results = []

    # 1. Simple Baseline: Historical Mean by (district, season, crop)
    dsc_mean = train_df.groupby(["district", "season", "crop"])["yield_t_ha"].mean()
    sc_mean = train_df.groupby(["season", "crop"])["yield_t_ha"].mean()
    global_mean = float(train_df["yield_t_ha"].mean())

    def predict_baseline(row):
        k1 = (row["district"], row["season"], row["crop"])
        k2 = (row["season"], row["crop"])
        if k1 in dsc_mean.index:
            return dsc_mean.loc[k1]
        if k2 in sc_mean.index:
            return sc_mean.loc[k2]
        return global_mean

    y_base_raw = test_df.apply(predict_baseline, axis=1).values
    base_metrics = {
        "model": "Baseline (Hist Mean)",
        **evaluate_predictions(y_test_raw, np.log1p(y_base_raw), y_test_log),
    }
    results.append(base_metrics)

    # Preprocessors
    pre_ohe = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
            ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        ]
    )
    pre_ord = ColumnTransformer(
        [
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
            ("num", "passthrough", NUM_FEATURES),
        ]
    )

    candidates = {
        "RandomForest (log1p)": Pipeline(
            [
                ("pre", pre_ohe),
                ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
        "XGBoost (log1p)": Pipeline(
            [
                ("pre", pre_ohe),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=350,
                        learning_rate=0.05,
                        max_depth=7,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting (log1p)": Pipeline(
            [
                ("pre", pre_ord),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=350,
                        learning_rate=0.05,
                        max_depth=8,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    trained_models = {}
    for name, pipe in candidates.items():
        print(f"Training {name}...")
        pipe.fit(X_train, y_train_log)
        pred_log = pipe.predict(X_test)
        metrics = {"model": name, **evaluate_predictions(y_test_raw, pred_log, y_test_log)}
        results.append(metrics)
        trained_models[name] = pipe

    comp_df = pd.DataFrame(results).sort_values("r2_log", ascending=False).reset_index(drop=True)
    print("\n=== MODEL COMPARISON (Temporal Test Set >= 2019) ===")
    print(comp_df.to_string(index=False))

    comp_path = os.path.join(REPORT_DIR, "model_comparison.csv")
    comp_df.to_csv(comp_path, index=False)

    # Pick best ML model by R2 (log)
    best_row = comp_df[~comp_df["model"].str.startswith("Baseline")].iloc[0]
    best_name = best_row["model"]
    best_pipe = trained_models[best_name]
    print(f"\nBest Model Selected: {best_name} (R2_log={best_row['r2_log']}, RMSE={best_row['rmse_t_ha']} t/ha)")

    # Per-crop test evaluation
    test_eval = test_df[["district", "season", "crop", "yield_t_ha"]].copy()
    test_eval["pred_yield"] = np.maximum(np.expm1(best_pipe.predict(X_test)), 0.0)
    test_eval["abs_err"] = (test_eval["yield_t_ha"] - test_eval["pred_yield"]).abs()
    test_eval["ape_pct"] = (test_eval["abs_err"] / test_eval["yield_t_ha"]) * 100.0

    per_crop = (
        test_eval.groupby(["season", "crop"])
        .agg(
            n=("yield_t_ha", "count"),
            actual_mean=("yield_t_ha", "mean"),
            pred_mean=("pred_yield", "mean"),
            mae_t_ha=("abs_err", "mean"),
            median_ape_pct=("ape_pct", "median"),
        )
        .round(3)
        .reset_index()
    )
    per_crop_path = os.path.join(REPORT_DIR, "yield_per_crop_metrics.csv")
    per_crop.to_csv(per_crop_path, index=False)

    # Save best model + metadata
    model_path = os.path.join(MODEL_DIR, "gujarat_yield_model.joblib")
    meta_path = os.path.join(MODEL_DIR, "gujarat_yield_metadata.json")
    joblib.dump(best_pipe, model_path)

    meta = {
        "best_model_name": best_name,
        "metrics": best_row.to_dict(),
        "cat_features": CAT_FEATURES,
        "num_features": NUM_FEATURES,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "districts": sorted(ml_df["district"].unique().tolist()),
        "seasons": sorted(ml_df["season"].unique().tolist()),
        "crops": sorted(ml_df["crop"].unique().tolist()),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved model: {model_path}")
    print(f"Saved metadata: {meta_path}")
    print(f"Saved reports: {comp_path}, {per_crop_path}")


if __name__ == "__main__":
    main()
