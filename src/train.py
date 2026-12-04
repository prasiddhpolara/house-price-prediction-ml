import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data import load_data
from src.pipeline import get_models

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mse ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
    }

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows, fitted = [], {}

    print(f"Dataset: {len(X):,} rows | Train: {len(X_train):,} | Test: {len(X_test):,}")
    for name, model in get_models().items():
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1
        )
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        row = {
            "Model": name,
            "CV R2 Mean": float(cv_scores.mean()),
            "CV R2 Std": float(cv_scores.std()),
            "Train R2": float(r2_score(y_train, train_pred)),
            **regression_metrics(y_test, test_pred),
        }
        rows.append(row)
        fitted[name] = model
        print(f"{name}: CV R2={row['CV R2 Mean']:.3f} | Test R2={row['R2']:.3f}")

    comparison = pd.DataFrame(rows).sort_values("CV R2 Mean", ascending=False)
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    # Tune a Random Forest using training data only; keep test data untouched.
    tuning_pipeline = get_models()["Random Forest"]
    search = RandomizedSearchCV(
        estimator=tuning_pipeline,
        param_distributions={
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [None, 12, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.7, 1.0],
        },
        n_iter=12,
        scoring="r2",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    best_test_pred = best_model.predict(X_test)

    final_results = {
        "selected_model": "Tuned Random Forest",
        "best_cv_r2": float(search.best_score_),
        "best_params": search.best_params_,
        "train_metrics": regression_metrics(y_train, best_model.predict(X_train)),
        "test_metrics": regression_metrics(y_test, best_test_pred),
        "target_note": "MedHouseVal is measured in units of $100,000.",
        "dataset_note": "California Housing block-group median values; not individual current sale prices."
    }
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    with open(REPORT_DIR / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    predictions = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "predicted": best_test_pred
    })
    predictions.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

    print("\nBest parameters:", search.best_params_)
    print("Final test metrics:", final_results["test_metrics"])
    print(f"Saved model to {MODEL_DIR / 'best_model.joblib'}")

if __name__ == "__main__":
    main()
