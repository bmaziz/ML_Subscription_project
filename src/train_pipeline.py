"""End-to-end training script that trains, evaluates, compares, and saves all 7 models."""

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.data_loader import clean_data, get_features_and_target, infer_target_column, load_raw_data
from src.modeling import (
    compute_composite_ranking,
    get_model_configs,
    save_model,
    train_and_evaluate_model,
)
from src.preprocessing import split_data


SUMMARY_COLUMNS = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "Train Accuracy",
    "Train F1",
    "Overfit Gap (F1)",
    "Training Time (s)",
]


def run_training_pipeline() -> pd.DataFrame:
    """Execute the full ML pipeline and persist models + evaluation artifacts."""
    raw_df = load_raw_data()
    target_col = infer_target_column(raw_df)
    print(f"Loaded dataset: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns | Target: '{target_col}'")

    cleaned_df = clean_data(raw_df)
    X, y = get_features_and_target(cleaned_df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Stratified split: train={X_train.shape[0]}, test={X_test.shape[0]}")

    configs = get_model_configs()
    all_metrics: dict[str, dict] = {}
    summary_rows: list[dict] = []

    for model_name, cfg in configs.items():
        print(f"\nTraining {model_name}...")
        best_model, metrics = train_and_evaluate_model(
            model_name=model_name,
            estimator=cfg["estimator"],
            param_grid=cfg["param_grid"],
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            use_smote=True,
            search_type=cfg.get("search_type", "grid"),
            n_iter=cfg.get("n_iter", 8),
        )
        saved_path = save_model(best_model, model_name)
        print(
            f"  Done in {metrics['Training Time (s)']}s | "
            f"F1={metrics['F1-score']:.4f} | ROC-AUC={metrics['ROC-AUC']:.4f} | "
            f"Saved -> {saved_path.name}"
        )
        all_metrics[model_name] = metrics
        summary_rows.append({col: metrics[col] for col in SUMMARY_COLUMNS})

    summary_df = pd.DataFrame(summary_rows)
    ranked_df = compute_composite_ranking(summary_df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(all_metrics, MODELS_DIR / "evaluation_results.joblib")
    ranked_df.to_csv(MODELS_DIR / "comparison_table.csv", index=False)

    print("\n=== FINAL MODEL COMPARISON ===")
    print(ranked_df.to_string(index=False))
    return ranked_df


if __name__ == "__main__":
    run_training_pipeline()
