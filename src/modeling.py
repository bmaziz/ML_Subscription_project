"""Model definitions, hyperparameter tuning, evaluation, and persistence."""

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import CV_FOLDS, MODEL_FILE_MAP, MODELS_DIR, RANDOM_STATE
from src.preprocessing import build_preprocessor


def get_model_configs() -> dict[str, dict[str, Any]]:
    """Return all 9 classification models and their hyperparameter search spaces."""
    ensemble_estimators = [
        ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ("rf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1)),
        ("xgb", XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1)),
    ]

    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
            },
            "search_type": "grid",
        },
        "SVM": {
            "estimator": SVC(probability=True, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__C": [0.5, 1.0, 5.0],
                "classifier__kernel": ["rbf", "linear"],
                "classifier__gamma": ["scale", "auto"],
            },
            "search_type": "random",
            "n_iter": 6,
        },
        "KNN": {
            "estimator": KNeighborsClassifier(),
            "param_grid": {
                "classifier__n_neighbors": [5, 9, 15, 21],
                "classifier__weights": ["uniform", "distance"],
                "classifier__metric": ["euclidean", "manhattan"],
            },
            "search_type": "grid",
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__max_depth": [4, 6, 8, 12, None],
                "classifier__min_samples_split": [2, 10, 20],
                "classifier__criterion": ["gini", "entropy"],
            },
            "search_type": "random",
            "n_iter": 10,
        },
        "Bagging": {
            "estimator": BaggingClassifier(
                estimator=DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "param_grid": {
                "classifier__n_estimators": [30, 60, 100],
                "classifier__max_samples": [0.7, 1.0],
                "classifier__max_features": [0.7, 1.0],
            },
            "search_type": "random",
            "n_iter": 6,
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [6, 10, 14],
                "classifier__min_samples_leaf": [1, 4],
            },
            "search_type": "random",
            "n_iter": 8,
        },
        "XGBoost": {
            "estimator": XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5, 7],
                "classifier__learning_rate": [0.03, 0.1],
                "classifier__subsample": [0.8, 1.0],
            },
            "search_type": "random",
            "n_iter": 8,
        },
        "Voting": {
            "estimator": VotingClassifier(
                estimators=ensemble_estimators,
                voting="soft",
                n_jobs=-1,
            ),
            "param_grid": {
                "classifier__weights": [(1, 1, 1), (1, 2, 2), (1, 1, 2)],
            },
            "search_type": "grid",
        },
        "Stacking": {
            "estimator": StackingClassifier(
                estimators=ensemble_estimators,
                final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                cv=3,
                n_jobs=-1,
            ),
            "param_grid": {
                "classifier__final_estimator__C": [0.1, 1.0, 5.0],
            },
            "search_type": "grid",
        },
    }


def train_and_evaluate_model(
    model_name: str,
    estimator: Any,
    param_grid: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    use_smote: bool = True,
    search_type: str = "grid",
    n_iter: int = 8,
) -> tuple[ImbPipeline, dict[str, Any]]:
    """Train a model with CV hyperparameter tuning inside a leak-free pipeline and evaluate it."""
    steps: list[tuple[str, Any]] = [("preprocessor", build_preprocessor())]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("classifier", estimator))

    pipeline = ImbPipeline(steps=steps)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    start_time = time.perf_counter()
    if search_type == "random":
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    else:
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        )

    search.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    best_model: ImbPipeline = search.best_estimator_

    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    train_f1 = float(f1_score(y_train, y_train_pred))
    test_f1 = float(f1_score(y_test, y_test_pred))
    train_acc = float(accuracy_score(y_train, y_train_pred))
    test_acc = float(accuracy_score(y_test, y_test_pred))

    metrics: dict[str, Any] = {
        "Model": model_name,
        "Best Params": {k.replace("classifier__", ""): v for k, v in search.best_params_.items()},
        "CV F1": float(search.best_score_),
        "Accuracy": test_acc,
        "Precision": float(precision_score(y_test, y_test_pred)),
        "Recall": float(recall_score(y_test, y_test_pred)),
        "F1-score": test_f1,
        "Train Accuracy": train_acc,
        "Train F1": train_f1,
        "Overfit Gap (F1)": round(train_f1 - test_f1, 4),
        "Overfit Gap (Acc)": round(train_acc - test_acc, 4),
        "Training Time (s)": round(training_time, 2),
        "Confusion Matrix": confusion_matrix(y_test, y_test_pred).tolist(),
        "Classification Report": classification_report(y_test, y_test_pred, target_names=["No Churn", "Churn"]),
        "Classification Report Dict": classification_report(y_test, y_test_pred, target_names=["No Churn", "Churn"], output_dict=True),
    }

    return best_model, metrics


def save_model(model: Any, model_name: str, models_dir: Path = MODELS_DIR) -> Path:
    """Save a trained pipeline to disk with joblib."""
    models_dir.mkdir(parents=True, exist_ok=True)
    filename = MODEL_FILE_MAP[model_name]
    out_path = models_dir / filename
    joblib.dump(model, out_path)
    return out_path


def load_model(model_name: str, models_dir: Path = MODELS_DIR) -> Any:
    """Load a trained pipeline from disk."""
    filename = MODEL_FILE_MAP[model_name]
    return joblib.load(models_dir / filename)


def compute_composite_ranking(
    results_df: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Rank models using weighted multi-criteria normalization (higher is better)."""
    if weights is None:
        weights = {
            "F1-score": 0.35,
            "Recall": 0.25,
            "Precision": 0.15,
            "Accuracy": 0.15,
            "Training Time (s)": 0.10,
        }

    ranked = results_df.copy()
    score = np.zeros(len(ranked), dtype=float)

    for col, weight in weights.items():
        if col not in ranked.columns or weight == 0:
            continue
        vals = ranked[col].astype(float)
        span = vals.max() - vals.min()
        if span == 0:
            norm = np.ones(len(vals))
        elif col == "Training Time (s)":
            norm = 1.0 - (vals - vals.min()) / span
        else:
            norm = (vals - vals.min()) / span
        score += weight * norm

    ranked["Composite Score"] = np.round(score, 4)
    ranked = ranked.sort_values(by="Composite Score", ascending=False).reset_index(drop=True)
    ranked["Rank"] = ranked.index + 1
    return ranked
