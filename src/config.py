"""Configuration constants and relative paths for the classification project."""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR: Path = BASE_DIR / "models"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

ID_COL: str = "customerID"
TARGET_COL: str = "Churn"

NUMERIC_FEATURES: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

MODEL_FILE_MAP: dict[str, str] = {
    "Logistic Regression": "logistic_regression.joblib",
    "SVM": "svm.joblib",
    "KNN": "knn.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Bagging": "bagging.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
    "Voting": "voting.joblib",
    "Stacking": "stacking.joblib",
}
