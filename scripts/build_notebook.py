"""Generate the Chapter III Classification Jupyter Notebook."""

from pathlib import Path
import nbformat as nbf


def make_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    # Title
    cells.append(nbf.v4.new_markdown_cell(
        "# Chapter III: La Classification — Subscription Churn Prediction\n\n"
        "This notebook implements the complete Machine Learning classification pipeline:\n"
        "**Dataset → Analyse & Exploration → Preprocessing → Split → Modeling (Train / Test) → Evaluation**.\n\n"
        "All reusable logic is organized in `src/` so the same pipeline powers both this notebook and the Streamlit web application."
    ))

    # Imports
    cells.append(nbf.v4.new_code_cell(
        "import sys\n"
        "from pathlib import Path\n\n"
        "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "import warnings\n"
        "warnings.filterwarnings('ignore')\n\n"
        "import joblib\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import seaborn as sns\n\n"
        "from src.config import MODELS_DIR, NUMERIC_FEATURES, RANDOM_STATE\n"
        "from src.data_loader import clean_data, get_features_and_target, infer_target_column, load_raw_data\n"
        "from src.modeling import (\n"
        "    compute_composite_ranking,\n"
        "    get_model_configs,\n"
        "    save_model,\n"
        "    train_and_evaluate_model,\n"
        ")\n"
        "from src.preprocessing import build_preprocessor, split_data\n\n"
        "sns.set_theme(style='whitegrid', palette='Set2')"
    ))

    # 1. Dataset
    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Dataset\n\n"
        "**Why this step is done:** Before building any model, we load the raw data and identify the exact prediction target.\n\n"
        "**Target Inference:** Using `WA_Fn-UseC_-Telco-Customer-Churn.csv`, the column **`Churn`** (`Yes` / `No`) is inferred as the binary classification target: "
        "it indicates whether a subscriber cancels (`Yes`) or retains (`No`) their subscription."
    ))

    cells.append(nbf.v4.new_code_cell(
        "raw_df = load_raw_data()\n"
        "target_col = infer_target_column(raw_df)\n"
        "print(f'Dataset shape: {raw_df.shape}')\n"
        "print(f'Inferred target column: {target_col}')\n"
        "raw_df.head()"
    ))

    # 2. Analyse & Exploration
    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Analyse & Exploration (EDA)\n\n"
        "**Why this step is done:** Exploratory Data Analysis reveals data types, missing values, duplicates, class imbalance, "
        "feature distributions, correlations, and outliers so we can design the right preprocessing strategy."
    ))

    cells.append(nbf.v4.new_code_cell(
        "print('--- Data Types & Non-Null Counts ---')\n"
        "print(raw_df.info())\n"
        "print('\\n--- Duplicate Rows ---')\n"
        "print('Exact duplicates:', raw_df.duplicated().sum())\n"
        "print('Unique customerIDs:', raw_df['customerID'].nunique())\n\n"
        "cleaned_df = clean_data(raw_df)\n"
        "print('\\n--- Missing Values After Type Conversion ---')\n"
        "print(cleaned_df.isna().sum()[cleaned_df.isna().sum() > 0])"
    ))

    cells.append(nbf.v4.new_code_cell(
        "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n\n"
        "# Class balance\n"
        "sns.countplot(data=cleaned_df, x='Churn', ax=axes[0], palette=['#2E86AB', '#E05A47'])\n"
        "axes[0].set_title('Target Class Balance (Churn)')\n"
        "for p in axes[0].patches:\n"
        "    axes[0].annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2, p.get_height()), ha='center', va='bottom')\n\n"
        "# Churn by Contract\n"
        "sns.countplot(data=cleaned_df, x='Contract', hue='Churn', ax=axes[1], palette=['#2E86AB', '#E05A47'])\n"
        "axes[1].set_title('Churn by Contract Type')\n"
        "plt.tight_layout()\n"
        "plt.show()\n\n"
        "print(cleaned_df['Churn'].value_counts(normalize=True).round(4))"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# Numeric distributions & outlier inspection\n"
        "fig, axes = plt.subplots(2, 3, figsize=(15, 8))\n"
        "for idx, col in enumerate(NUMERIC_FEATURES):\n"
        "    sns.histplot(data=cleaned_df, x=col, hue='Churn', kde=True, ax=axes[0, idx], palette=['#2E86AB', '#E05A47'])\n"
        "    axes[0, idx].set_title(f'Distribution of {col}')\n"
        "    sns.boxplot(data=cleaned_df, x='Churn', y=col, ax=axes[1, idx], palette=['#2E86AB', '#E05A47'])\n"
        "    axes[1, idx].set_title(f'Outlier Check: {col} vs Churn')\n"
        "plt.tight_layout()\n"
        "plt.show()\n\n"
        "# Correlation heatmap (numeric features + encoded target)\n"
        "corr_df = cleaned_df[NUMERIC_FEATURES].copy()\n"
        "corr_df['Churn_Binary'] = cleaned_df['Churn'].map({'No': 0, 'Yes': 1})\n"
        "plt.figure(figsize=(6, 4))\n"
        "sns.heatmap(corr_df.corr(), annot=True, cmap='coolwarm', fmt='.2f', vmin=-1, vmax=1)\n"
        "plt.title('Correlation Heatmap (Numeric Features & Target)')\n"
        "plt.show()"
    ))

    # 3. Preprocessing
    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Preprocessing\n\n"
        "**Why this step is done:**\n"
        "- **Missing values**: `TotalCharges` has 11 blank values (all with `tenure = 0`); we impute with the median inside a pipeline.\n"
        "- **Categorical encoding**: `OneHotEncoder(handle_unknown='ignore', drop='if_binary')` converts text categories into numeric columns.\n"
        "- **Feature scaling**: `StandardScaler` puts `tenure`, `MonthlyCharges`, and `TotalCharges` on the same scale (critical for Logistic Regression, SVM, KNN).\n"
        "- **Class imbalance**: `SMOTE` is placed inside `imblearn.pipeline.Pipeline` so synthetic minority samples are generated **only on training folds**, preventing any data leakage."
    ))

    cells.append(nbf.v4.new_code_cell(
        "X, y = get_features_and_target(cleaned_df)\n"
        "preprocessor = build_preprocessor()\n"
        "print('Features shape:', X.shape, '| Target shape:', y.shape)\n"
        "preprocessor"
    ))

    # 4. Split
    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Split (Stratified Train / Test)\n\n"
        "**Why this step is done:** We reserve 20% of the data as an unseen test set using `stratify=y` and `random_state=42` "
        "so that both train and test sets preserve the exact same churn ratio (~26.5% `Yes`) and results are reproducible."
    ))

    cells.append(nbf.v4.new_code_cell(
        "X_train, X_test, y_train, y_test = split_data(X, y)\n"
        "print(f'Train set: {X_train.shape[0]} rows | Churn rate: {y_train.mean():.4f}')\n"
        "print(f'Test set:  {X_test.shape[0]} rows | Churn rate: {y_test.mean():.4f}')"
    ))

    # 5. Modeling
    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Modeling (Train / Test)\n\n"
        "**Why this step is done:** We train and tune 9 distinct classification algorithms individually using 5-fold stratified cross-validation "
        "(`GridSearchCV` / `RandomizedSearchCV`) inside a leak-free pipeline, then evaluate each on the held-out test set and check for overfitting."
    ))

    cells.append(nbf.v4.new_code_cell(
        "model_configs = get_model_configs()\n"
        "all_metrics = {}\n"
        "trained_models = {}\n\n"
        "def run_and_display_model(model_name: str):\n"
        "    cfg = model_configs[model_name]\n"
        "    best_model, metrics = train_and_evaluate_model(\n"
        "        model_name=model_name,\n"
        "        estimator=cfg['estimator'],\n"
        "        param_grid=cfg['param_grid'],\n"
        "        X_train=X_train,\n"
        "        y_train=y_train,\n"
        "        X_test=X_test,\n"
        "        y_test=y_test,\n"
        "        use_smote=True,\n"
        "        search_type=cfg.get('search_type', 'grid'),\n"
        "        n_iter=cfg.get('n_iter', 8),\n"
        "    )\n"
        "    trained_models[model_name] = best_model\n"
        "    all_metrics[model_name] = metrics\n"
        "    save_model(best_model, model_name)\n\n"
        "    print(f'=== {model_name} ===')\n"
        "    print('Best Params:', metrics['Best Params'])\n"
        "    print(f\"Accuracy:  {metrics['Accuracy']:.4f} | Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f}\")\n"
        "    print(f\"F1-score:  {metrics['F1-score']:.4f} | Time:      {metrics['Training Time (s)']}s\")\n"
        "    print(f\"Overfit Check -> Train F1: {metrics['Train F1']:.4f} vs Test F1: {metrics['F1-score']:.4f} (Gap: {metrics['Overfit Gap (F1)']:.4f})\")\n"
        "    print('\\nClassification Report:\\n', metrics['Classification Report'])\n\n"
        "    plt.figure(figsize=(4.5, 3.5))\n"
        "    sns.heatmap(metrics['Confusion Matrix'], annot=True, fmt='d', cmap='Blues',\n"
        "                xticklabels=['Pred No', 'Pred Yes'], yticklabels=['Actual No', 'Actual Yes'])\n"
        "    plt.title(f'{model_name} — Confusion Matrix')\n"
        "    plt.tight_layout()\n"
        "    plt.show()"
    ))

    model_sections = [
        ("5.1 Logistic Regression", "Linear baseline model that estimates class probabilities via the sigmoid function.", "Logistic Regression"),
        ("5.2 Support Vector Machine (SVM)", "Finds the maximum-margin hyperplane separating classes (with RBF or linear kernel).", "SVM"),
        ("5.3 K-Nearest Neighbors (KNN)", "Instance-based classifier that votes based on the k closest training samples.", "KNN"),
        ("5.4 Decision Tree (DT)", "Non-linear tree model that splits features using Gini impurity or Entropy.", "Decision Tree"),
        ("5.5 Ensemble (Bagging) — Bagging Classifier", "Trains multiple Decision Trees on bootstrap samples (random subsets with replacement) and aggregates their votes.", "Bagging"),
        ("5.6 Ensemble (Bagging) — Random Forest", "Extends Bagging by also sampling a random subset of features at each tree split.", "Random Forest"),
        ("5.7 Ensemble (Boosting) — XGBoost", "Builds trees sequentially where each new tree corrects the errors of previous trees.", "XGBoost"),
        ("5.8 Ensembling (Voting Classifier)", "Combines Logistic Regression, Random Forest, and XGBoost via soft-voting probability averaging.", "Voting"),
        ("5.9 Ensembling (Stacking Classifier)", "Combines diverse base learners (Logistic Regression, Random Forest, XGBoost) with a meta-learner.", "Stacking"),
    ]

    for title, desc, key in model_sections:
        cells.append(nbf.v4.new_markdown_cell(f"### {title}\n{desc}"))
        cells.append(nbf.v4.new_code_cell(f"run_and_display_model('{key}')"))

    # 6. Evaluation & Model Selection
    cells.append(nbf.v4.new_markdown_cell(
        "## 6. Evaluation & Best Model Selection\n\n"
        "**Why this step is done:** Comparing all 9 models side by side across Accuracy, Precision, Recall, F1-score, "
        "overfitting gap, and training time lets us pick the most reliable model for production and save all artifacts with `joblib`."
    ))

    cells.append(nbf.v4.new_code_cell(
        "summary_cols = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'Train F1', 'Overfit Gap (F1)', 'Training Time (s)']\n"
        "summary_df = pd.DataFrame([{c: m[c] for c in summary_cols} for m in all_metrics.values()])\n"
        "ranked_df = compute_composite_ranking(summary_df)\n\n"
        "MODELS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "joblib.dump(all_metrics, MODELS_DIR / 'evaluation_results.joblib')\n"
        "ranked_df.to_csv(MODELS_DIR / 'comparison_table.csv', index=False)\n\n"
        "ranked_df"
    ))

    cells.append(nbf.v4.new_code_cell(
        "fig, axes = plt.subplots(1, 2, figsize=(15, 5))\n\n"
        "melted = ranked_df.melt(id_vars='Model', value_vars=['Accuracy', 'Precision', 'Recall', 'F1-score'],\n"
        "                        var_name='Metric', value_name='Score')\n"
        "sns.barplot(data=melted, x='Model', y='Score', hue='Metric', ax=axes[0])\n"
        "axes[0].set_title('Model Comparison Across Metrics')\n"
        "axes[0].tick_params(axis='x', rotation=25)\n"
        "axes[0].set_ylim(0, 1.0)\n\n"
        "sns.barplot(data=ranked_df, x='Composite Score', y='Model', palette='viridis', ax=axes[1])\n"
        "axes[1].set_title('Composite Ranking Score (F1, Recall, Precision, Accuracy, Speed)')\n"
        "axes[1].set_xlim(0, 1.0)\n\n"
        "plt.tight_layout()\n"
        "plt.show()\n\n"
        "best = ranked_df.iloc[0]\n"
        "print(f\"Selected Best Model: {best['Model']} (Composite Score: {best['Composite Score']:.4f}, \"\n"
        "      f\"F1: {best['F1-score']:.4f}, Accuracy: {best['Accuracy']:.4f})\")"
    ))

    nb["cells"] = cells
    return nb


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent.parent / "notebooks" / "classification_pipeline.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = make_notebook()
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook written to {out_path}")
