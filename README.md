# Subscription Churn Classification Project (Chapter III)

A complete, modular, and deployment-ready Machine Learning classification project in Python following the Chapter III pipeline:

**Dataset → Analyse & Exploration → Preprocessing → Split → Modeling (Train / Test) → Evaluation**

---

## 1. Problem & Target Inference

- **Dataset**: `WA_Fn-UseC_-Telco-Customer-Churn.csv` (**7,043 rows**, **21 columns**, **0 duplicate rows**).
- **Inferred Target Column**: **`Churn`** (`Yes` / `No`).
  - `No`: 5,174 subscribers (~73.5%) — retained their subscription.
  - `Yes`: 1,869 subscribers (~26.5%) — cancelled their subscription.
  - **Why `Churn`?** It is the binary outcome column representing whether a subscriber leaves or stays, making this a **binary classification** problem with moderate class imbalance.

---

## 2. Project Structure

```text
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Raw dataset
├── app.py                                 # Interactive Streamlit web application
├── project.py                             # CLI entry point for training
├── requirements.txt                       # Deployment dependencies
├── README.md                              # Documentation & presentation guide
├── notebooks/
│   └── classification_pipeline.ipynb      # Executed Chapter III notebook with charts
├── src/
│   ├── __init__.py
│   ├── config.py                          # Relative paths, feature lists, random seed
│   ├── data_loader.py                     # CSV loading, target inference, type cleaning
│   ├── preprocessing.py                   # ColumnTransformer & stratified train/test split
│   ├── modeling.py                        # 7 models, CV tuning, metrics, joblib persistence
│   └── train_pipeline.py                  # End-to-end training & evaluation script
├── scripts/
│   └── build_notebook.py                  # Reproducible notebook generator
└── models/                                # Saved joblib pipelines & evaluation metrics
    ├── logistic_regression.joblib
    ├── svm.joblib
    ├── knn.joblib
    ├── decision_tree.joblib
    ├── random_forest.joblib
    ├── xgboost.joblib
    ├── stacking.joblib
    ├── evaluation_results.joblib
    └── comparison_table.csv
```

---

## 3. Pipeline & Anti-Leakage Design

1. **Analyse & Exploration**: Inspected shape, data types, 11 blank `TotalCharges` values (all with `tenure = 0`), duplicates, class balance, numeric distributions, outliers (boxplots), and correlation heatmap.
2. **Preprocessing (`ColumnTransformer` + `imblearn.pipeline.Pipeline`)**:
   - **Numeric features** (`tenure`, `MonthlyCharges`, `TotalCharges`): `SimpleImputer(strategy="median")` + `StandardScaler()`.
   - **Categorical features** (16 features): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", drop="if_binary")`.
   - **Class Imbalance**: `SMOTE` applied **inside** the pipeline during training/CV folds only — never on validation or test data (zero data leakage).
3. **Stratified Split**: 80% train (5,634 rows) / 20% test (1,409 rows) with `stratify=y` and `random_state=42`.
4. **Modeling & Hyperparameter Tuning**: 5-fold `StratifiedKFold` with `GridSearchCV` / `RandomizedSearchCV` optimizing `F1-score`.

---

## 4. Model Comparison Results (Test Set)

| Rank | Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Overfit Gap (F1) | Time (s) | Composite Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Random Forest** | 0.7559 | 0.5272 | 0.7781 | 0.6285 | 0.8393 | 0.0213 | 6.62 | **0.8707** |
| 2 | **XGBoost** | 0.7651 | 0.5413 | 0.7540 | **0.6302** | 0.8409 | 0.0154 | 5.85 | 0.8686 |
| 3 | **Stacking** | **0.7722** | **0.5556** | 0.7086 | 0.6228 | **0.8431** | 0.0559 | 9.71 | 0.7301 |
| 4 | **Logistic Regression** | 0.7367 | 0.5026 | 0.7834 | 0.6123 | 0.8391 | 0.0243 | 12.15 | 0.6737 |
| 5 | **SVM** | 0.7530 | 0.5247 | 0.7380 | 0.6133 | 0.8220 | 0.0422 | 61.22 | 0.4736 |
| 6 | **KNN** | 0.7161 | 0.4788 | **0.7861** | 0.5951 | 0.8166 | 0.0573 | 2.81 | 0.3310 |
| 7 | **Decision Tree** | 0.7296 | 0.4938 | 0.7487 | 0.5951 | 0.8037 | **0.0115** | **1.53** | 0.1970 |

**Why Random Forest / XGBoost win**:
Under balanced multi-criteria weighting (F1-score 30%, ROC-AUC 25%, Recall 20%, Precision 10%, Accuracy 10%, Training Time 5%), **Random Forest** (0.8707) and **XGBoost** (0.8686) lead clearly: both achieve strong F1 (~0.63) and ROC-AUC (~0.84), high Recall (~75–78% of churners caught), minimal overfitting (Train–Test F1 gap < 0.022), and fast training (~6 seconds).

---

## 5. How to Run Locally

```bash
# 1. Activate the virtual environment (or create one and install requirements.txt)
.venv\Scripts\activate

# 2. (Optional) Re-train all 7 models and regenerate models/*.joblib
python -m src.train_pipeline

# 3. Launch the Streamlit web app
streamlit run app.py
```

---

## 6. How to Deploy on Streamlit Community Cloud

1. **Push this project to GitHub** (ensure `app.py`, `requirements.txt`, `src/`, `models/`, and `WA_Fn-UseC_-Telco-Customer-Churn.csv` are committed; `.venv/` is excluded by `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with your GitHub account.
3. Click **New app**, select your repository and branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and start the live web app automatically.

*(Alternative: **Hugging Face Spaces** — create a new Space with SDK = **Streamlit**, upload/push the same files, and Hugging Face builds and hosts `app.py` automatically.)*

---

## 7. How to Explain This Project to Your Professor (Talking Points)

### Pipeline Steps (Simple Language)
1. **Dataset**: "We load 7,043 subscriber records and identify `Churn` as our binary target (`Yes` vs `No`)."
2. **Analyse & Exploration**: "We check data types, find 11 blank `TotalCharges` values (all new customers with `tenure = 0`), confirm no duplicates, and observe a 73.5% / 26.5% class imbalance — meaning Accuracy alone would be misleading."
3. **Preprocessing**: "We use a `ColumnTransformer` to impute + scale numeric features and one-hot encode categoricals, and we place `SMOTE` inside an `imblearn` Pipeline so synthetic minority samples are only created on training folds — guaranteeing zero data leakage."
4. **Split**: "We use an 80/20 stratified split with `random_state=42` so train and test sets have the exact same churn proportion and reproducible results."
5. **Modeling**: "We tune 7 algorithms individually with 5-fold stratified cross-validation (`GridSearchCV`/`RandomizedSearchCV`) and check Train vs Test F1 to verify there is no overfitting."
6. **Evaluation**: "We compare all models using F1-score, ROC-AUC, Recall, Precision, Accuracy, and training time, then save every pipeline with `joblib` for the Streamlit app."

### Algorithm Pros & Cons Cheat Sheet

| Algorithm | How it works (1 sentence) | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | Models the log-odds of churn as a linear combination of features. | Fast, interpretable coefficients, strong baseline, low overfitting. | Cannot capture complex non-linear feature interactions. |
| **SVM** | Finds the widest-margin boundary between classes (using RBF/linear kernels). | Effective in high-dimensional spaces after One-Hot Encoding. | Slowest to train (61s), sensitive to scaling and hyperparameters. |
| **KNN** | Classifies a point by majority vote of its *k* nearest neighbors. | Simple, non-parametric, no training assumptions. | Sensitive to feature scaling, higher overfitting gap, slower prediction at scale. |
| **Decision Tree** | Splits data recursively on the most informative feature thresholds. | Very fast (1.5s), easy to visualize and explain rules. | Lower accuracy/AUC alone; prone to overfitting if unpruned. |
| **Random Forest (Bagging)** | Trains many independent trees on random subsets and averages their votes. | High accuracy & recall, robust to noise/outliers, low overfitting. | Less interpretable than a single tree, larger model size. |
| **XGBoost (Boosting)** | Builds trees sequentially where each tree corrects the previous one's errors. | Top F1-score (0.6302), fast, handles complex patterns well. | More hyperparameters to tune, slightly harder to explain to non-technical audiences. |
| **Stacking** | Combines predictions from LR, RF, and XGBoost using a meta-learner. | Highest ROC-AUC (0.8431) and Accuracy (0.7722) by combining diverse models. | Slower training/inference, higher complexity, slightly larger train-test gap. |
