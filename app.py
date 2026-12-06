"""Interactive Streamlit web application for the Classification Pipeline."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import DATA_PATH, MODEL_FILE_MAP, MODELS_DIR
from src.data_loader import clean_data, load_raw_data
from src.modeling import compute_composite_ranking, load_model

st.set_page_config(
    page_title="Subscription Churn Classification",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def get_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw and cleaned datasets."""
    raw = load_raw_data(DATA_PATH)
    cleaned = clean_data(raw)
    return raw, cleaned


@st.cache_data
def get_evaluation_results() -> tuple[dict, pd.DataFrame]:
    """Load precomputed evaluation metrics and comparison table."""
    results = joblib.load(MODELS_DIR / "evaluation_results.joblib")
    comparison = pd.read_csv(MODELS_DIR / "comparison_table.csv")
    return results, comparison


@st.cache_resource
def get_trained_model(model_name: str):
    """Load a trained joblib pipeline from models/."""
    return load_model(model_name, MODELS_DIR)


def render_dataset_overview(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> None:
    """Section (a): Dataset overview, class balance, and feature distributions."""
    st.header("1. Dataset Overview & Exploration")
    st.markdown(
        """
        **Dataset**: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
        **Inferred Target Column**: `Churn` (`Yes` = subscriber cancels subscription, `No` = retains subscription).
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Rows", f"{raw_df.shape[0]:,}")
    col2.metric("Total Columns", f"{raw_df.shape[1]}")
    col3.metric("Missing TotalCharges", f"{cleaned_df['TotalCharges'].isna().sum()}")
    churn_rate = (cleaned_df["Churn"] == "Yes").mean() * 100
    col4.metric("Churn Rate (Yes)", f"{churn_rate:.1f}%")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Target Class Balance (`Churn`)")
        counts = cleaned_df["Churn"].value_counts().reset_index()
        counts.columns = ["Churn", "Count"]
        fig_target = px.bar(
            counts,
            x="Churn",
            y="Count",
            color="Churn",
            text="Count",
            color_discrete_map={"No": "#2E86AB", "Yes": "#E05A47"},
        )
        fig_target.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_target, width="stretch")

    with right:
        st.subheader("Feature Distribution Explorer")
        feature_cols = [c for c in cleaned_df.columns if c not in ("customerID", "Churn")]
        selected_feat = st.selectbox("Select feature to inspect", feature_cols, index=feature_cols.index("Contract"))
        if pd.api.types.is_numeric_dtype(cleaned_df[selected_feat]):
            fig_feat = px.histogram(
                cleaned_df,
                x=selected_feat,
                color="Churn",
                barmode="overlay",
                nbins=30,
                color_discrete_map={"No": "#2E86AB", "Yes": "#E05A47"},
            )
        else:
            fig_feat = px.histogram(
                cleaned_df,
                x=selected_feat,
                color="Churn",
                barmode="group",
                color_discrete_map={"No": "#2E86AB", "Yes": "#E05A47"},
            )
        fig_feat.update_layout(height=340)
        st.plotly_chart(fig_feat, width="stretch")

    with st.expander("Preview Dataset (First 10 Rows)"):
        st.dataframe(cleaned_df.head(10), width="stretch")


def render_model_explorer(results: dict) -> None:
    """Section (b): Inspect any individual model's metrics, confusion matrix, and ROC curve."""
    st.header("2. Individual Model Evaluation")
    model_name = st.selectbox("Select a trained model", list(MODEL_FILE_MAP.keys()))
    m = results[model_name]

    st.caption(f"**Best Hyperparameters (5-fold CV)**: `{m['Best Params']}`")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy", f"{m['Accuracy']:.3f}")
    c2.metric("Precision", f"{m['Precision']:.3f}")
    c3.metric("Recall", f"{m['Recall']:.3f}")
    c4.metric("F1-score", f"{m['F1-score']:.3f}")
    c5.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}")
    c6.metric("Train Time", f"{m['Training Time (s)']}s")

    gap = m["Overfit Gap (F1)"]
    if gap > 0.10:
        st.warning(f"Overfitting Check: Train F1 ({m['Train F1']:.3f}) vs Test F1 ({m['F1-score']:.3f}) -> Gap = {gap:.3f} (noticeable overfitting).")
    else:
        st.success(f"Overfitting Check: Train F1 ({m['Train F1']:.3f}) vs Test F1 ({m['F1-score']:.3f}) -> Gap = {gap:.3f} (good generalization).")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion Matrix")
        cm = np.array(m["Confusion Matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted No", "Predicted Yes"],
            y=["Actual No", "Actual Yes"],
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(height=380, coloraxis_showscale=False)
        st.plotly_chart(fig_cm, width="stretch")

    with right:
        st.subheader("ROC Curve")
        fpr = m["ROC Curve"]["fpr"]
        tpr = m["ROC Curve"]["tpr"]
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{model_name} (AUC = {m['ROC-AUC']:.3f})", line=dict(width=3, color="#2E86AB")))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="gray")))
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=380,
        )
        st.plotly_chart(fig_roc, width="stretch")

    with st.expander("Classification Report"):
        report_df = pd.DataFrame(m["Classification Report Dict"]).transpose()
        st.dataframe(report_df.round(3), width="stretch")


def render_model_comparison(results: dict, comparison_df: pd.DataFrame) -> str:
    """Section (c): Side-by-side comparison, ranking, and automatic best model recommendation."""
    st.header("3. Side-by-Side Model Comparison & Selection")

    preset = st.radio(
        "Selection Criteria Profile",
        [
            "Balanced (Recommended: F1 + ROC-AUC + Recall)",
            "Maximize F1-score",
            "Maximize Recall (Catch Maximum Churners)",
            "Fast & Accurate (ROC-AUC + Training Speed)",
        ],
        horizontal=True,
    )

    weight_presets = {
        "Balanced (Recommended: F1 + ROC-AUC + Recall)": {
            "F1-score": 0.30, "ROC-AUC": 0.25, "Recall": 0.20, "Precision": 0.10, "Accuracy": 0.10, "Training Time (s)": 0.05
        },
        "Maximize F1-score": {
            "F1-score": 0.60, "ROC-AUC": 0.20, "Recall": 0.10, "Precision": 0.10, "Accuracy": 0.0, "Training Time (s)": 0.0
        },
        "Maximize Recall (Catch Maximum Churners)": {
            "F1-score": 0.20, "ROC-AUC": 0.15, "Recall": 0.55, "Precision": 0.05, "Accuracy": 0.05, "Training Time (s)": 0.0
        },
        "Fast & Accurate (ROC-AUC + Training Speed)": {
            "F1-score": 0.25, "ROC-AUC": 0.35, "Recall": 0.10, "Precision": 0.05, "Accuracy": 0.05, "Training Time (s)": 0.20
        },
    }

    ranked = compute_composite_ranking(comparison_df, weights=weight_presets[preset])
    best_row = ranked.iloc[0]
    best_model_name = str(best_row["Model"])

    st.success(
        f"**Recommended Best Model: {best_model_name}** "
        f"(Rank #1 | Composite Score: {best_row['Composite Score']:.3f} | "
        f"F1: {best_row['F1-score']:.3f} | ROC-AUC: {best_row['ROC-AUC']:.3f} | "
        f"Recall: {best_row['Recall']:.3f} | Accuracy: {best_row['Accuracy']:.3f})"
    )

    display_cols = [
        "Rank", "Model", "Composite Score", "F1-score", "ROC-AUC",
        "Recall", "Precision", "Accuracy", "Overfit Gap (F1)", "Training Time (s)"
    ]
    st.dataframe(ranked[display_cols].round(4), width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        melted = ranked.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(
            melted,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Test Metrics Across All 7 Models",
        )
        fig_bar.update_layout(height=400, xaxis_tickangle=-25)
        st.plotly_chart(fig_bar, width="stretch")

    with col_b:
        fig_all_roc = go.Figure()
        for name, m in results.items():
            fig_all_roc.add_trace(
                go.Scatter(
                    x=m["ROC Curve"]["fpr"],
                    y=m["ROC Curve"]["tpr"],
                    mode="lines",
                    name=f"{name} ({m['ROC-AUC']:.3f})",
                )
            )
        fig_all_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline", line=dict(dash="dash", color="gray")))
        fig_all_roc.update_layout(
            title="ROC Curves Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=400,
        )
        st.plotly_chart(fig_all_roc, width="stretch")

    return best_model_name


def render_prediction_form(best_model_name: str) -> None:
    """Section (d): Interactive form to predict subscription churn for a new profile."""
    st.header("4. Interactive Subscription Prediction")
    model_names = list(MODEL_FILE_MAP.keys())
    default_idx = model_names.index(best_model_name) if best_model_name in model_names else 0
    chosen_model = st.selectbox("Choose model for prediction", model_names, index=default_idx)

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Profile")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)

        with c2:
            st.subheader("Contract & Billing")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=150.0, value=70.0, step=0.5)
            total = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly), step=10.0)

        with c3:
            st.subheader("Services")
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_bak = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            dev_prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_sup = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            stream_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            stream_mov = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        submitted = st.form_submit_button("Predict Subscription Outcome", type="primary")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet,
                    "OnlineSecurity": online_sec,
                    "OnlineBackup": online_bak,
                    "DeviceProtection": dev_prot,
                    "TechSupport": tech_sup,
                    "StreamingTV": stream_tv,
                    "StreamingMovies": stream_mov,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly,
                    "TotalCharges": total,
                }
            ]
        )
        pipeline = get_trained_model(chosen_model)
        pred = int(pipeline.predict(input_df)[0])
        proba = float(pipeline.predict_proba(input_df)[0][1])

        res_col1, res_col2 = st.columns(2)
        if pred == 1:
            res_col1.error(f"**Prediction ({chosen_model}): Churn = YES (Likely to Cancel)**")
        else:
            res_col1.success(f"**Prediction ({chosen_model}): Churn = NO (Likely to Retain)**")
        res_col2.metric("Estimated Churn Probability", f"{proba * 100:.1f}%")
        st.progress(min(max(proba, 0.0), 1.0))


def main() -> None:
    st.title("📊 Subscription Churn Classification Dashboard")
    st.markdown("End-to-end Machine Learning Classification Project (Chapter III Pipeline)")

    if not (MODELS_DIR / "evaluation_results.joblib").exists():
        st.error("Trained models not found in `models/`. Run `python -m src.train_pipeline` first.")
        st.stop()

    raw_df, cleaned_df = get_dataset()
    results, comparison_df = get_evaluation_results()

    tabs = st.tabs([
        "1. Dataset Overview",
        "2. Model Explorer",
        "3. Model Comparison",
        "4. Live Prediction",
    ])

    with tabs[0]:
        render_dataset_overview(raw_df, cleaned_df)
    with tabs[1]:
        render_model_explorer(results)
    with tabs[2]:
        best_model_name = render_model_comparison(results, comparison_df)
    with tabs[3]:
        ranked_default = compute_composite_ranking(comparison_df)
        render_prediction_form(str(ranked_default.iloc[0]["Model"]))


if __name__ == "__main__":
    main()
