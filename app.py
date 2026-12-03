from pathlib import Path
import warnings
import joblib

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ============================================================
# 1. APP CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Customer Churn Retention Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
# Supports both a clean project folder and the flat GitHub deployment layout.
DATASET_PATHS = [
    BASE_DIR / "telco_churn_cleaned.csv",
    BASE_DIR / "dataset" / "processed" / "telco_churn_cleaned.csv",
    BASE_DIR.parent / "dataset" / "processed" / "telco_churn_cleaned.csv",
]
MODEL_PATHS = [
    BASE_DIR / "customer_churn_final_model.pkl",
    BASE_DIR / "customer_churn_random_forest.pkl",
    BASE_DIR / "models" / "customer_churn_final_model.pkl",
    BASE_DIR / "models" / "customer_churn_random_forest.pkl",
    BASE_DIR.parent / "models" / "customer_churn_final_model.pkl",
    BASE_DIR.parent / "models" / "customer_churn_random_forest.pkl",
]
REPORT_DIRS = [BASE_DIR, BASE_DIR / "reports", BASE_DIR.parent / "reports"]

NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

RISK_COLORS = {
    "Low Risk": "#2E8B57",
    "Medium Risk": "#E6A23C",
    "High Risk": "#D9534F"
}


# ============================================================
# 2. GENERAL FILE / DATA HELPERS
# ============================================================
def first_existing(paths):
    for path in paths:
        if path.exists():
            return path
    return None


def find_report_file(filename):
    for folder in REPORT_DIRS:
        path = folder / filename
        if path.exists():
            return path
    return None


def read_csv_if_exists(filename):
    path = find_report_file(filename)
    if path is None:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def clean_customer_data(df):
    """Normalize empty cells and numeric fields before model inference."""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    # Empty strings, spaces and common null-like strings become real NaN values.
    df.replace(
        to_replace=r"^\s*$",
        value=np.nan,
        regex=True,
        inplace=True
    )
    df.replace(
        ["NA", "N/A", "NULL", "null", "None", "none"],
        np.nan,
        inplace=True
    )

    # Telco numeric columns must be numeric, not object/string.
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_pickle(path):
    """Load the trusted, locally supplied scikit-learn artifact with joblib."""
    return joblib.load(path)


def unpack_model_artifact(artifact):
    """
    Supports either:
      1) a dictionary containing model / threshold / features / model_name
      2) a directly serialized sklearn estimator
    """
    if isinstance(artifact, dict):
        model = artifact.get("model") or artifact.get("best_model") or artifact.get("estimator")
        if model is None:
            raise ValueError(
                "Model artifact dictionary does not contain 'model', "
                "'best_model' or 'estimator'."
            )
        threshold = artifact.get("threshold", artifact.get("decision_threshold", 0.50))
        features = artifact.get("features", artifact.get("feature_names"))
        model_name = artifact.get("model_name", type(model).__name__)
        return model, float(threshold), list(features) if features is not None else None, str(model_name), artifact

    model = artifact
    return model, 0.50, None, type(model).__name__, {}


def infer_feature_names(model, artifact_features, dataset):
    if artifact_features:
        return list(artifact_features)

    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    # Last-resort fallback: infer from the cleaned historical dataset.
    excluded = {TARGET_COLUMN, ID_COLUMN}
    return [c for c in dataset.columns if c not in excluded]


def risk_category(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    return np.select(
        [probabilities < 0.30, probabilities < 0.60],
        ["Low Risk", "Medium Risk"],
        default="High Risk"
    )


def make_recommendation(row, category):
    """Practical decision-support suggestions based on observed risk drivers."""
    actions = []

    contract = str(row.get("Contract", "")).strip()
    tenure = pd.to_numeric(row.get("tenure", np.nan), errors="coerce")
    internet = str(row.get("InternetService", "")).strip()
    security = str(row.get("OnlineSecurity", "")).strip()
    support = str(row.get("TechSupport", "")).strip()
    monthly = pd.to_numeric(row.get("MonthlyCharges", np.nan), errors="coerce")

    if contract == "Month-to-month":
        actions.append("Offer a suitable longer-term plan; explain price and flexibility clearly.")
    if pd.notna(tenure) and tenure <= 6:
        actions.append("Prioritize early-life onboarding and a proactive satisfaction check-in.")
    if security == "No" and internet != "No":
        actions.append("Explain available online-security options and offer an optional trial or plan review.")
    if support == "No" and internet != "No":
        actions.append("Offer a support check-in and a simple troubleshooting route.")
    if pd.notna(monthly) and monthly >= 80:
        actions.append("Review the bill and confirm that the customer understands the value of the current plan.")

    if not actions:
        actions.append("Contact the customer to understand their needs before selecting an intervention.")

    if category == "High Risk":
        priority = "Priority outreach"
    elif category == "Medium Risk":
        priority = "Proactive check-in"
    else:
        priority = "Standard engagement"

    return priority, actions


def safe_predict_proba(model, X):
    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The saved model does not support predict_proba(). "
            "This dashboard requires a probability-capable classifier."
        )
    probabilities = model.predict_proba(X)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("The model did not return a binary-class probability matrix.")

    # The project target mapping is No=0, Yes=1. Locate class 1 robustly.
    classes = getattr(model, "classes_", None)
    if classes is not None:
        class_list = list(classes)
        if 1 in class_list:
            positive_index = class_list.index(1)
        elif "Yes" in class_list:
            positive_index = class_list.index("Yes")
        else:
            positive_index = 1
    else:
        positive_index = 1

    if positive_index >= probabilities.shape[1]:
        raise ValueError("Could not identify the positive churn class in model output.")

    result = probabilities[:, positive_index]
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError("The model returned invalid probability values.")
    return result


def format_percent(value):
    return f"{value:.2f}%"


# ============================================================
# 3. LOAD HISTORICAL DATA AND MODEL
# ============================================================
@st.cache_data(show_spinner=False)
def load_dataset(path_string):
    data = pd.read_csv(path_string)
    return clean_customer_data(data)


@st.cache_resource(show_spinner=False)
def load_model_bundle(path_string):
    artifact = load_pickle(Path(path_string))
    return unpack_model_artifact(artifact)


dataset_path = first_existing(DATASET_PATHS)
model_path = first_existing(MODEL_PATHS)

if dataset_path is None:
    st.error(
        "Historical dataset not found. Add `telco_churn_cleaned.csv` to the repository root "
        "or `dataset/processed/telco_churn_cleaned.csv`."
    )
    st.stop()

if model_path is None:
    st.error(
        "Saved model not found. Add `customer_churn_final_model.pkl` to the repository root "
        "or place it inside `models/`."
    )
    st.stop()

try:
    historical_df = load_dataset(str(dataset_path))
    model, decision_threshold, model_features, model_name, model_artifact = load_model_bundle(str(model_path))
except Exception as error:
    st.error(f"Could not load project data/model: {error}")
    st.stop()

if TARGET_COLUMN not in historical_df.columns:
    st.error("The historical dataset does not contain the required 'Churn' column.")
    st.stop()

feature_columns = infer_feature_names(model, model_features, historical_df)
missing_historical_features = [c for c in feature_columns if c not in historical_df.columns]
if missing_historical_features:
    st.error(f"Model input columns missing from historical dataset: {missing_historical_features}")
    st.stop()

historical_df = clean_customer_data(historical_df)

total_customers = len(historical_df)
churned_customers = int((historical_df[TARGET_COLUMN].astype(str).str.strip() == "Yes").sum())
overall_churn_rate = (churned_customers / total_customers * 100) if total_customers else 0
average_monthly_charge = (
    pd.to_numeric(historical_df["MonthlyCharges"], errors="coerce").mean()
    if "MonthlyCharges" in historical_df.columns else np.nan
)

# Load segmentation and recommendation outputs created by notebooks 08 and 09.
business_summary = read_csv_if_exists("business_risk_summary.csv")
ml_summary = read_csv_if_exists("ml_risk_summary.csv")
risk_comparison = read_csv_if_exists("business_vs_ml_risk_comparison.csv")
customer_segmentation = read_csv_if_exists("customer_risk_segmentation.csv")
recommendations = read_csv_if_exists("business_recommendations.csv")
if recommendations is None:
    recommendations = read_csv_if_exists("business_action_plan.csv")


# ============================================================
# 4. SIDEBAR
# ============================================================
st.sidebar.title("📌 Project information")
st.sidebar.write(f"**Model:** {model_name}")
st.sidebar.write(f"**Decision threshold:** {decision_threshold:.2f}")
st.sidebar.write(f"**Customers in dataset:** {total_customers:,}")
st.sidebar.caption(f"Dataset: {dataset_path.name}")
st.sidebar.caption(f"Model file: {model_path.name}")
st.sidebar.divider()
st.sidebar.info(
    "Predictions are estimates. Risk bands are operational labels, "
    "not guarantees. Validate customer circumstances before outreach."
)


# ============================================================
# 5. MAIN HEADER AND NAVIGATION
# ============================================================
st.title("📊 Customer Churn Retention Dashboard")
st.caption(
    "IBM Telco Customer Churn | Historical analytics + saved ML model | "
    "Decision support, not an automatic retention decision"
)

tab_overview, tab_risk, tab_individual, tab_batch, tab_actions = st.tabs(
    [
        "📈 Overview",
        "⚖️ Risk Comparison",
        "🧍 Individual Prediction",
        "📂 Batch Prediction",
        "🎯 Retention Actions"
    ]
)


# ============================================================
# TAB 1 — OVERVIEW
# ============================================================
with tab_overview:
    st.header("Overall customer churn KPIs")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total customers", f"{total_customers:,}")
    k2.metric("Churned customers", f"{churned_customers:,}")
    k3.metric("Observed churn rate", format_percent(overall_churn_rate))
    k4.metric(
        "Average monthly charge",
        f"{average_monthly_charge:,.2f}" if pd.notna(average_monthly_charge) else "N/A"
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Customer churn distribution")
        churn_counts = historical_df[TARGET_COLUMN].astype(str).value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(
            churn_counts.values,
            labels=churn_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )
        ax.set_title("Churn vs Retained")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.subheader("Observed churn rate by contract")
        if "Contract" in historical_df.columns:
            contract_stats = (
                historical_df.assign(
                    _churn=(historical_df[TARGET_COLUMN].astype(str).str.strip() == "Yes").astype(int)
                )
                .groupby("Contract", dropna=False)["_churn"]
                .mean()
                .mul(100)
                .sort_values(ascending=False)
            )
            fig, ax = plt.subplots(figsize=(6, 4))
            contract_stats.plot(kind="bar", ax=ax)
            ax.set_ylabel("Observed churn rate (%)")
            ax.set_xlabel("Contract")
            ax.set_title("Observed churn by contract")
            ax.tick_params(axis="x", rotation=20)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("Contract column is not available.")

    st.subheader("Historical dataset preview")
    st.dataframe(historical_df.head(10), use_container_width=True)

    st.caption(
        "The churn rate above is calculated from the historical dataset. "
        "It is not a forecast of future churn."
    )


# ============================================================
# TAB 2 — BUSINESS RISK VS ML RISK
# ============================================================
with tab_risk:
    st.header("Business Risk vs ML Risk")

    if business_summary is not None:
        st.subheader("Business-based risk summary")
        st.dataframe(business_summary, use_container_width=True)
    else:
        st.warning("reports/business_risk_summary.csv was not found.")

    if ml_summary is not None:
        st.subheader("ML-based risk summary")
        st.dataframe(ml_summary, use_container_width=True)
    else:
        st.warning("reports/ml_risk_summary.csv was not found.")

    if risk_comparison is not None:
        st.subheader("Risk category comparison")
        st.dataframe(risk_comparison, use_container_width=True)

        # Expected comparison matrix: rows=Business_Risk_Category,
        # columns=ML_Risk_Category. Exclude optional All totals.
        if "Business_Risk_Category" in risk_comparison.columns:
            matrix = risk_comparison.set_index("Business_Risk_Category")
            matrix = matrix.drop(index="All", errors="ignore")
            matrix = matrix.drop(columns=["All"], errors="ignore")
            numeric_matrix = matrix.select_dtypes(include=np.number)
            if not numeric_matrix.empty:
                fig, ax = plt.subplots(figsize=(7, 4))
                sns.heatmap(numeric_matrix, annot=True, fmt=".0f", cmap="Blues", ax=ax)
                ax.set_title("Business Risk vs ML Risk")
                ax.set_xlabel("ML Risk Category")
                ax.set_ylabel("Business Risk Category")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
    else:
        st.warning("reports/business_vs_ml_risk_comparison.csv was not found.")

    st.info(
        "Business risk is rule/attribute-based; ML risk is based on the saved model's "
        "predicted churn probability. Disagreement between them is a review signal, "
        "not proof that either method is correct."
    )


# ============================================================
# TAB 3 — INDIVIDUAL CUSTOMER PREDICTION
# ============================================================
with tab_individual:
    st.header("Individual customer churn prediction")
    st.write("Enter the customer's details. The saved model uses the same feature columns as training.")

    with st.form("individual_prediction_form"):
        input_values = {}
        form_cols = st.columns(3)

        for index, column in enumerate(feature_columns):
            target_col = form_cols[index % 3]

            if column in NUMERIC_COLUMNS:
                series = pd.to_numeric(historical_df[column], errors="coerce").dropna()
                default_value = float(series.median()) if not series.empty else 0.0

                if column == "SeniorCitizen":
                    input_values[column] = target_col.selectbox(
                        "SeniorCitizen",
                        options=[0, 1],
                        index=int(default_value >= 0.5)
                    )
                else:
                    min_value = float(series.min()) if not series.empty else 0.0
                    max_value = float(series.max()) if not series.empty else max(default_value, 1.0)
                    input_values[column] = target_col.number_input(
                        column,
                        min_value=min_value,
                        max_value=max_value if max_value > min_value else min_value + 1.0,
                        value=min(max(default_value, min_value), max_value if max_value > min_value else min_value + 1.0)
                    )
            else:
                values = historical_df[column].dropna().astype(str).unique().tolist()
                values = sorted(values)
                if not values:
                    values = ["Unknown"]
                input_values[column] = target_col.selectbox(column, options=values)

        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        input_df = pd.DataFrame([input_values], columns=feature_columns)
        input_df = clean_customer_data(input_df)

        try:
            probability = float(safe_predict_proba(model, input_df)[0])
            category = str(risk_category([probability])[0])
            predicted_churn = "Yes" if probability >= decision_threshold else "No"
            priority, actions = make_recommendation(input_values, category)

            p1, p2, p3 = st.columns(3)
            p1.metric("Churn probability", f"{probability * 100:.2f}%")
            p2.metric("Risk category", category)
            p3.metric("Model decision", predicted_churn)

            st.subheader(f"Recommended handling: {priority}")
            for action in actions:
                st.write(f"- {action}")

            st.caption(
                f"Decision threshold = {decision_threshold:.2f}. "
                "The threshold controls the Yes/No prediction; risk bands are "
                "display labels based on probability."
            )
            result = pd.DataFrame([{
                **input_values,
                "ML_Churn_Probability": probability,
                "ML_Churn_Probability_Percent": probability * 100,
                "ML_Risk_Category": category,
                "ML_Predicted_Churn": predicted_churn,
                "Retention_Priority": priority,
                "Recommended_Actions": " | ".join(actions)
            }])
            st.download_button(
                "Download this customer prediction",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="individual_customer_churn_prediction.csv",
                mime="text/csv"
            )
        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ============================================================
# TAB 4 — BATCH PREDICTION
# ============================================================
with tab_batch:
    st.header("Upload a CSV for batch prediction")
    st.write(
        f"Upload a CSV containing all **{len(feature_columns)} model input columns**. "
        f"An optional `{ID_COLUMN}` column is retained in the output but is not used by the model."
    )

    template = pd.DataFrame(columns=feature_columns)
    if ID_COLUMN not in feature_columns:
        template.insert(0, ID_COLUMN, [])
    st.download_button(
        "⬇️ Download input CSV template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="customer_churn_input_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Choose customer CSV",
        type=["csv"],
        key="batch_csv_uploader"
    )

    if uploaded_file is not None:
        try:
            # low_memory=False reduces mixed-dtype inference problems on larger files.
            uploaded_df = pd.read_csv(uploaded_file, low_memory=False)
            uploaded_df.columns = uploaded_df.columns.astype(str).str.strip()

            if uploaded_df.empty:
                st.error("The uploaded CSV contains no rows.")
            else:
                st.write(f"Uploaded rows: **{len(uploaded_df):,}**")

                missing_columns = [c for c in feature_columns if c not in uploaded_df.columns]
                if missing_columns:
                    st.error(f"Missing required model columns: {missing_columns}")
                else:
                    # Keep ID and original rows, but do not pass ID/target to the model.
                    if ID_COLUMN in uploaded_df.columns:
                        customer_ids = uploaded_df[ID_COLUMN].astype(str).copy()
                    else:
                        customer_ids = pd.Series(
                            [f"Customer_{i + 1}" for i in range(len(uploaded_df))],
                            name=ID_COLUMN
                        )

                    # Clean all columns first; convert numeric columns before imputation.
                    cleaned_upload = clean_customer_data(uploaded_df)
                    X_batch = cleaned_upload[feature_columns].copy()

                    # A model pipeline should impute missing values. This check catches
                    # columns that stayed as object despite being numeric model features.
                    for col in NUMERIC_COLUMNS:
                        if col in X_batch.columns:
                            X_batch[col] = pd.to_numeric(X_batch[col], errors="coerce")

                    with st.spinner("Generating churn predictions..."):
                        probabilities = safe_predict_proba(model, X_batch)
                        predicted_labels = np.where(
                            probabilities >= decision_threshold, "Yes", "No"
                        )
                        categories = risk_category(probabilities)

                    results = pd.DataFrame({
                        ID_COLUMN: customer_ids,
                        "ML_Churn_Probability": probabilities,
                        "ML_Churn_Probability_Percent": probabilities * 100,
                        "ML_Risk_Category": categories,
                        "ML_Predicted_Churn": predicted_labels
                    })

                    # Attach historical business-risk labels only when customer IDs match.
                    # New/synthetic IDs cannot inherit a historical business-risk label.
                    results[ID_COLUMN] = results[ID_COLUMN].astype(str).str.strip()
                    if (
                        customer_segmentation is not None
                        and ID_COLUMN in customer_segmentation.columns
                    ):
                        possible_business_col = next(
                            (
                                c for c in ["Business_Risk_Category", "Business_Risk_Category_x"]
                                if c in customer_segmentation.columns
                            ),
                            None
                        )
                        if possible_business_col:
                            business_lookup = customer_segmentation[
                                [ID_COLUMN, possible_business_col]
                            ].copy()
                            business_lookup[ID_COLUMN] = (
                                business_lookup[ID_COLUMN].astype(str).str.strip()
                            )
                            business_lookup = business_lookup.drop_duplicates(
                                subset=ID_COLUMN
                            )
                            results = results.merge(
                                business_lookup,
                                on=ID_COLUMN,
                                how="left",
                                validate="many_to_one"
                            )
                            results.rename(
                                columns={possible_business_col: "Business_Risk_Category"},
                                inplace=True
                            )
                            results["Business_Risk_Category"] = (
                                results["Business_Risk_Category"].fillna(
                                    "Not Available - New Customer / ID Not Matched"
                                )
                            )
                        else:
                            results["Business_Risk_Category"] = (
                                "Not Available - Business Risk Column Missing"
                            )
                    else:
                        results["Business_Risk_Category"] = (
                            "Not Available - Historical Segmentation Missing"
                        )

                    st.success("Batch prediction completed!")
                    st.dataframe(results.head(100), use_container_width=True)

                    high_risk = results[results["ML_Risk_Category"] == "High Risk"].copy()
                    st.subheader("Batch prediction summary")
                    b1, b2, b3 = st.columns(3)
                    b1.metric("Customers scored", f"{len(results):,}")
                    b2.metric("High-risk customers", f"{len(high_risk):,}")
                    b3.metric(
                        "High-risk share",
                        format_percent(len(high_risk) / len(results) * 100 if len(results) else 0)
                    )

                    full_csv = results.to_csv(index=False).encode("utf-8")
                    high_csv = high_risk.to_csv(index=False).encode("utf-8")

                    d1, d2 = st.columns(2)
                    d1.download_button(
                        "⬇️ Download all predictions",
                        data=full_csv,
                        file_name="customer_churn_batch_predictions.csv",
                        mime="text/csv"
                    )
                    d2.download_button(
                        "⬇️ Download high-risk customers",
                        data=high_csv,
                        file_name="high_risk_customers.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Could not process uploaded CSV: {error}")
            st.info(
                "Check that the CSV has all required model columns and that numeric "
                "columns such as tenure, MonthlyCharges and TotalCharges contain valid "
                "numbers or blanks. Blank numeric cells are converted to missing values "
                "and handled by the model pipeline's imputer."
            )


# ============================================================
# TAB 5 — RETENTION ACTION PLAN
# ============================================================
with tab_actions:
    st.header("Evidence-based retention action plan")

    if recommendations is not None:
        st.subheader("Recommendations generated in notebook 09")
        st.dataframe(recommendations, use_container_width=True)
        st.download_button(
            "⬇️ Download retention action plan",
            data=recommendations.to_csv(index=False).encode("utf-8"),
            file_name="customer_retention_action_plan.csv",
            mime="text/csv"
        )
    else:
        st.warning(
            "Recommendation CSV not found. Expected `reports/business_recommendations.csv` "
            "or `reports/business_action_plan.csv`."
        )

    st.subheader("Operational guidance")
    st.markdown(
        """
        1. **High risk:** prioritize a human review and contact the customer to understand the concern.
        2. **Medium risk:** run a proactive check-in and resolve service friction early.
        3. **Low risk:** continue standard engagement; do not assume churn is impossible.
        4. Record the intervention, customer response, cost and subsequent churn outcome.
        5. Evaluate retention campaigns using a controlled test where possible.
        """
    )
    st.warning(
        "The IBM Telco dataset is observational. These patterns show association, "
        "not proof that a particular offer or intervention will prevent churn."
    )


# ============================================================
# 6. FOOTER
# ============================================================
st.divider()
st.caption(
    "Built for analytical decision support. Model probabilities are estimates; "
    "risk bands are operational labels; validate data quality and customer context before outreach."
)
