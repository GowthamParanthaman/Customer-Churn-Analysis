# Customer Churn Analytics & Retention Decision Support System

<p align="center">

**An End-to-End Machine Learning and Business Analytics Project**

Predict customer churn, identify high-risk customers, and support data-driven customer retention strategies.

[Live Demo](https://customer-churn-analysis-ydncgtzrfc98jaoheveza7.streamlit.app/) · [GitHub Repository](https://github.com/GowthamParanthaman/Customer-Churn-Analysis)

</p>

---

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Losing existing customers can affect revenue, profitability, and long-term business growth.

This project develops an interactive **Customer Churn Analytics and Retention Decision Support System** using the IBM Telco Customer Churn dataset.

The application combines Exploratory Data Analysis (EDA), Machine Learning, customer risk segmentation, and interactive dashboards to identify customers who are more likely to leave a service.

It provides both business-based risk analysis and ML-based churn predictions to help businesses make informed retention decisions.

## Business Problem

Businesses often struggle to identify customers who are likely to discontinue their services.

Without proper analysis, companies may:

- Fail to identify high-risk customers.
- Spend retention budgets inefficiently.
- Overlook important churn patterns.
- Make decisions without sufficient customer insights.

**Objective:** Build a data-driven solution that identifies churn patterns, estimates customer churn probability, segments customers by risk, and supports targeted retention strategies.

## Key Features

### 1. Customer Churn Analytics Dashboard
- Total customer analysis.
- Churned and retained customer distribution.
- Overall observed churn rate.
- Average monthly charges.
- Contract-based churn analysis.

### 2. Machine Learning Prediction
- Logistic Regression classification model.
- Customer-level churn probability estimation.
- Configurable decision threshold (currently 0.65).
- High, Medium, and Low ML risk categories.

### 3. Business Risk Segmentation
- Rule-based customer risk classification.
- Business risk summary.
- Actual churn rate by risk category.
- Comparison between business risk and ML risk.

### 4. Individual Customer Prediction
- Enter customer information.
- Generate churn probability.
- View predicted churn outcome.
- Identify customer risk category.

### 5. Batch Prediction
- Upload customer data through CSV.
- Generate predictions for multiple customers.
- View batch prediction summary.
- Download all predictions.
- Download high-risk customer records.

### 6. Retention Decision Support
- Identify high-risk customer groups.
- Support targeted retention planning.
- Provide analytical insights for business decisions.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Database | PostgreSQL |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Development | VS Code, Git, GitHub |
| Deployment | Streamlit Community Cloud |

## Dataset Information

**Dataset:** IBM Telco Customer Churn

**Dataset size:** 7,043 customer records

**Target variable:** `Churn`

The dataset contains customer information related to:

- Demographics
- Customer account details
- Subscription services
- Contract information
- Payment methods
- Monthly and total charges
- Customer churn status

## Model Development

The project uses Logistic Regression to estimate the probability of customer churn.

### Model Evaluation

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 77.15% |
| Precision | 55.91% |
| Recall | 65.78% |
| F1-Score | 60.44% |
| ROC-AUC | 84.07% |

**Decision Threshold:** 0.65

These results represent the model evaluation previously recorded during project development. Actual performance should be interpreted alongside the evaluation methodology and class distribution.

### Important Predictive Factors

Previously calculated permutation importance identified the following influential predictive features:

- Tenure
- Internet Service
- Monthly Charges
- Contract Type

These are predictive associations, not proof of causal relationships.

## Business Insights

The historical dataset contains:

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |
| Observed Churn Rate | 26.54% |

### Risk Segmentation Insights

| Risk Category | Customers | Actual Churn Rate |
|---|---:|---:|
| Business High Risk | 3,552 | 45.64% |
| Business Medium Risk | 1,900 | 11.16% |
| Business Low Risk | 1,591 | 2.26% |
| ML High Risk | 2,356 | 56.75% |
| ML Medium Risk | 1,702 | 23.27% |
| ML Low Risk | 2,985 | 4.56% |

The ML-based high-risk segment has a higher historical observed churn rate than the business-based high-risk segment.

This comparison helps demonstrate how predictive modelling can complement traditional business risk rules.

## Application Screenshots

The deployed application includes the following sections:

1. Overview Dashboard
2. Business Risk vs ML Risk Comparison
3. Individual Customer Prediction
4. Batch Customer Prediction
5. Retention Actions

*Add screenshots of each section here to make the repository easier to explore.*

## Project Structure

```text
Customer-Churn-Analysis/
│
├── app.py
├── requirements.txt
├── README.md
│
├── telco_churn_cleaned.csv
├── customer_churn_final_model.pkl
│
├── business_risk_summary.csv
├── ml_risk_summary.csv
├── business_vs_ml_risk_comparison.csv
├── customer_risk_segmentation.csv
├── business_recommendations.csv
│
├── notebooks/
├── dataset/
├── models/
├── reports/
├── sql/
└── visualization/
```

*The structure above represents the project components; actual repository folders and files may vary.*

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- VS Code (recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/GowthamParanthaman/Customer-Churn-Analysis.git
```

### Step 2: Navigate to the Project

```bash
cd Customer-Churn-Analysis
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Live Application

Explore the deployed Customer Churn Analytics Dashboard:

**https://customer-churn-analysis-ydncgtzrfc98jaoheveza7.streamlit.app/**

## Future Enhancements

- Model comparison with Random Forest and XGBoost.
- Explainable AI using SHAP.
- Customer-level retention recommendation engine.
- Advanced customer segmentation.
- Automated model monitoring.
- Improved model calibration and threshold optimization.

## Limitations

- Predictions are estimates and not guaranteed outcomes.
- Historical churn patterns may not represent future customer behaviour.
- Business risk categories and ML risk categories use different classification approaches.
- Retention recommendations should be validated against customer context and business constraints.

## Author

**Gowtham P**

M.Sc. Data Science and Business Analysis

**Areas of Interest:** Data Analytics | Machine Learning | AI | Business Intelligence

- GitHub: https://github.com/GowthamParanthaman

---

<p align="center">

**Built to transform customer data into actionable business insights.**

</p>
<img width="1331" height="741" alt="Screenshot 2026-12-03 115313" src="https://github.com/user-attachments/assets/9c625044-11ef-4719-9ab5-de58603f24fd" />
<img width="1235" height="709" alt="Screenshot 2026-12-03 115341" src="https://github.com/user-attachments/assets/1152908a-e529-47ec-a75c-fdc77b69f847" />
<img width="1326" height="763" alt="Screenshot 2026-12-03 115356" src="https://github.com/user-attachments/assets/9a52ff42-910b-4900-ad3f-d574c446806e" />


