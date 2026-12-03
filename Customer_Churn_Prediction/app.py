import streamlit as st
import pandas as pd
import joblib

# Load Machine Learning Model
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / 'final_churn_model.pkl')
scaler = joblib.load(BASE_DIR / 'scaler.pkl')

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)
# Professional Custom CSS

st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: white;
}

h1 {
    color: #00D4FF;
    text-align: center;
    font-weight: bold;
}

h2, h3 {
    color: #00D4FF;
}

div.stButton > button {
    background-color: #007BFF;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #0056B3;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Main Title
# Professional Header

st.markdown(
    "<h1> CUSTOMER CHURN PREDICTION </h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; color:#AAB7C4;'>"
    "AI-Powered Customer Retention & Risk Analysis Dashboard"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

st.divider()

st.markdown(
    "<h3>👤 Customer Information</h3>",
    unsafe_allow_html=True
)

st.caption("Enter customer details below to analyze churn risk.")

# Customer Information
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    partner = st.selectbox("Partner", ["Yes", "No"])

    dependents = st.selectbox("Dependents", ["Yes", "No"])

    tenure = st.slider("Tenure (Months)", 0, 72, 12)

    phone_service = st.selectbox("Phone Service", ["Yes", "No"])

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

with col2:
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )
    # Additional Customer Information

st.divider()
st.markdown(
    "<h3>💳 Billing & Payment Information</h3>",
    unsafe_allow_html=True
)

st.caption("Provide contract and payment details for accurate analysis.")

col3, col4 = st.columns(2)

with col3:
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

with col4:
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=18.25,
        max_value=118.75,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=9000.0,
        value=1000.0
    )
    # Load Feature Columns
feature_columns = joblib.load('feature_columns.pkl')

st.divider()

# Prediction Button
if st.button("🚀 ANALYZE CUSTOMER CHURN RISK", use_container_width=True):

    # Create Customer Data
    customer_data = pd.DataFrame({
        'gender': [gender],
        'SeniorCitizen': [senior_citizen],
        'Partner': [partner],
        'Dependents': [dependents],
        'tenure': [tenure],
        'PhoneService': [phone_service],
        'MultipleLines': [multiple_lines],
        'InternetService': [internet_service],
        'OnlineSecurity': [online_security],
        'OnlineBackup': [online_backup],
        'DeviceProtection': [device_protection],
        'TechSupport': [tech_support],
        'StreamingTV': [streaming_tv],
        'StreamingMovies': [streaming_movies],
        'Contract': [contract],
        'PaperlessBilling': [paperless_billing],
        'PaymentMethod': [payment_method],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges]
    })

    # Encode Customer Data
    customer_encoded = pd.get_dummies(customer_data)

    customer_encoded = customer_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale Customer Data
    customer_scaled = scaler.transform(customer_encoded)

    # Make Prediction
    prediction = model.predict(customer_scaled)
    probability = model.predict_proba(customer_scaled)

    churn_probability = probability[0][1] * 100

    # Professional Prediction Result

st.divider()

st.markdown("### 📊 Customer Churn Analysis Result")

result_col1, result_col2 = st.columns(2)

with result_col1:
    st.metric(
        "⚠️ Churn Probability",
        f"{churn_probability:.2f}%"
    )

with result_col2:
    st.metric(
        "✅ No Churn Probability",
        f"{probability[0][0] * 100:.2f}%"
    )

st.markdown("#### Churn Risk Level")

st.progress(float(probability[0][1]))

if prediction[0] == 1:
    st.error("⚠️ High Risk: Customer May Churn!")
else:
    st.success("✅ Low Risk: Customer May Not Churn!")

st.caption(
    "Note: This result is an AI model prediction, not a guarantee."
)