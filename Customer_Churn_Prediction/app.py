
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ----------------------------------
# 2. LOAD MODEL FILES
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent

try:
    model = joblib.load(BASE_DIR / "final_churn_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    feature_columns = joblib.load(BASE_DIR / "feature_columns.pkl")

except Exception as e:
    st.error("Unable to load model files.")
    st.error(f"Error: {e}")
    st.stop()

# ----------------------------------
# 3. CUSTOM DESIGN
# ----------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

div[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 50px;
    font-size: 16px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# 4. APP HEADER
# ----------------------------------

st.title("📊 Customer Churn Prediction System")

st.markdown("""
Predict whether a customer is likely to leave a company
using a Machine Learning model.
""")

st.divider()

# ----------------------------------
# 5. CUSTOMER INFORMATION FORM
# ----------------------------------

st.subheader("👤 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    tenure = st.slider(
        "Tenure (Months)",
        0, 72, 12
    )

with col2:
    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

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

with col3:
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

st.divider()

# ----------------------------------
# 6. BILLING INFORMATION
# ----------------------------------

st.subheader("💳 Billing Information")

bill_col1, bill_col2, bill_col3 = st.columns(3)

with bill_col1:
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

with bill_col2:
    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

with bill_col3:
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

charge_col1, charge_col2 = st.columns(2)

with charge_col1:
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=1000.0,
        value=70.0,
        step=1.0
    )

with charge_col2:
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=100000.0,
        value=840.0,
        step=1.0
    )

st.divider()

# ----------------------------------
# 7. PREDICTION
# ----------------------------------

if st.button(
    "🚀 ANALYZE CUSTOMER CHURN RISK",
    use_container_width=True
):

    customer_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })

    # Encode categorical columns
    customer_encoded = pd.get_dummies(
        customer_data,
        dtype=int
    )

    # Match training feature columns
    customer_encoded = customer_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale customer data
    customer_scaled = scaler.transform(customer_encoded)

    # Predict churn
    prediction = model.predict(customer_scaled)
    probability = model.predict_proba(customer_scaled)

    churn_probability = float(probability[0][1])
    no_churn_probability = float(probability[0][0])

    # ----------------------------------
    # 8. DISPLAY RESULTS
    # ----------------------------------

    st.divider()

    st.subheader("📊 Customer Churn Analysis Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "⚠️ Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with result_col2:
        st.metric(
            "✅ No Churn Probability",
            f"{no_churn_probability * 100:.2f}%"
        )

    st.markdown("### Churn Risk Level")

    st.progress(churn_probability)

    if prediction[0] == 1:
        st.error(
            "⚠️ High Risk: This customer may leave the company."
        )

        st.markdown(
            "**Recommendation:** Contact the customer and offer "
            "suitable retention benefits."
        )

    else:
        st.success(
            "✅ Low Risk: This customer is less likely to leave."
        )

        st.markdown(
            "**Recommendation:** Continue providing good customer service."
        )

    st.caption(
        "Note: This is a Machine Learning prediction, not a guarantee."
    )

# ----------------------------------
# 9. FOOTER
# ----------------------------------

st.divider()

st.markdown(
    "<center>Built with ❤️ using Python, Machine Learning & Streamlit</center>",
    unsafe_allow_html=True
)
