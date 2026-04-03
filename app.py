import streamlit as st
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

# ─── Page Config ───────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# ─── Train & Cache Model ────────────────────────────────
@st.cache_resource
def load_model():
    df = pd.read_csv('data/telco_churn_cleaned.csv')
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    xgb = XGBClassifier(n_estimators=100, random_state=42,
                        eval_metric='logloss')
    xgb.fit(X_train_sm, y_train_sm)
    return xgb, X.columns.tolist()

model, feature_cols = load_model()

# ─── Header ────────────────────────────────────────────
st.title("📊 Customer Churn Prediction App")
st.markdown("### Will this customer leave? Enter their details below.")
st.markdown("---")

# ─── Input Form ────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Customer Info")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

with col2:
    st.subheader("📱 Services")
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_sec = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_bak = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

with col3:
    st.subheader("💰 Billing")
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
    device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])

st.markdown("---")

# ─── Predict Button ────────────────────────────────────
if st.button("🔮 Predict Churn", use_container_width=True):

    # Build input dict
    input_dict = {col: 0 for col in feature_cols}

    # Fill numerical
    input_dict['tenure'] = tenure
    input_dict['MonthlyCharges'] = monthly
    input_dict['TotalCharges'] = monthly * tenure
    input_dict['SeniorCitizen'] = 1 if senior == "Yes" else 0
    input_dict['gender'] = 1 if gender == "Male" else 0
    input_dict['Partner'] = 1 if partner == "Yes" else 0
    input_dict['Dependents'] = 1 if dependents == "Yes" else 0
    input_dict['PhoneService'] = 1 if phone == "Yes" else 0
    input_dict['PaperlessBilling'] = 1 if paperless == "Yes" else 0
    input_dict['AvgMonthlySpend'] = monthly * tenure / (tenure + 1)
    input_dict['IsNewCustomer'] = 1 if tenure < 12 else 0
    input_dict['HighBill'] = 1 if monthly > 65 else 0

    # Fill encoded columns
    if multiple == "Yes":
        input_dict['MultipleLines_Yes'] = 1
    elif multiple == "No phone service":
        input_dict['MultipleLines_No phone service'] = 1

    if internet == "Fiber optic":
        input_dict['InternetService_Fiber optic'] = 1
    elif internet == "No":
        input_dict['InternetService_No'] = 1

    if online_sec == "Yes":
        input_dict['OnlineSecurity_Yes'] = 1
    elif online_sec == "No internet service":
        input_dict['OnlineSecurity_No internet service'] = 1

    if online_bak == "Yes":
        input_dict['OnlineBackup_Yes'] = 1
    elif online_bak == "No internet service":
        input_dict['OnlineBackup_No internet service'] = 1

    if device == "Yes":
        input_dict['DeviceProtection_Yes'] = 1
    elif device == "No internet service":
        input_dict['DeviceProtection_No internet service'] = 1

    if contract == "One year":
        input_dict['Contract_One year'] = 1
    elif contract == "Two year":
        input_dict['Contract_Two year'] = 1

    if payment == "Credit card (automatic)":
        input_dict['PaymentMethod_Credit card (automatic)'] = 1
    elif payment == "Electronic check":
        input_dict['PaymentMethod_Electronic check'] = 1
    elif payment == "Mailed check":
        input_dict['PaymentMethod_Mailed check'] = 1

    # Predict
    input_df = pd.DataFrame([input_dict])
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    # ─── Result Display ─────────────────────────────────
    st.markdown("## 🎯 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ **HIGH CHURN RISK** — This customer is likely to leave!")
        st.metric("Churn Probability", f"{probability*100:.1f}%")
        st.markdown("### 💡 Recommended Actions")
        st.markdown("""
        - 📞 Call the customer with a retention offer
        - 💰 Offer a discount on monthly charges
        - 📋 Suggest switching to a yearly contract
        - 🎁 Provide free service upgrade for 1 month
        """)
    else:
        st.success(f"✅ **LOW CHURN RISK** — This customer is likely to stay!")
        st.metric("Churn Probability", f"{probability*100:.1f}%")
        st.markdown("### 💡 Recommended Actions")
        st.markdown("""
        - 😊 Customer is satisfied — maintain service quality
        - 🎯 Good candidate for upselling premium services
        - ⭐ Consider loyalty rewards program
        """)

    # Probability bar
    st.markdown("### 📊 Churn Probability Gauge")
    col_a, col_b = st.columns(2)
    with col_a:
        st.progress(float(probability))
        st.caption(f"Churn Risk: {probability*100:.1f}%")

# ─── Footer ────────────────────────────────────────────
st.markdown("---")
st.caption("Built with XGBoost + SMOTE | Customer Churn Prediction Project")