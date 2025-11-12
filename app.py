import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Load trained models
# -----------------------------
clf_model = joblib.load('../models/best_classification_model.pkl')
reg_model = joblib.load('../models/best_regression_model.pkl')

st.set_page_config(page_title="EMIPredict AI", layout="wide")
st.title(" EMIPredict AI — Comprehensive Financial Risk Assessment")

st.sidebar.header("Enter Customer Details")

# -----------------------------
# Demographics
# -----------------------------
st.sidebar.subheader(" Personal Information")
age = st.sidebar.number_input("Age", 18, 70, 30)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
marital_status = st.sidebar.selectbox("Marital Status", ["Single", "Married"])
education = st.sidebar.selectbox("Education Level", ["High School", "Graduate", "Professional"])

# -----------------------------
# Employment & Income
# -----------------------------
st.sidebar.subheader(" Employment & Income")
monthly_salary = st.sidebar.number_input("Monthly Salary (INR)", 10000, 300000, 50000)
employment_type = st.sidebar.selectbox("Employment Type", ["Private", "Government", "Self-Employed"])
years_of_employment = st.sidebar.number_input("Years of Employment", 0.0, 50.0, 5.0)
company_type = st.sidebar.selectbox("Company Type", ["MNC", "Startup", "Mid-size", "Public Sector"])

# -----------------------------
# Family & Housing
# -----------------------------
st.sidebar.subheader(" Family & Housing")
house_type = st.sidebar.selectbox("House Type", ["Own", "Rented", "Family"])
monthly_rent = st.sidebar.number_input("Monthly Rent (INR)", 0, 100000, 0)
family_size = st.sidebar.number_input("Family Size", 1, 10, 3)
dependents = st.sidebar.number_input("Dependents", 0, 10, 2)

# -----------------------------
# Monthly Expenses
# -----------------------------
st.sidebar.subheader(" Monthly Expenses")
school_fees = st.sidebar.number_input("School Fees (INR)", 0, 50000, 0)
college_fees = st.sidebar.number_input("College Fees (INR)", 0, 100000, 0)
travel_expenses = st.sidebar.number_input("Travel Expenses (INR)", 0, 50000, 5000)
groceries_utilities = st.sidebar.number_input("Groceries + Utilities (INR)", 0, 50000, 10000)
other_monthly_expenses = st.sidebar.number_input("Other Monthly Expenses (INR)", 0, 50000, 3000)

# -----------------------------
# Financial Status
# -----------------------------
st.sidebar.subheader(" Financial Status")
existing_loans = st.sidebar.selectbox("Existing Loans", ["Yes", "No"])
current_emi_amount = st.sidebar.number_input("Current EMI Amount (INR)", 0, 100000, 0)
credit_score = st.sidebar.number_input("Credit Score", 300, 850, 700)
bank_balance = st.sidebar.number_input("Bank Balance (INR)", 0, 1000000, 100000)
emergency_fund = st.sidebar.number_input("Emergency Fund (INR)", 0, 500000, 50000)

# -----------------------------
# Loan Request
# -----------------------------
st.sidebar.subheader(" Loan Request Details")
emi_scenario = st.sidebar.selectbox("EMI Scenario", [
    "Personal Loan EMI", "Education EMI", "Home Appliances EMI",
    "Vehicle EMI", "E-commerce Shopping EMI"
])
requested_amount = st.sidebar.number_input("Requested Loan Amount (INR)", 10000, 1000000, 100000)
requested_tenure = st.sidebar.number_input("Requested Tenure (Months)", 1, 120, 12)

# -----------------------------
# Prepare Data for Prediction
# -----------------------------
input_data = pd.DataFrame({
    'age': [age],
    'gender': [gender],
    'marital_status': [marital_status],
    'education': [education],
    'monthly_salary': [monthly_salary],
    'employment_type': [employment_type],
    'years_of_employment': [years_of_employment],
    'company_type': [company_type],
    'house_type': [house_type],
    'monthly_rent': [monthly_rent],
    'family_size': [family_size],
    'dependents': [dependents],
    'school_fees': [school_fees],
    'college_fees': [college_fees],
    'travel_expenses': [travel_expenses],
    'groceries_utilities': [groceries_utilities],
    'other_monthly_expenses': [other_monthly_expenses],
    'existing_loans': [existing_loans],
    'current_emi_amount': [current_emi_amount],
    'credit_score': [credit_score],
    'bank_balance': [bank_balance],
    'emergency_fund': [emergency_fund],
    'emi_scenario': [emi_scenario],
    'requested_amount': [requested_amount],
    'requested_tenure': [requested_tenure]
})

# Encode categorical fields using same encodings used in training
mapping_yes_no = {"Yes": 1, "No": 0}
for col in ['existing_loans']:
    input_data[col] = input_data[col].map(mapping_yes_no)

# Convert all remaining object fields to category codes
for col in input_data.select_dtypes('object').columns:
    input_data[col] = input_data[col].astype('category').cat.codes

# -----------------------------
# Predictions
# -----------------------------
if st.sidebar.button("Predict EMI Eligibility"):
    pred = clf_model.predict(input_data)[0]
    probs = clf_model.predict_proba(input_data)[0]  # Probability per class

    # Human-readable labels
    labels = {
        0: (" Not Eligible", "red"),
        1: (" High Risk (Partially Eligible)", "orange"),
        2: (" Eligible", "green")
    }

    label_text, color = labels.get(pred, ("Unknown", "gray"))

    # Display prediction
    st.markdown(
        f"<div style='background-color:{color}; padding:15px; border-radius:10px; color:white;'>"
        f"<h4> EMI Eligibility Prediction: {label_text}</h4>"
        f"</div>",
        unsafe_allow_html=True
    )

    # -----------------------------
    # Probability Graph
    # -----------------------------
    st.subheader(" Confidence Graph")

    class_labels = ["Not Eligible", "High Risk", "Eligible"]

    fig, ax = plt.subplots()
    ax.bar(class_labels, probs, color=['red', 'orange', 'green'])
    ax.set_ylabel('Probability')
    ax.set_ylim(0, 1)
    ax.set_title('Model Confidence for Each Class')
    for i, v in enumerate(probs):
        ax.text(i, v + 0.02, f"{v*100:.1f}%", ha='center', fontweight='bold')
    st.pyplot(fig)

# -----------------------------
# EMI Regression Prediction
# -----------------------------
if st.sidebar.button("Predict Max Monthly EMI"):
    emi = reg_model.predict(input_data)[0]
    st.info(f" Predicted Maximum Monthly EMI: ₹{emi:,.2f}")
