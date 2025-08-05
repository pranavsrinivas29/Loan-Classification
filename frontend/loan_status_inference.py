import streamlit as st
import requests

FASTAPI_URL = "http://localhost:8000/predict"

def show_loan_form():
    #st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")
    st.title("🏦 Loan Approval Predictor")

    def get_prediction(payload: dict):
        try:
            response = requests.post(FASTAPI_URL, json=payload)
            if response.status_code == 200:
                res = response.json()
                return res["loan_status"], None
            else:
                return None, None, f"API Error: {response.status_code}"
        except requests.exceptions.ConnectionError:
            return None, None, "Connection Error: FastAPI server not reachable"


    with st.form("loan_form"):
        col1, col2 = st.columns(2)

        with col1:
            person_age = st.number_input("Age", min_value=18, max_value=100, value=30)
            person_gender = st.selectbox("Gender", ["male", "female"])
            person_income = st.number_input("Annual Income", min_value=0.0, value=50000.0)
            person_emp_exp = st.number_input("Employment Experience (years)", min_value=0.0, value=3.0)
            person_home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE"])
            loan_amnt = st.number_input("Loan Amount", min_value=100.0, value=15000.0)

        with col2:
            loan_intent = st.selectbox("Loan Intent", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "HOMEIMPROVEMENT"])
            loan_int_rate = st.number_input("Interest Rate (%)", min_value=0.0, value=12.5)
            loan_percent_income = st.slider("Loan as % of Income", 0.0, 1.0, 0.3)
            cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=0.0, value=3.0)
            credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
            previous_loan_defaults_on_file = st.selectbox("Previous Loan Default", ["No", "Yes"])
            person_education = st.selectbox("Education", ["High School", "Bachelor", "Master", "Associate"])

        submitted = st.form_submit_button("Submit")

    if submitted:
        payload = {
            "person_age": person_age,
            "person_gender": person_gender,
            "person_income": person_income,
            "person_emp_exp": person_emp_exp,
            "person_home_ownership": person_home_ownership,
            "loan_amnt": loan_amnt,
            "loan_intent": loan_intent,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
            "credit_score": credit_score,
            "previous_loan_defaults_on_file": previous_loan_defaults_on_file,
            "person_education": person_education
        }

        result, error = get_prediction(payload)

        if error:
            st.error(f"❌ {error}")
        else:
            st.success(f"✅ Loan Status: {result}")
            
            