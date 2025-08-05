import streamlit as st
from loan_status_inference import show_loan_form
from plot_ui import show_plot_ui

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")

page = st.sidebar.radio("Navigation", ["🏠 Loan Form", "📊 Plot Explorer"])

if page == "🏠 Loan Form":
    show_loan_form()
elif page == "📊 Plot Explorer":
    show_plot_ui()