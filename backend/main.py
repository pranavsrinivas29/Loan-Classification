from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import os
import shap


app = FastAPI()

# Define correct paths
BASE_DIR = os.path.dirname(__file__)

# Move UP one level to access encoders/
ENCODER_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', 'encoders'))

# Load model
model = joblib.load(os.path.join(BASE_DIR, "model", "model.pkl"))

# Load encoders from ../encoders/
le_gender = joblib.load(os.path.join(ENCODER_DIR, "le_gender.pkl"))
le_home = joblib.load(os.path.join(ENCODER_DIR, "le_home.pkl"))
le_intent = joblib.load(os.path.join(ENCODER_DIR, "le_intent.pkl"))
onehot_cols = joblib.load(os.path.join(ENCODER_DIR, "onehot_columns.pkl"))
final_feature_order = joblib.load(os.path.join(ENCODER_DIR, "final_feature_order.pkl"))
explainer = joblib.load(os.path.join(BASE_DIR, "artifacts", "explainer.pkl"))


class LoanInput(BaseModel):
    person_age: float
    person_gender: str
    person_income: float
    person_emp_exp: float
    person_home_ownership: str
    loan_amnt: float
    loan_intent: str
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: float
    credit_score: float
    previous_loan_defaults_on_file: str
    person_education: str
    
@app.post("/predict")
def predict(data: LoanInput):
    row = pd.DataFrame([data.dict()])

    # Encode inputs
    row['previous_loan_defaults_on_file'] = row['previous_loan_defaults_on_file'].map({'Yes': 1, 'No': 0})
    row['person_gender'] = le_gender.transform(row['person_gender'])
    row['person_home_ownership'] = le_home.transform(row['person_home_ownership'])
    row['loan_intent'] = le_intent.transform(row['loan_intent'])

    # One-hot encode education
    row = pd.get_dummies(row, columns=['person_education'])
    for col in onehot_cols:
        if col not in row.columns:
            row[col] = 0
            
    row = row.reindex(columns=final_feature_order, fill_value=0)
    # SHAP explanation
    shap_values = explainer(row)
    contribs = shap_values.values[0]
    top_indices = sorted(range(len(contribs)), key=lambda i: abs(contribs[i]), reverse=True)[:3]
    """explanation = [
        f"{row.columns[i]} = {row.iloc[0, i]} ({'↑' if contribs[i] > 0 else '↓'})"
        for i in top_indices
    ]"""

    pred = model.predict(row)[0]
    return {"loan_status": int(pred), "reason": "Reason"}
    #return {"loan_status": int(pred), "reason": explanation}
