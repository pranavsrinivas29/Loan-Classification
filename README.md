# 🏦 Loan Approval Prediction App

This project is a **modular machine learning application** that predicts whether a loan will be approved or rejected based on applicant and financial information. It uses a **Logistic Regression** model and includes both a **FastAPI backend** for inference and a **Streamlit frontend** for user interaction.
---

## 🖼 UI Screenshots

### 📝 Loan Form & Prediction

![Loan Form](images/inference.png)

![Plot](images/plot.png)
---

## 🎯 Project Goals

- Perform **data exploration** on loan application data
- Preprocess and **balance imbalanced classes** (loan approval status)
- Train a **logistic regression model** with hyperparameter tuning
- Build an **API layer using FastAPI** to serve predictions
- Build a **Streamlit UI** to allow user input and receive predictions
- Provide **explanations** for each prediction based on model awareness

---

## 🧱 Folder Structure

```bash
.
├── backend/                  # Backend (FastAPI + model + preprocess)
│   ├── main.py               # FastAPI app for prediction
│   ├── model/                # Saved trained model
│   ├── artifacts/            # Saved SHAP explainer or metadata
│   └── train_model.py        # Training script (Logistic Regression)
│
├── frontend/                 # Streamlit UI
│   ├── app.py                # Main Streamlit launcher
│   ├── loan_status_inference.py            # Loan form user interface
│   └── plot_ui.py            # Plot explorer interface
│   
│
├── encoders/                 # Saved encoders
│   ├── le_gender.pkl
│   ├── le_home.pkl
│   ├── le_intent.pkl
│   ├── onehot_columns.pkl
│   └── final_feature_order.pkl
│
├── data/
│   ├── loan_data.csv
│   └── loan_data_balanced.csv
│
├── notebooks/
│   ├── eda.ipynb             # Data exploration
│   └── preprocessing.ipynb   # Balancing + encoder saving
│
├── images                    # Screenshots of UI
└── README.md
```

🔄 Workflow Overview
1️⃣ EDA & Class Balance
- Load loan_data.csv
- Visualize target imbalance (loan_status)
- Perform univariate and bivariate analysis

2️⃣ Preprocessing
- Apply Label Encoding on: person_gender, loan_intent, person_home_ownership
- Apply OneHotEncoding on: person_education
- Handle imbalance via undersampling or SMOTE
- Save all encoders and column order for inference

3️⃣ Model Training (train_model.py)
- Train LogisticRegression with GridSearchCV
- Evaluate accuracy/F1 on test split
- Save model to backend/model/model.pkl

4️⃣ FastAPI Inference (main.py)
- Load model and encoders
- Accept input via /predict endpoint
- Preprocess incoming data
- Reorder features
- Predict using trained model

5️⃣ Streamlit UI (frontend/)
- Form-based UI for prediction
- Plot explorer (histograms, countplots, scatter, etc.)
- Explanation panel (top features contributing to prediction)

⚙️ Tech Stack
Python 3.11
Pandas, Scikit-learn – preprocessing and modeling
FastAPI – lightweight model serving
Streamlit – interactive frontend
Joblib – artifact saving
Matplotlib, Seaborn – EDA and visualizations