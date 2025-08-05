# backend/model/preprocessing.py

import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import os

def preprocess_and_balance(df: pd.DataFrame, output_path: str, encoder_path: str) -> pd.DataFrame:
    # Drop missing values (or impute if needed)
    df = df.dropna()

    # Binary mapping
    df['previous_loan_defaults_on_file'] = df['previous_loan_defaults_on_file'].map({'Yes': 1, 'No': 0})

    # Label Encoding
    le_gender = LabelEncoder()
    le_home = LabelEncoder()
    le_intent = LabelEncoder()

    df['person_gender'] = le_gender.fit_transform(df['person_gender'])
    df['person_home_ownership'] = le_home.fit_transform(df['person_home_ownership'])
    df['loan_intent'] = le_intent.fit_transform(df['loan_intent'])

    # Save encoders
    os.makedirs(encoder_path, exist_ok=True)
    joblib.dump(le_gender, os.path.join(encoder_path, 'le_gender.pkl'))
    joblib.dump(le_home, os.path.join(encoder_path, 'le_home.pkl'))
    joblib.dump(le_intent, os.path.join(encoder_path, 'le_intent.pkl'))

    # One-hot encode person_education
    df = pd.get_dummies(df, columns=['person_education'], drop_first=True)
    onehot_columns = [col for col in df.columns if col.startswith('person_education_')]
    joblib.dump(onehot_columns, os.path.join(encoder_path, 'onehot_columns.pkl'))

    # Split features and target
    X = df.drop(columns=['loan_status'])
    y = df['loan_status']

    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)

    # Return balanced DataFrame
    balanced_df = pd.DataFrame(X_resampled, columns=X.columns)
    balanced_df['loan_status'] = y_resampled

    # Save balanced dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    balanced_df.to_csv(output_path, index=False)

    print(f"✅ Preprocessing complete. Balanced data saved to: {output_path}")
    return balanced_df

