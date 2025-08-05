import pandas as pd
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import shap


def train_logistic_model(data_path: str, model_path: str, encoders_path: str, artifacts_path: str):
    # 1. Load balanced data
    df = pd.read_csv(data_path)
    
    X = df.drop(columns=['loan_status'])
    y = df['loan_status']

    # 2. Split train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Define model and hyperparameter grid
    model = LogisticRegression(solver='liblinear', max_iter=1000)

    os.makedirs(os.path.dirname(encoders_path), exist_ok=True)
    joblib.dump(X.columns.tolist(), "../encoders/final_feature_order.pkl")
    
    
    

    param_grid = {
        'C': [0.01, 0.1, 1.0, 10],
        'penalty': ['l1', 'l2']
    }

    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='f1', verbose=1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    os.makedirs(os.path.dirname(artifacts_path), exist_ok=True)
    explainer = shap.LinearExplainer(best_model, X_train, feature_perturbation="interventional")
    joblib.dump(explainer, artifacts_path)
    
    # 4. Evaluate on test set and save the best model
    y_pred = best_model.predict(X_test)

    print("\n✅ Best Model Parameters:", grid_search.best_params_)
    print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")

    
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best_model, model_path)
    print(f"\n✅ Model saved to: {model_path}")