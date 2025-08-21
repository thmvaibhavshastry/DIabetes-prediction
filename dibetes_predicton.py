import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb
import streamlit as st

# Load dataset
df = pd.read_csv(r"C:\VS_ENGG\github_uploading projects\diabetes_project\diabetes.csv")
df = df.dropna()

X = df.drop('Outcome', axis=1)
y = df['Outcome']

X = pd.get_dummies(X)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(),
    'Support Vector Machine': SVC(),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'XGBoost': xgb.XGBClassifier(eval_metric='logloss')
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = accuracy_score(y_test, y_pred)

# Streamlit UI
st.title("Diabetes Prediction Model Comparison")

st.write("### Model Accuracies")
st.table(pd.DataFrame(list(results.items()), columns=["Model", "Accuracy"]))

# Final XGBoost
xgb_model = xgb.XGBClassifier(eval_metric='logloss')
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)

st.write("### Final XGBoost Evaluation")
st.write(f"Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")
st.write("Confusion Matrix:")
st.write(confusion_matrix(y_test, y_pred_xgb))
st.write("Classification Report:")
st.text(classification_report(y_test, y_pred_xgb))
