from fastapi import FastAPI
import joblib
import pandas as pd
import numpy as np

app=FastAPI(title="Customer Churn Prediction API")

model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")

# Feature names (ORDER MATTERS)
FEATURES = [
    'gender','SeniorCitizen','Partner','Dependents','tenure',
    'PhoneService','MultipleLines','InternetService','OnlineSecurity',
    'OnlineBackup','DeviceProtection','TechSupport','StreamingTV',
    'StreamingMovies','Contract','PaperlessBilling','PaymentMethod',
    'MonthlyCharges','TotalCharges'
]

@app.post("/predict")
def predict_churn(data: dict):
    df = pd.DataFrame([data])
    df = scaler.transform(df)
    
    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    return {
        "churn_prediction": "Yes" if pred == 1 else "No",
        "churn_probability": round(float(prob), 3)
    }
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")

# Feature names (ORDER MATTERS)
FEATURES = [
    'gender','SeniorCitizen','Partner','Dependents','tenure',
    'PhoneService','MultipleLines','InternetService','OnlineSecurity',
    'OnlineBackup','DeviceProtection','TechSupport','StreamingTV',
    'StreamingMovies','Contract','PaperlessBilling','PaymentMethod',
    'MonthlyCharges','TotalCharges'
]

@app.post("/predict")
def predict_churn(data: dict):
    df = pd.DataFrame([data])
    df = scaler.transform(df)
    
    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    return {
        "churn_prediction": "Yes" if pred == 1 else "No",
        "churn_probability": round(float(prob), 3)
    }