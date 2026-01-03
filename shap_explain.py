import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

df=pd.read_csv(r'C:\customer churn prediction system\WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop(columns=['customerID'], inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Encode categoricals
from sklearn.preprocessing import LabelEncoder
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

X = df.drop("Churn", axis=1)

# Load trained model
model = joblib.load("churn_model.pkl")

# SHAP Explainer
explainer = shap.Explainer(model, X)
shap_values = explainer(X)

# 1️⃣ Global Feature Importance
shap.summary_plot(shap_values, X)

# 2️⃣ Bar Plot
shap.summary_plot(shap_values, X, plot_type="bar")

# 3️⃣ Single Customer Explanation
shap.waterfall_plot(shap_values[0])
