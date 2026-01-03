"""
Enhanced Dashboard with Advanced Visualizations
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import json
from pathlib import Path

st.set_page_config(
    page_title="Customer Churn Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .prediction-success {
        color: #28a745;
        font-size: 20px;
        font-weight: bold;
    }
    .prediction-danger {
        color: #dc3545;
        font-size: 20px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.title("📉 Customer Churn Prediction Dashboard")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Select View", ["Prediction", "Model Analytics", "Batch Predictions", "System Health"])

# API endpoint
API_URL = "http://127.0.0.1:8000"

def get_model_metrics():
    """Load model metrics from history"""
    metrics_path = Path('model_metrics.json')
    if metrics_path.exists():
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return []

# PAGE 1: PREDICTION
if page == "Prediction":
    st.write("Enter customer details to predict churn probability.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Demographics")
        gender = st.selectbox("Gender", [0, 1], format_func=lambda x: "Female" if x==0 else "Male")
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        partner = st.selectbox("Partner", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        dependents = st.selectbox("Dependents", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        tenure = st.slider("Tenure (months)", 0, 72, 12)
    
    with col2:
        st.subheader("Services")
        phone_service = st.selectbox("Phone Service", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        multiple_lines = st.selectbox("Multiple Lines", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        internet_service = st.selectbox("Internet Service", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        online_security = st.selectbox("Online Security", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        online_backup = st.selectbox("Online Backup", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("More Services")
        device_protection = st.selectbox("Device Protection", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        tech_support = st.selectbox("Tech Support", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        streaming_tv = st.selectbox("Streaming TV", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        streaming_movies = st.selectbox("Streaming Movies", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    
    with col4:
        st.subheader("Contract & Billing")
        contract = st.selectbox("Contract", [0, 1, 2], format_func=lambda x: ["Month-to-Month", "One Year", "Two Year"][x])
        paperless_billing = st.selectbox("Paperless Billing", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        payment_method = st.selectbox("Payment Method", [0, 1, 2, 3], format_func=lambda x: ["Electronic check", "Mailed check", "Bank transfer", "Credit card"][x])
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0)
    
    # Prediction button
    if st.button("🔮 Predict Churn", use_container_width=True):
        input_data = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }
        
        try:
            response = requests.post(f"{API_URL}/predict", json=input_data)
            
            if response.status_code == 200:
                result = response.json()
                
                col_left, col_right = st.columns(2)
                
                with col_left:
                    st.markdown("### Prediction Result")
                    if result['churn_prediction'] == "Yes":
                        st.markdown('<p class="prediction-danger">⚠️ HIGH CHURN RISK</p>', unsafe_allow_html=True)
                    else:
                        st.markdown('<p class="prediction-success">✅ LOW CHURN RISK</p>', unsafe_allow_html=True)
                
                with col_right:
                    st.markdown("### Churn Probability")
                    prob = result["churn_probability"]
                    fig = go.Figure(data=[go.Gauge(
                        mode="gauge+number+delta",
                        value=prob * 100,
                        title={'text': "Churn Risk (%)"},
                        domain={'x': [0, 1], 'y': [0, 1]},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 25], 'color': "lightgreen"},
                                {'range': [25, 50], 'color': "yellow"},
                                {'range': [50, 75], 'color': "orange"},
                                {'range': [75, 100], 'color': "red"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 75
                            }
                        }
                    )])
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                
                st.success(f"Prediction completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            else:
                st.error(f"API error: {response.status_code}")
        
        except Exception as e:
            st.error(f"Connection error: {str(e)}")

# PAGE 2: MODEL ANALYTICS
elif page == "Model Analytics":
    st.subheader("Model Performance Analytics")
    
    metrics = get_model_metrics()
    
    if metrics:
        # Convert to DataFrame for easier manipulation
        df_metrics = pd.DataFrame(metrics)
        df_metrics['timestamp'] = pd.to_datetime(df_metrics['timestamp'])
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Latest Accuracy",
                f"{df_metrics['accuracy'].iloc[-1]:.2%}",
                delta=f"{(df_metrics['accuracy'].iloc[-1] - df_metrics['accuracy'].iloc[0]):.2%}" if len(df_metrics) > 1 else None
            )
        
        with col2:
            st.metric(
                "Latest F1 Score",
                f"{df_metrics['f1_score'].iloc[-1]:.3f}",
                delta=f"{(df_metrics['f1_score'].iloc[-1] - df_metrics['f1_score'].iloc[0]):.3f}" if len(df_metrics) > 1 else None
            )
        
        with col3:
            st.metric(
                "Latest ROC-AUC",
                f"{df_metrics['roc_auc'].iloc[-1]:.3f}",
                delta=f"{(df_metrics['roc_auc'].iloc[-1] - df_metrics['roc_auc'].iloc[0]):.3f}" if len(df_metrics) > 1 else None
            )
        
        # Metrics over time
        st.markdown("### Performance Trends")
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_metrics['timestamp'], y=df_metrics['accuracy'],
            name='Accuracy', mode='lines+markers'
        ))
        fig.add_trace(go.Scatter(
            x=df_metrics['timestamp'], y=df_metrics['f1_score'],
            name='F1 Score', mode='lines+markers'
        ))
        fig.add_trace(go.Scatter(
            x=df_metrics['timestamp'], y=df_metrics['roc_auc'],
            name='ROC-AUC', mode='lines+markers'
        ))
        
        fig.update_layout(
            title="Model Metrics Over Time",
            xaxis_title="Date",
            yaxis_title="Score",
            hovermode='x unified',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Metrics table
        st.dataframe(
            df_metrics[['timestamp', 'accuracy', 'f1_score', 'roc_auc']].sort_values('timestamp', ascending=False),
            use_container_width=True
        )
    else:
        st.info("No metrics history available yet. Run model training to generate metrics.")

# PAGE 3: BATCH PREDICTIONS
elif page == "Batch Predictions":
    st.subheader("Batch Predictions")
    
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {len(df)} records")
        
        if st.button("🚀 Run Batch Prediction", use_container_width=True):
            predictions = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, row in df.iterrows():
                try:
                    response = requests.post(f"{API_URL}/predict", json=row.to_dict())
                    if response.status_code == 200:
                        result = response.json()
                        predictions.append({
                            **row.to_dict(),
                            "predicted_churn": result['churn_prediction'],
                            "churn_probability": result["churn_probability"]
                        })
                    
                    progress = (idx + 1) / len(df)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing: {idx + 1}/{len(df)}")
                
                except Exception as e:
                    st.error(f"Error on row {idx}: {str(e)}")
            
            if predictions:
                df_results = pd.DataFrame(predictions)
                st.success(f"✅ Processed {len(predictions)} records")
                st.dataframe(df_results, use_container_width=True)
                
                # Download results
                csv = df_results.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name=f"churn_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
                
                # Statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    churn_count = (df_results['predicted_churn'] == 'Yes').sum()
                    st.metric("Predicted Churns", churn_count, f"{churn_count/len(df_results)*100:.1f}%")
                with col2:
                    avg_prob = df_results['churn_probability'].mean()
                    st.metric("Avg Churn Probability", f"{avg_prob:.3f}")
                with col3:
                    max_prob = df_results['churn_probability'].max()
                    st.metric("Max Churn Probability", f"{max_prob:.3f}")

# PAGE 4: SYSTEM HEALTH
elif page == "System Health":
    st.subheader("System Health & Status")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        try:
            response = requests.get(f"{API_URL}/docs")
            st.metric("API Status", "🟢 Running", help="FastAPI server status")
        except:
            st.metric("API Status", "🔴 Offline")
    
    with col2:
        metrics = get_model_metrics()
        if metrics:
            last_update = pd.to_datetime(metrics[-1]['timestamp'])
            days_ago = (datetime.now() - last_update).days
            st.metric("Last Model Update", f"{days_ago}d ago")
        else:
            st.metric("Last Model Update", "Never")
    
    with col3:
        if Path('churn_model.pkl').exists():
            st.metric("Model", "✅ Loaded")
        else:
            st.metric("Model", "❌ Missing")
    
    with col4:
        if Path('scaler.pkl').exists():
            st.metric("Scaler", "✅ Loaded")
        else:
            st.metric("Scaler", "❌ Missing")
    
    # System info
    st.markdown("### System Information")
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.info(f"""
        **Retrain Log**: `retrain.log`
        **Metrics History**: `model_metrics.json`
        **Server Time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """)
    
    with col_info2:
        if Path('retrain.log').exists():
            with open('retrain.log', 'r') as f:
                log_content = f.read()
                st.text_area("Recent Logs (Last 20 lines)", value='\n'.join(log_content.split('\n')[-20:]), height=200)
