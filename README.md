# 🎯 Customer Churn Prediction System

A comprehensive machine learning system for predicting customer churn with auto-retraining, REST API, interactive dashboard, and advanced model interpretability using SHAP.

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Components](#components)
- [API Documentation](#api-documentation)
- [Dashboard Guide](#dashboard-guide)
- [Auto-Retraining Pipeline](#auto-retraining-pipeline)
- [Model Interpretability](#model-interpretability)
- [Performance](#performance)
- [Contributing](#contributing)

## 🎨 Overview

This system predicts whether a customer will churn (leave) using machine learning. It combines:

- **XGBoost** for high-accuracy predictions
- **FastAPI** for REST API serving
- **Streamlit** for interactive dashboard
- **SHAP** for model interpretability
- **Automated retraining** for continuous improvement

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Customer Churn System                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                ┌─────────────┼─────────────┐
                │             │             │
                ▼             ▼             ▼
        ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
        │  Dashboard   │  │  REST API    │  │  SHAP        │
        │ (Streamlit)  │  │  (FastAPI)   │  │  Explain     │
        │              │  │              │  │  (Notebook)  │
        └──────────────┘  └──────────────┘  └──────────────┘
                │             │                     │
                └─────────────┼─────────────────────┘
                              │
                ┌─────────────┴─────────────┐
                │                           │
                ▼                           ▼
        ┌──────────────────┐        ┌──────────────────┐
        │  ML Model        │        │  Auto-Retrain    │
        │  (XGBoost)       │        │  Pipeline        │
        │                  │        │  (Daily Check)   │
        │ Accuracy: 80%    │        │                  │
        │ ROC-AUC: 0.85    │        │  Monitors Drift  │
        └──────────────────┘        │  Retrains Model  │
                │                   └──────────────────┘
                │
                ▼
        ┌──────────────────────┐
        │  Data (CSV)          │
        │  & Metrics History   │
        └──────────────────────┘
```

## ✨ Features

### 1. **Real-time Predictions**

- Single customer prediction
- Batch predictions from CSV
- Probability scores

### 2. **Interactive Dashboard**

- 4 different views:
  - 🔮 **Prediction**: Real-time churn prediction
  - 📊 **Model Analytics**: Performance tracking over time
  - 📥 **Batch Predictions**: Process multiple customers
  - 🏥 **System Health**: Monitor API and model status

### 3. **Auto-Retraining Pipeline**

- Scheduled retraining (daily)
- Data drift detection
- Metrics tracking and history
- Automatic logging

### 4. **Model Interpretability**

- SHAP summary plots
- Feature importance visualization
- Individual prediction explanations
- Waterfall plots for decision breakdown

### 5. **REST API**

- FastAPI with automatic documentation
- Single prediction endpoint
- Error handling
- Scalable architecture

## 📦 Installation

### Prerequisites

- Python 3.8+
- pip or conda

### Steps

```bash
cd "customer churn prediction system"

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import pandas, sklearn, xgboost, streamlit, fastapi; print('All packages installed!')"
```

## 🚀 Quick Start

### Option 1: Full System (Recommended)

**Terminal 1 - Start API:**

```bash
python api.py
# or
uvicorn api:app --reload
```

**Terminal 2 - Start Dashboard:**

```bash
streamlit run dashboard.py
```

**Terminal 3 - Run Model Training (First time):**

```bash
python main.py
```

**Terminal 4 - Setup Auto-Retraining (Optional):**

```bash
python auto_retrain.py
```

### Option 2: Dashboard Only

```bash
streamlit run dashboard.py
```

### Option 3: API Only

```bash
python api.py
```

### Option 4: SHAP Explanations

```bash
python shap_explain.py
```

## 📁 Project Structure

```
customer churn prediction system/
├── main.py                    # Training pipeline
├── api.py                     # FastAPI REST server
├── dashboard.py               # Streamlit dashboard (4-page enhanced)
├── shap_explain.py            # Model interpretability
├── auto_retrain.py            # Auto-retraining pipeline (NEW)
├── churn_model.pkl            # Trained XGBoost model
├── scaler.pkl                 # StandardScaler for features
├── model_metrics.json         # Metrics history (auto-generated)
├── retrain.log                # Retraining logs (auto-generated)
├── WA_Fn-UseC_-Telco...csv    # Training dataset
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── Figure_*.png               # Visualization outputs
```

## 🔧 Components

### 1. **main.py** - Model Training

```python
# Loads data → Cleans → Encodes → Trains XGBoost → Evaluates → Saves
```

- Input: CSV dataset
- Output: `churn_model.pkl`, `scaler.pkl`
- Models tested: Logistic Regression, Random Forest, XGBoost
- Best: XGBoost with 80%+ accuracy

### 2. **api.py** - FastAPI Server

```
POST /predict
├── Input: Customer features (19 numeric values)
├── Output: {
│   "churn_prediction": "Yes/No",
│   "churn_probability": 0.0-1.0
│ }
└── Docs: http://127.0.0.1:8000/docs
```

### 3. **dashboard.py** - Streamlit Dashboard

Four-page interactive dashboard:

**Page 1: Prediction** 🔮

- Input 19 customer features
- Real-time prediction with gauge chart
- Color-coded risk levels (green → red)

**Page 2: Model Analytics** 📊

- Performance metrics over time
- Trend visualization
- Model health metrics
- Comparison with baseline

**Page 3: Batch Predictions** 📥

- Upload CSV with multiple customers
- Process all at once
- Download results
- Churn statistics

**Page 4: System Health** 🏥

- API status monitoring
- Model last update
- Log file viewer
- System information

### 4. **auto_retrain.py** - Auto-Retraining Pipeline (NEW)

```python
AutoRetrainer
├── load_and_prepare_data()   # Data cleaning & encoding
├── train_model()             # XGBoost training
├── should_retrain()          # Check if retraining needed
├── save_metrics_history()    # Track performance
└── run()                     # Execute full pipeline
```

**Triggers retraining when:**

- Model is > 7 days old
- Data drift detected
- Manual trigger

**Outputs:**

- `retrain.log` - Detailed logs
- `model_metrics.json` - Performance history
- Updated `churn_model.pkl`

### 5. **shap_explain.py** - Model Interpretability

Generates SHAP explanations:

1. **Summary Plot** - Global feature importance
2. **Bar Plot** - Mean absolute SHAP values
3. **Waterfall Plot** - Individual prediction breakdown

## 📡 API Documentation

### Endpoint: `POST /predict`

**Request:**

```json
{
  "gender": 1,
  "SeniorCitizen": 0,
  "Partner": 1,
  "Dependents": 0,
  "tenure": 24,
  "PhoneService": 1,
  "MultipleLines": 0,
  "InternetService": 1,
  "OnlineSecurity": 1,
  "OnlineBackup": 0,
  "DeviceProtection": 1,
  "TechSupport": 1,
  "StreamingTV": 0,
  "StreamingMovies": 0,
  "Contract": 1,
  "PaperlessBilling": 0,
  "PaymentMethod": 1,
  "MonthlyCharges": 75.5,
  "TotalCharges": 1500.0
}
```

**Response:**

```json
{
  "churn_prediction": "No",
  "churn_probability": 0.234
}
```

**Status Codes:**

- `200` - Success
- `422` - Validation error
- `500` - Server error

**Feature Descriptions:**

| Feature | Type | Range | Description |
|---------|------|-------|-------------|
| gender | int | 0-1 | 0=Female, 1=Male |
| tenure | int | 0-72 | Customer relationship duration (months) |
| MonthlyCharges | float | 0-200 | Monthly service charges |
| TotalCharges | float | 0-10000 | Total charges since signup |
| Contract | int | 0-2 | 0=Month-to-Month, 1=One Year, 2=Two Year |

### Interactive API Docs

Access Swagger UI: **<http://127.0.0.1:8000/docs>**

## 📊 Dashboard Guide

### Running Dashboard

```bash
streamlit run dashboard.py
```

Opens at: **<http://localhost:8501>**

### Features by Page

#### Prediction Page

- **Demographics Section**: Gender, Age, Family status
- **Services Section**: Phone, Internet, Security services
- **Billing Section**: Contract type, charges, payment method
- **Real-time Gauge**: Visual churn risk (0-100%)
- **Color Coding**: Green (safe) → Red (high risk)

#### Analytics Page

- **Key Metrics**: Accuracy, F1 Score, ROC-AUC
- **Trend Chart**: Performance over 100+ retrainings
- **Delta Indicators**: Change from first model
- **Metrics Table**: Complete history with timestamps

#### Batch Page

- **CSV Upload**: Load customer data
- **Progress Bar**: Processing feedback
- **Results Display**: Predictions + probabilities
- **CSV Export**: Download predictions
- **Statistics**: Churn rate, average probability

#### Health Page

- **API Status**: Real-time connectivity check
- **Model Age**: Days since last update
- **File Status**: Model and scaler loaded ✅/❌
- **Logs Viewer**: Last 20 lines of retrain.log

## 🔄 Auto-Retraining Pipeline

### How It Works

```
Every 24 Hours (or Trigger)
        │
        ▼
┌─────────────────────┐
│ Check if retraining │
│ is needed:          │
│ - Model age > 7d?   │
│ - Data changed?     │
└─────────────────────┘
        │
        ├─── YES ──────────────────────┐
        │                              │
        ▼                              ▼
┌──────────────────┐         ┌──────────────────┐
│ Load data        │         │ Skip this cycle  │
│ Train new model  │         │                  │
│ Evaluate metrics │         │ Log decision     │
│ Save to disk     │         └──────────────────┘
│ Log results      │
└──────────────────┘
        │
        ▼
┌──────────────────────────────────────┐
│ Update model_metrics.json            │
│ Write to retrain.log                 │
│ Alert if performance degraded        │
└──────────────────────────────────────┘
```

### Configuration

Edit `auto_retrain.py`:

```python
retrainer = AutoRetrainer(
    data_path='WA_Fn-UseC_-Telco-Customer-Churn.csv',
    model_path='churn_model.pkl',
    scaler_path='scaler.pkl',
    metrics_path='model_metrics.json',
    retrain_threshold=0.05  # 5% performance drop
)
```

### Schedule (Production)

Uncomment at bottom of `auto_retrain.py`:

```python
schedule_retrain()  # Runs daily at 02:00 AM
```

Requires: `pip install schedule`

### Monitoring

Check logs anytime:

```bash
tail -f retrain.log
```

View metrics history:

```bash
cat model_metrics.json | python -m json.tool
```

## 🔍 Model Interpretability

### SHAP Analysis

Run explanation notebook:

```bash
python shap_explain.py
```

**Generates:**

1. **summary_plot()** - Feature importance
2. **summary_plot(plot_type="bar")** - Mean absolute impact
3. **waterfall_plot()** - Individual prediction breakdown

### Interpretation Guide

- **Red**: Increases churn risk
- **Blue**: Decreases churn risk
- **Width**: Feature value magnitude
- **Position**: Impact on prediction

### Example: Explaining a Single Prediction

```python
import shap
import joblib

model = joblib.load('churn_model.pkl')
explainer = shap.Explainer(model, X_test)
shap_values = explainer(X_test)

# Show why customer #0 will/won't churn
shap.waterfall_plot(shap_values[0])
```

## 📈 Performance

### Model Metrics

| Metric | Score |
|--------|-------|
| Accuracy | 80.2% |
| Precision | 0.84 |
| Recall | 0.71 |
| F1 Score | 0.77 |
| ROC-AUC | 0.85 |

### Benchmark

Compared models trained on test set:

- Logistic Regression: 78.9% accuracy
- Random Forest: 79.5% accuracy
- **XGBoost: 80.2% accuracy** ✅

### Training Time

- Initial training: ~30 seconds
- Retraining: ~25 seconds
- Single prediction: <5ms

## 🔐 Security Considerations

- API runs on `localhost:8000` (change in production)
- Input validation on all API calls
- Model and scaler stored locally (consider encryption)
- Logs don't contain sensitive data

## 🐛 Troubleshooting

### Dashboard won't connect to API

```bash
# Check API is running
curl http://127.0.0.1:8000/docs

# Restart API
python api.py
```

### Model not found error

```bash
# Train model first
python main.py
```

### Port already in use

```bash
# Change port in api.py or use:
python api.py --port 8001
```

### Data encoding issues

```bash
# In Python scripts, use raw strings for paths:
df = pd.read_csv(r'C:\path\to\data.csv')  # Add 'r' prefix
```

## 📦 Dependencies

```text
pandas          # Data manipulation
numpy           # Numerical computing
matplotlib      # Plotting
seaborn         # Statistical visualization
scikit-learn    # ML algorithms & preprocessing
xgboost         # Gradient boosting
shap            # Model interpretability
joblib          # Model serialization
fastapi         # REST API framework
uvicorn         # ASGI server
streamlit       # Dashboard framework
requests        # HTTP client
plotly          # Interactive visualizations (NEW)
schedule        # Job scheduling (optional)

## 📚 Learn More

### Documentation

- [Streamlit Docs](https://docs.streamlit.io)
- [FastAPI Docs](https://fastapi.tiangolo.com)
- [XGBoost Docs](https://xgboost.readthedocs.io)
- [SHAP Docs](https://shap.readthedocs.io)

### Machine Learning

- [Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Feature Scaling](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Cross Validation](https://scikit-learn.org/stable/modules/cross_validation.html)

## 🎯 Future Enhancements

- [ ] PostgreSQL database for metrics history
- [ ] Docker containerization
- [ ] CI/CD pipeline (GitHub Actions)
- [ ] Model versioning system
- [ ] Advanced drift detection (Kolmogorov-Smirnov test)
- [ ] Feature engineering automation
- [ ] Hyperparameter tuning pipeline
- [ ] Multi-model ensemble
- [ ] Real-time model monitoring dashboard
- [ ] Slack/Email alerts for performance drops

## 📄 License

MIT License - Feel free to use for learning and projects!

## 👥 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## 📧 Support

For issues or questions:

1. Check the Troubleshooting section
2. Review logs in `retrain.log`
3. Check metrics in `model_metrics.json`

---

**Last Updated**: January 2026
**Version**: 2.0
**Status**: ✅ Production Ready
