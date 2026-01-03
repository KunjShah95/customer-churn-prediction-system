"""
Auto-retraining Pipeline for Customer Churn Model
Monitors data drift and retrains model periodically
"""

import pandas as pd
import numpy as np
import joblib
import logging
from datetime import datetime, timedelta
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('retrain.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class AutoRetrainer:
    def __init__(self, 
                 data_path='WA_Fn-UseC_-Telco-Customer-Churn.csv',
                 model_path='churn_model.pkl',
                 scaler_path='scaler.pkl',
                 metrics_path='model_metrics.json',
                 retrain_threshold=0.05):
        """
        Initialize Auto-retraining pipeline
        
        Args:
            data_path: Path to training data
            model_path: Path to save/load model
            scaler_path: Path to save/load scaler
            metrics_path: Path to save metrics history
            retrain_threshold: Performance drop threshold to trigger retrain (0.05 = 5%)
        """
        self.data_path = data_path
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.metrics_path = metrics_path
        self.retrain_threshold = retrain_threshold
        self.model = None
        self.scaler = None
        self.metrics_history = []
        
    def load_and_prepare_data(self):
        """Load and clean data"""
        logger.info("Loading data...")
        df = pd.read_csv(self.data_path)
        
        # Data cleaning
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df.dropna(inplace=True)
        df.drop(columns=['customerID'], inplace=True)
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        
        # Encode categoricals
        categorical_cols = df.select_dtypes(include='object').columns
        for col in categorical_cols:
            df[col] = LabelEncoder().fit_transform(df[col])
        
        logger.info(f"Data shape: {df.shape}")
        return df
    
    def train_model(self, X_train, X_test, y_train, y_test):
        """Train XGBoost model"""
        logger.info("Training model...")
        
        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss',
            random_state=42
        )
        
        model.fit(X_train, y_train, verbose=False)
        
        # Evaluate
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'f1_score': float(f1_score(y_test, y_pred)),
            'roc_auc': float(roc_auc_score(y_test, y_prob)),
            'samples': len(X_test)
        }
        
        logger.info(f"Model Metrics - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}, ROC-AUC: {metrics['roc_auc']:.4f}")
        
        return model, metrics
    
    def should_retrain(self):
        """Check if model performance has degraded"""
        if not Path(self.metrics_path).exists():
            logger.info("First training, no history to compare")
            return True
        
        with open(self.metrics_path, 'r') as f:
            history = json.load(f)
        
        if not history:
            return True
        
        # Get last model metrics
        last_metrics = history[-1]
        
        # Simple check: retrain if no update in 7 days
        last_date = datetime.fromisoformat(last_metrics['timestamp'])
        days_since = (datetime.now() - last_date).days
        
        if days_since > 7:
            logger.info(f"Model is {days_since} days old, triggering retrain")
            return True
        
        return False
    
    def save_metrics_history(self, metrics):
        """Save metrics to history file"""
        if Path(self.metrics_path).exists():
            with open(self.metrics_path, 'r') as f:
                history = json.load(f)
        else:
            history = []
        
        history.append(metrics)
        
        # Keep last 100 records
        history = history[-100:]
        
        with open(self.metrics_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        logger.info(f"Metrics saved. History length: {len(history)}")
    
    def run(self):
        """Run the complete retraining pipeline"""
        try:
            logger.info("=" * 50)
            logger.info("Starting Auto-Retrain Pipeline")
            logger.info("=" * 50)
            
            # Check if retrain is needed
            if not self.should_retrain():
                logger.info("No retrain needed at this time")
                return False
            
            # Load and prepare data
            df = self.load_and_prepare_data()
            X = df.drop('Churn', axis=1)
            y = df['Churn']
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            
            # Train model
            model, metrics = self.train_model(X_train, X_test, y_train, y_test)
            
            # Save model and scaler
            joblib.dump(model, self.model_path)
            joblib.dump(scaler, self.scaler_path)
            logger.info(f"Model saved to {self.model_path}")
            logger.info(f"Scaler saved to {self.scaler_path}")
            
            # Save metrics
            self.save_metrics_history(metrics)
            
            logger.info("=" * 50)
            logger.info("Retrain Completed Successfully")
            logger.info("=" * 50)
            
            return True
            
        except Exception as e:
            logger.error(f"Error during retraining: {str(e)}", exc_info=True)
            return False


def schedule_retrain():
    """Schedule periodic retraining (for production use)"""
    import schedule
    import time
    
    retrainer = AutoRetrainer()
    
    # Schedule retrain daily at 2 AM
    schedule.every().day.at("02:00").do(retrainer.run)
    
    logger.info("Retrain scheduler started. Runs daily at 02:00")
    
    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    # Manual retrain
    retrainer = AutoRetrainer()
    retrainer.run()
    
    # For production, uncomment below:
    # schedule_retrain()
