"""
Ensemble machine learning model for scholarship fraud detection.
Combines Random Forest, XGBoost, LightGBM, and CatBoost for better accuracy.
"""
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, Tuple, List, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

logger = logging.getLogger(__name__)


class EnsembleFraudDetector:
    """
    Ensemble model combining multiple algorithms for fraud detection.
    """
    
    def __init__(self, model_dir: Path = None):
        """
        Initialize ensemble detector.
        
        Args:
            model_dir: Directory to save/load models
        """
        self.model_dir = Path(model_dir) if model_dir else Path(__file__).parent.parent.parent / "ml_models"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.ensemble_model = None
        self.scaler = None
        self.feature_names = None
        self.class_labels = ["genuine", "suspicious", "fake"]
        self.metrics = {}
    
    def build_ensemble(self, X_train: np.ndarray, y_train: np.ndarray) -> VotingClassifier:
        """
        Build ensemble model with multiple algorithms.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Fitted VotingClassifier
        """
        estimators = []
        
        # Random Forest - baseline
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        estimators.append(('rf', rf))
        logger.info("Added RandomForest to ensemble")
        
        # XGBoost
        if XGBOOST_AVAILABLE:
            xgb_model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                scale_pos_weight=1,
                n_jobs=-1
            )
            estimators.append(('xgb', xgb_model))
            logger.info("Added XGBoost to ensemble")
        
        # LightGBM
        if LIGHTGBM_AVAILABLE:
            lgb_model = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
            estimators.append(('lgb', lgb_model))
            logger.info("Added LightGBM to ensemble")
        
        # CatBoost
        if CATBOOST_AVAILABLE:
            cb_model = CatBoostClassifier(
                iterations=200,
                depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bylevel=0.8,
                random_state=42,
                verbose=0,
                thread_count=-1
            )
            estimators.append(('cb', cb_model))
            logger.info("Added CatBoost to ensemble")
        
        # Create voting classifier with soft voting for probabilities
        voting_clf = VotingClassifier(
            estimators=estimators,
            voting='soft',  # Use probability averaging
            n_jobs=-1
        )
        
        # Fit the ensemble
        logger.info(f"Training ensemble with {len(estimators)} estimators...")
        voting_clf.fit(X_train, y_train)
        
        self.ensemble_model = voting_clf
        return voting_clf
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate model performance.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary with metrics
        """
        if self.ensemble_model is None:
            raise ValueError("Model not trained. Call build_ensemble first.")
        
        # Predictions
        y_pred = self.ensemble_model.predict(X_test)
        y_pred_proba = self.ensemble_model.predict_proba(X_test)
        
        # Metrics
        metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
            'f1': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
        }
        
        # Per-class metrics
        for i, label in enumerate(self.class_labels):
            try:
                metrics[f'{label}_auc'] = float(roc_auc_score(
                    y_test == i,
                    y_pred_proba[:, i]
                ))
            except:
                metrics[f'{label}_auc'] = 0.0
        
        self.metrics = metrics
        return metrics
    
    def save(self, filepath: Path = None):
        """
        Save trained model to disk.
        
        Args:
            filepath: Path to save model
        """
        if self.ensemble_model is None:
            raise ValueError("No model to save. Train first.")
        
        filepath = Path(filepath) if filepath else self.model_dir / "ensemble_fraud_detector.pkl"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'ensemble_model': self.ensemble_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'class_labels': self.class_labels,
            'metrics': self.metrics,
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
        return filepath
    
    def load(self, filepath: Path = None):
        """
        Load trained model from disk.
        
        Args:
            filepath: Path to load model from
        """
        filepath = Path(filepath) if filepath else self.model_dir / "ensemble_fraud_detector.pkl"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model not found at {filepath}")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.ensemble_model = model_data['ensemble_model']
        self.scaler = model_data.get('scaler')
        self.feature_names = model_data.get('feature_names')
        self.class_labels = model_data.get('class_labels', ["genuine", "suspicious", "fake"])
        self.metrics = model_data.get('metrics', {})
        
        logger.info(f"Model loaded from {filepath}")
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Make predictions.
        
        Args:
            X: Feature array
            
        Returns:
            Tuple of (predictions, probabilities, fraud_scores)
        """
        if self.ensemble_model is None:
            raise ValueError("Model not trained. Load or train first.")
        
        predictions = self.ensemble_model.predict(X)
        probabilities = self.ensemble_model.predict_proba(X)
        
        # Fraud score: probability of fake + 0.5 * probability of suspicious
        fraud_scores = probabilities[:, 2] + 0.5 * probabilities[:, 1]
        
        return predictions, probabilities, fraud_scores
    
    def predict_single(self, X_single: np.ndarray) -> Dict[str, Any]:
        """
        Make prediction for single sample.
        
        Args:
            X_single: Single feature array
            
        Returns:
            Dictionary with prediction details
        """
        predictions, probabilities, fraud_scores = self.predict(X_single.reshape(1, -1))
        
        prediction = predictions[0]
        proba = probabilities[0]
        fraud_score = fraud_scores[0]
        
        return {
            'prediction': self.class_labels[prediction],
            'fraud_score': float(fraud_score),
            'probabilities': {
                self.class_labels[i]: float(proba[i])
                for i in range(len(self.class_labels))
            },
            'confidence': float(np.max(proba)),
        }
    
    def feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from ensemble.
        
        Returns:
            Dictionary of feature names to importance scores
        """
        if self.ensemble_model is None:
            return {}
        
        importances = {}
        
        # Get importance from Random Forest
        for estimator_name, estimator in self.ensemble_model.named_estimators_.items():
            if hasattr(estimator, 'feature_importances_'):
                importance_dict = dict(zip(
                    self.feature_names or range(len(estimator.feature_importances_)),
                    estimator.feature_importances_
                ))
                importances[estimator_name] = importance_dict
        
        # Average importance across models
        if importances:
            all_features = set()
            for imp_dict in importances.values():
                all_features.update(imp_dict.keys())
            
            avg_importance = {}
            for feature in all_features:
                avg_importance[feature] = np.mean([
                    importances.get(model, {}).get(feature, 0)
                    for model in importances.keys()
                ])
            
            return dict(sorted(avg_importance.items(), key=lambda x: x[1], reverse=True))
        
        return {}
    
    def get_metrics_summary(self) -> str:
        """Get formatted metrics summary."""
        if not self.metrics:
            return "No metrics available. Evaluate model first."
        
        summary = f"""
========== ENSEMBLE MODEL METRICS ==========
Accuracy:  {self.metrics.get('accuracy', 0):.4f}
Precision: {self.metrics.get('precision', 0):.4f}
Recall:    {self.metrics.get('recall', 0):.4f}
F1-Score:  {self.metrics.get('f1', 0):.4f}

Per-Class AUC:
- Genuine:    {self.metrics.get('genuine_auc', 0):.4f}
- Suspicious: {self.metrics.get('suspicious_auc', 0):.4f}
- Fake:       {self.metrics.get('fake_auc', 0):.4f}

Confusion Matrix:
{np.array(self.metrics.get('confusion_matrix', [])).tolist()}
==========================================
"""
        return summary


def train_ensemble_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray = None,
    y_test: np.ndarray = None,
    model_dir: Path = None
) -> Tuple[EnsembleFraudDetector, Dict[str, Any]]:
    """
    Train ensemble model and return detector and metrics.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features (optional)
        y_test: Test labels (optional)
        model_dir: Directory to save model
        
    Returns:
        Tuple of (detector, metrics)
    """
    detector = EnsembleFraudDetector(model_dir=model_dir)
    
    # Build and train
    detector.build_ensemble(X_train, y_train)
    
    # Evaluate if test data provided
    if X_test is not None and y_test is not None:
        metrics = detector.evaluate(X_test, y_test)
    else:
        # Evaluate on training data as fallback
        metrics = detector.evaluate(X_train, y_train)
    
    # Save model
    detector.save()
    
    logger.info(f"Ensemble model training complete")
    logger.info(f"Accuracy: {metrics.get('accuracy', 0):.4f}")
    logger.info(f"F1-Score: {metrics.get('f1', 0):.4f}")
    
    return detector, metrics
