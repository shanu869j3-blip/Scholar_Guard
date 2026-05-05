"""
Improved training pipeline for scholarship fraud detection.
Uses real data, ensemble models, and comprehensive evaluation.
"""
import logging
import json
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_curve, auc

from apps.fraud_detection.ensemble_model import EnsembleFraudDetector, train_ensemble_model
from apps.fraud_detection.download_scholarships import download_and_prepare_scholarship_data
from apps.fraud_detection.nlp_processor import extract_scholarship_details
from apps.fraud_detection.pdf_extraction import preprocess_text

logger = logging.getLogger(__name__)


class ScholarshipFraudTrainingPipeline:
    """
    Complete training pipeline for scholarship fraud detection.
    """
    
    def __init__(self, data_dir: Optional[Path] = None, model_dir: Optional[Path] = None):
        """
        Initialize pipeline.
        
        Args:
            data_dir: Directory for training data
            model_dir: Directory for models
        """
        if data_dir is None:
            data_dir = Path(__file__).parent.parent.parent / 'data'
        if model_dir is None:
            model_dir = Path(__file__).parent.parent.parent / 'ml_models'
        
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.feature_names = None
        self.detector = None
    
    def prepare_training_data(
        self,
        scholarship_df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare training data from scholarship DataFrame.
        
        Args:
            scholarship_df: DataFrame with scholarship data
            test_size: Proportion for test set
            random_state: Random state for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info(f"Preparing training data from {len(scholarship_df)} scholarships")
        
        # Feature engineering
        features = []
        labels = []
        
        for idx, row in scholarship_df.iterrows():
            try:
                # Extract features from scholarship text
                text = str(row.get('description', '')) + ' ' + str(row.get('title', ''))
                text = preprocess_text(text)
                
                # NLP feature extraction
                nlp_features = self._extract_nlp_features(text)
                
                # Basic features
                basic_features = self._extract_basic_features(row)
                
                # Combine features
                all_features = {**basic_features, **nlp_features}
                features.append(all_features)
                labels.append(row.get('label', 'genuine'))
            
            except Exception as e:
                logger.warning(f"Error processing row {idx}: {e}")
                continue
        
        # Convert to DataFrame
        features_df = pd.DataFrame(features)
        self.feature_names = features_df.columns.tolist()
        
        # Handle missing values
        features_df = features_df.fillna(0)
        
        X = features_df.values.astype(float)
        y = self.label_encoder.fit_transform(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
        
        # Scale features
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Test set: {len(X_test)} samples")
        logger.info(f"Features: {len(self.feature_names)}")
        logger.info(f"Label distribution (train): {np.bincount(y_train)}")
        
        return X_train, X_test, y_train, y_test
    
    def _extract_basic_features(self, row: dict) -> dict:
        """Extract basic features from scholarship row."""
        features = {}
        
        # Text length features
        text = str(row.get('description', '')) + ' ' + str(row.get('title', ''))
        features['text_length'] = len(text)
        features['title_length'] = len(str(row.get('title', '')))
        features['word_count'] = len(text.split())
        
        # Amount features
        funds_str = str(row.get('funds', 'Unknown')).lower()
        features['has_amount'] = 1 if any(c.isdigit() for c in funds_str) else 0
        features['amount_mentions'] = funds_str.count('$') + funds_str.count('₹')
        
        # Location features
        location = str(row.get('location', 'Unknown')).lower()
        features['is_international'] = 1 if location == 'international' else 0
        features['location_unknown'] = 1 if location == 'unknown' else 0
        
        # URL features
        url = str(row.get('url', ''))
        features['has_secure_url'] = 1 if url.startswith('https') else 0
        features['is_suspicious_domain'] = 1 if any(
            x in url for x in ['.biz', '.tk', '.ml', 'scam', 'fraud']
        ) else 0
        
        # Content features
        description = str(row.get('description', '')).lower()
        suspicious_words = ['free', 'guaranteed', 'easy', 'urgent', 'limited time', 'click here']
        features['suspicious_word_count'] = sum(1 for word in suspicious_words if word in description)
        
        return features
    
    def _extract_nlp_features(self, text: str) -> dict:
        """Extract NLP features using the scholarship extractor."""
        features = {}
        
        try:
            # Extract scholarship details using NLP
            details = extract_scholarship_details(text)
            
            # NLP-based features
            features['has_scholarship_name'] = 1 if details.get('scholarship_name') else 0
            features['has_organization'] = 1 if details.get('organization') else 0
            features['has_amount'] = 1 if details.get('award_amount') else 0
            features['has_deadline'] = 1 if details.get('deadline') else 0
            features['has_email'] = 1 if details.get('contact_email') else 0
            features['has_website'] = 1 if details.get('website') else 0
            
            features['num_eligibility_criteria'] = len(details.get('eligibility_criteria', []))
            features['num_fields_of_study'] = len(details.get('fields_of_study', []))
            features['num_submission_requirements'] = len(details.get('submission_requirements', []))
            
            # Quality scores
            features['text_quality_score'] = details.get('text_quality_score', 0.0)
            features['language_quality_score'] = details.get('language_quality_score', 0.0)
            features['field_completion_score'] = details.get('field_completion_score', 0.0)
            
            # Essay requirement
            features['essay_required'] = 1 if details.get('essay_required') else 0
            
        except Exception as e:
            logger.warning(f"NLP extraction error: {e}")
            # Return zero features if extraction fails
            features = {k: 0.0 for k in [
                'has_scholarship_name', 'has_organization', 'has_amount', 'has_deadline',
                'has_email', 'has_website', 'num_eligibility_criteria', 'num_fields_of_study',
                'num_submission_requirements', 'text_quality_score', 'language_quality_score',
                'field_completion_score', 'essay_required'
            ]}
        
        return features
    
    def train(
        self,
        scholarship_df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict:
        """
        Train the complete pipeline.
        
        Args:
            scholarship_df: DataFrame with scholarship data and labels
            test_size: Test set proportion
            random_state: Random state
            
        Returns:
            Dictionary with training results
        """
        logger.info("=" * 60)
        logger.info("STARTING SCHOLARSHIP FRAUD DETECTION TRAINING")
        logger.info("=" * 60)
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_training_data(
            scholarship_df,
            test_size=test_size,
            random_state=random_state
        )
        
        # Train ensemble model
        logger.info("\nTraining ensemble model...")
        self.detector, metrics = train_ensemble_model(
            X_train, y_train,
            X_test, y_test,
            model_dir=self.model_dir
        )
        
        # Additional evaluation
        logger.info("\nPerforming cross-validation...")
        cv_scores = cross_val_score(
            self.detector.ensemble_model,
            X_train, y_train,
            cv=5,
            scoring='f1_weighted'
        )
        metrics['cv_scores'] = cv_scores.tolist()
        metrics['cv_mean'] = float(cv_scores.mean())
        metrics['cv_std'] = float(cv_scores.std())
        
        # Feature importance
        logger.info("\nExtracting feature importance...")
        feature_importance = self.detector.feature_importance()
        metrics['feature_importance'] = feature_importance
        
        # Save metrics
        metrics_path = self.model_dir / 'training_metrics.json'
        with open(metrics_path, 'w') as f:
            # Convert non-serializable objects
            metrics_serializable = {}
            for k, v in metrics.items():
                if isinstance(v, (np.ndarray, list)):
                    metrics_serializable[k] = str(v) if isinstance(v, np.ndarray) else v
                else:
                    try:
                        json.dumps(v)
                        metrics_serializable[k] = v
                    except:
                        metrics_serializable[k] = str(v)
            
            json.dump(metrics_serializable, f, indent=2)
        
        logger.info(f"\nMetrics saved to {metrics_path}")
        
        # Print summary
        logger.info("\n" + self.detector.get_metrics_summary())
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)
        
        return metrics
    
    def predict(self, scholarship_dict: dict) -> dict:
        """
        Make prediction for a single scholarship.
        
        Args:
            scholarship_dict: Dictionary with scholarship details
            
        Returns:
            Dictionary with prediction and confidence
        """
        if self.detector is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Extract features
        text = str(scholarship_dict.get('description', '')) + ' ' + str(scholarship_dict.get('title', ''))
        text = preprocess_text(text)
        
        basic_features = self._extract_basic_features(scholarship_dict)
        nlp_features = self._extract_nlp_features(text)
        all_features = {**basic_features, **nlp_features}
        
        # Create feature array in same order as training
        X = np.array([all_features[name] for name in self.feature_names]).reshape(1, -1)
        X = self.scaler.transform(X)
        
        # Predict
        prediction_dict = self.detector.predict_single(X)
        
        return prediction_dict


def train_fraud_detection_model(
    use_kaggle: bool = False,
    output_metrics_file: Optional[Path] = None
) -> ScholarshipFraudTrainingPipeline:
    """
    End-to-end training of fraud detection model.
    
    Args:
        use_kaggle: Try to download from Kaggle
        output_metrics_file: Path to save metrics
        
    Returns:
        Trained pipeline
    """
    # Download training data
    logger.info("Downloading scholarship training data...")
    scholarship_df = download_and_prepare_scholarship_data(
        use_kaggle=use_kaggle,
        output_file=Path('data/training/scholarship_training_data.csv')
    )
    
    # Create and train pipeline
    pipeline = ScholarshipFraudTrainingPipeline()
    metrics = pipeline.train(scholarship_df)
    
    # Save metrics if specified
    if output_metrics_file:
        output_metrics_file = Path(output_metrics_file)
        output_metrics_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
    
    return pipeline


if __name__ == '__main__':
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Train model
    print("Training scholarship fraud detection model...")
    pipeline = train_fraud_detection_model(
        use_kaggle=False,
        output_metrics_file=Path('ml_models/training_metrics.json')
    )
    
    print("\nModel training complete!")
    print(f"Model saved to: {pipeline.model_dir}")
