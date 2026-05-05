"""
Use trained ML model for real-time scholarship fraud detection.
Integrates with the fraud detection pipeline to provide accurate predictions.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'scholarship_system.settings')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
django.setup()

from apps.fraud_detection.nlp_processor import ScholarshipExtractor
from apps.fraud_detection.pdf_extraction import preprocess_text
from apps.verification.scholarship_schema import FraudRiskAssessment, ScholarshipDetails


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "ml_models"


class ScholarshipFraudDetector:
    """Real-time fraud detection using trained ML model."""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.extractor = ScholarshipExtractor()
        self.feature_names = None
        self._load_model()
    
    def _load_model(self):
        """Load trained model and scaler."""
        model_path = MODEL_DIR / "scholarship_fraud_detector.pkl"
        scaler_path = MODEL_DIR / "feature_scaler.pkl"
        
        if not model_path.exists():
            print("⚠ Trained model not found. Using rule-based detection.")
            return False
        
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            
            # Load feature names from metadata
            import json
            metadata_path = MODEL_DIR / "model_metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    self.feature_names = metadata.get('features', [])
            
            print("✓ Loaded trained ML model for fraud detection")
            return True
        except Exception as e:
            print(f"⚠ Could not load model: {e}")
            return False
    
    def detect_fraud(self, text, extracted_details):
        """
        Detect fraud using trained ML model combined with rule-based assessment.
        
        Args:
            text: Raw scholarship text
            extracted_details: Extracted scholarship details dictionary
            
        Returns:
            Fraud risk assessment with score and recommendations
        """
        
        # First, get rule-based assessment
        details = ScholarshipDetails(**extracted_details)
        rule_based = FraudRiskAssessment.calculate_fraud_risk(details, text)
        
        # If model is available, enhance with ML prediction
        if self.model and self.scaler and self.feature_names:
            try:
                ml_score = self._get_ml_fraud_score(text, extracted_details)
                
                # Combine: 60% rule-based, 40% ML
                combined_score = (rule_based['fraud_risk_score'] * 0.6) + (ml_score * 0.4)
                
                return {
                    'fraud_risk_score': round(combined_score, 4),
                    'risk_level': self._classify_risk(combined_score),
                    'confidence': round((rule_based.get('confidence', 0.5) + 0.8) / 2, 2),  # Higher confidence with ML
                    'detection_method': 'Hybrid (Rule-Based + ML)',
                    'ml_score': round(ml_score, 4),
                    'rule_based_score': round(rule_based['fraud_risk_score'], 4),
                    **{k: v for k, v in rule_based.items() if k != 'fraud_risk_score'}
                }
            except Exception as e:
                print(f"⚠ ML detection error: {e}. Falling back to rule-based.")
        
        # Fallback to rule-based only
        rule_based['detection_method'] = 'Rule-Based Only'
        return rule_based
    
    def _get_ml_fraud_score(self, text, extracted_details):
        """
        Get fraud score from trained ML model.
        Returns probability of being fraudulent (0.0 to 1.0).
        """
        
        # Extract features (same as training)
        features = self._extract_ml_features(text, extracted_details)
        
        # Create feature vector in correct order
        feature_vector = []
        for feature_name in self.feature_names:
            if feature_name in features:
                feature_vector.append(features[feature_name])
            else:
                feature_vector.append(0)
        
        # Scale and predict
        X = np.array([feature_vector])
        X_scaled = self.scaler.transform(X)
        
        # Get probability of being fraudulent (class 0)
        prediction_proba = self.model.predict_proba(X_scaled)[0]
        fraud_probability = prediction_proba[0]  # Probability of being fraudulent
        
        return fraud_probability
    
    def _extract_ml_features(self, text, extracted_details):
        """Extract features for ML model."""
        cleaned_text = preprocess_text(text)
        
        features = {
            # Text features
            'text_length': len(cleaned_text),
            'text_word_count': len(cleaned_text.split()),
            'avg_word_length': np.mean([len(w) for w in cleaned_text.split()]) if cleaned_text.split() else 0,
            'text_authenticity': extracted_details.get('extraction_confidence', 0.5),
            
            # Organization features
            'org_legitimacy': 0.5,  # Placeholder
            'organization_length': len(extracted_details.get('organization', '')),
            'has_official_email': 1 if extracted_details.get('contact_email') else 0,
            'has_website': 1 if extracted_details.get('contact_website') else 0,
            
            # Award amount features
            'award_reasonableness': 0.5,  # Placeholder
            'award_amount_numeric': self._parse_amount(extracted_details.get('award_amount', '')),
            
            # Deadline features
            'has_deadline': 1 if extracted_details.get('deadline') else 0,
            'urgent_language': 1 if any(word in text.upper() for word in ['URGENT', 'IMMEDIATELY', 'LIMITED', 'NOW']) else 0,
            
            # Requirements features
            'has_gpa_requirement': 1 if extracted_details.get('minimum_grade') else 0,
            'has_eligibility': 1 if extracted_details.get('eligibility_criteria') else 0,
            'has_field_of_study': 1 if extracted_details.get('fields_of_study') else 0,
            
            # Completeness
            'completeness': extracted_details.get('extraction_confidence', 0.5),
            'filled_fields': sum(1 for v in extracted_details.values() if v),
            
            # Spam indicators
            'exclamation_count': text.count('!'),
            'all_caps_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
            'suspicious_offer': 1 if self._parse_amount(extracted_details.get('award_amount', '')) > 1000000 else 0,
        }
        
        return features
    
    def _parse_amount(self, amount_str):
        """Parse award amount to numeric value."""
        try:
            if not amount_str or str(amount_str).lower() in ['none', 'nan']:
                return 0
            cleaned = str(amount_str).replace('$', '').replace(',', '').replace('€', '').strip()
            return float(cleaned)
        except:
            return 0
    
    def _classify_risk(self, score):
        """Classify risk level based on score."""
        if score < 0.3:
            return 'LOW'
        elif score < 0.6:
            return 'MEDIUM'
        else:
            return 'HIGH'


# Global detector instance
_detector = None


def get_fraud_detector():
    """Get or create fraud detector instance."""
    global _detector
    if _detector is None:
        _detector = ScholarshipFraudDetector()
    return _detector


def detect_scholarship_fraud(text, extracted_details):
    """
    Convenience function for fraud detection.
    
    Args:
        text: Scholarship text content
        extracted_details: Extracted scholarship details
        
    Returns:
        Fraud assessment dictionary
    """
    detector = get_fraud_detector()
    return detector.detect_fraud(text, extracted_details)


if __name__ == '__main__':
    # Test the detector
    print("Testing trained ML fraud detector...")
    
    detector = ScholarshipFraudDetector()
    
    # Test with genuine scholarship
    genuine_details = {
        'scholarship_name': 'Fulbright Scholarship',
        'organization': 'U.S. Department of State',
        'award_amount': '50000',
        'currency': 'USD',
        'deadline': 'October 2024',
        'eligibility_criteria': ['Bachelor degree required', 'Leadership potential'],
        'fields_of_study': [],
        'minimum_grade': '3.5',
        'essay_required': True,
        'contact_email': 'fulbright@state.gov',
        'contact_website': 'https://fulbright.state.gov',
        'extraction_confidence': 0.9
    }
    
    genuine_text = "The Fulbright Program is a premier international educational exchange program sponsored by the U.S. Department of State."
    
    print("\nTesting Genuine Scholarship:")
    result = detector.detect_fraud(genuine_text, genuine_details)
    print(f"  Fraud Risk: {result['fraud_risk_score']}")
    print(f"  Risk Level: {result['risk_level']}")
    print(f"  Detection: {result['detection_method']}")
    
    # Test with fraudulent scholarship
    fake_details = {
        'scholarship_name': 'SECRET MILLION DOLLAR SCHOLARSHIP',
        'organization': 'Unknown',
        'award_amount': '1000000',
        'currency': 'USD',
        'deadline': 'APPLY NOW - LIMITED SPOTS',
        'eligibility_criteria': [],
        'fields_of_study': [],
        'minimum_grade': None,
        'essay_required': False,
        'contact_email': None,
        'contact_website': None,
        'extraction_confidence': 0.2
    }
    
    fake_text = "YOU HAVE BEEN SELECTED!!! Send $500 processing fee and receive $1,000,000 scholarship!!! APPLY NOW!!!"
    
    print("\nTesting Fake Scholarship:")
    result = detector.detect_fraud(fake_text, fake_details)
    print(f"  Fraud Risk: {result['fraud_risk_score']}")
    print(f"  Risk Level: {result['risk_level']}")
    print(f"  Detection: {result['detection_method']}")
    
    print("\n✓ Detector test complete")
