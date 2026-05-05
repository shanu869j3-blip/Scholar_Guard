"""
Train a real ML model on scholarship fraud data.
Uses extracted scholarship features to classify genuine vs fraudulent scholarships.
"""

import os
import sys
import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Django setup
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'scholarship_system.settings')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
django.setup()

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

from apps.fraud_detection.nlp_processor import ScholarshipExtractor
from apps.fraud_detection.pdf_extraction import preprocess_text
from apps.verification.scholarship_schema import FraudRiskAssessment


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw_scholarships"
MODEL_DIR = BASE_DIR / "ml_models"
TRAINING_DIR = DATA_DIR / "training"

# Create directories
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_DIR.mkdir(parents=True, exist_ok=True)


class ScholarshipFraudDataset:
    """Load and process scholarship data for training."""
    
    def __init__(self):
        self.extractor = ScholarshipExtractor()
        self.data = None
        self.features = None
        self.labels = None
    
    def load_data(self):
        """Load scholarship data from CSV."""
        data_path = RAW_DIR / "scholarship_samples.csv"
        
        if not data_path.exists():
            print(f"✗ Data not found at {data_path}")
            print("  Run: python apps/fraud_detection/download_scholarship_data.py")
            return False
        
        print(f"Loading data from {data_path}...")
        self.data = pd.read_csv(data_path)
        print(f"✓ Loaded {len(self.data)} scholarships")
        
        # Check if labels exist
        if 'is_genuine' not in self.data.columns:
            print("✗ Data missing 'is_genuine' column for labels")
            return False
        
        self.labels = self.data['is_genuine'].astype(int)
        print(f"  - Genuine: {sum(self.labels == 1)}")
        print(f"  - Fraudulent: {sum(self.labels == 0)}")
        
        return True
    
    def extract_features_from_scholarships(self):
        """
        Extract features from scholarship data.
        Creates feature vectors for ML model.
        """
        print("\nExtracting features from scholarships...")
        
        features_list = []
        
        for idx, row in self.data.iterrows():
            try:
                # Combine relevant scholarship fields into text
                combined_text = f"""
                    {row.get('name', '')}
                    {row.get('organization', '')}
                    {row.get('description', '')}
                    {row.get('contact', '')}
                    {row.get('eligibility', '')}
                """.strip()
                
                # Extract features
                features = self._extract_scholarship_features(combined_text, row)
                features_list.append(features)
                
                if (idx + 1) % 5 == 0:
                    print(f"  Processed {idx + 1}/{len(self.data)} scholarships...")
            
            except Exception as e:
                print(f"  Warning: Error processing row {idx}: {e}")
                # Add zero features on error
                features_list.append(self._get_zero_features())
        
        # Convert to DataFrame
        self.features = pd.DataFrame(features_list)
        print(f"✓ Extracted features: {self.features.shape}")
        return True
    
    def _extract_scholarship_features(self, text, row):
        """Extract numerical features from scholarship data."""
        
        # Preprocess text
        cleaned_text = preprocess_text(text)
        
        # NLP extraction
        extracted = self.extractor.extract(cleaned_text)
        
        # Fraud risk assessment
        from apps.verification.scholarship_schema import ScholarshipDetails
        details = ScholarshipDetails(**extracted)
        assessment = FraudRiskAssessment.calculate_fraud_risk(details, cleaned_text)
        
        # Build feature vector
        features = {
            # Text features
            'text_length': len(cleaned_text),
            'text_word_count': len(cleaned_text.split()),
            'avg_word_length': np.mean([len(w) for w in cleaned_text.split()]) if cleaned_text.split() else 0,
            'text_authenticity': assessment.get('text_authenticity_score', 0.5),
            
            # Organization features
            'org_legitimacy': assessment.get('organization_legitimacy_score', 0.5),
            'organization_length': len(row.get('organization', '')),
            'has_official_email': 1 if '@' in row.get('email', '') and extracted.get('contact_email') else 0,
            'has_website': 1 if extracted.get('contact_website') else 0,
            
            # Award amount features
            'award_reasonableness': assessment.get('award_amount_reasonableness', 0.5),
            'award_amount_numeric': self._parse_amount(row.get('award_amount', '')),
            
            # Deadline features
            'has_deadline': 1 if row.get('deadline') and 'URGENT' not in row.get('deadline', '').upper() else 0,
            'urgent_language': 1 if any(word in text.upper() for word in ['URGENT', 'IMMEDIATELY', 'LIMITED', 'NOW']) else 0,
            
            # Requirements features
            'has_gpa_requirement': 1 if row.get('gpa_requirement') and 'not required' not in str(row.get('gpa_requirement', '')).lower() else 0,
            'has_eligibility': 1 if row.get('eligibility') and len(row.get('eligibility', '')) > 10 else 0,
            'has_field_of_study': 1 if row.get('field_of_study') and row.get('field_of_study') != 'Any Field' else 0,
            
            # Completeness
            'completeness': assessment.get('completeness_score', 0.5),
            'filled_fields': sum(1 for v in row.values if v and str(v).strip()),
            
            # Spam/suspicious indicators
            'exclamation_count': text.count('!'),
            'all_caps_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
            'suspicious_offer': 1 if self._has_suspicious_offer(row.get('award_amount', '')) else 0,
        }
        
        return features
    
    def _parse_amount(self, amount_str):
        """Parse award amount to numeric value."""
        try:
            if not amount_str or str(amount_str).lower() in ['none', 'nan']:
                return 0
            # Remove currency symbols and commas
            cleaned = str(amount_str).replace('$', '').replace(',', '').replace('€', '').strip()
            return float(cleaned)
        except:
            return 0
    
    def _has_suspicious_offer(self, amount_str):
        """Check if award amount is suspiciously high."""
        try:
            amount = self._parse_amount(amount_str)
            # Suspicious if very high (> 1 million) or no amount
            return amount > 1000000 or amount == 0
        except:
            return False
    
    def _get_zero_features(self):
        """Return zero vector for error cases."""
        return {
            'text_length': 0, 'text_word_count': 0, 'avg_word_length': 0,
            'text_authenticity': 0.5, 'org_legitimacy': 0.5, 'organization_length': 0,
            'has_official_email': 0, 'has_website': 0, 'award_reasonableness': 0.5,
            'award_amount_numeric': 0, 'has_deadline': 0, 'urgent_language': 0,
            'has_gpa_requirement': 0, 'has_eligibility': 0, 'has_field_of_study': 0,
            'completeness': 0.5, 'filled_fields': 0, 'exclamation_count': 0,
            'all_caps_ratio': 0, 'suspicious_offer': 0,
        }


def train_model(features, labels):
    """Train fraud detection model."""
    print("\n" + "=" * 70)
    print("Training Fraud Detection Models")
    print("=" * 70)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5),
    }
    
    results = {}
    best_model = None
    best_score = 0
    best_name = None
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Evaluate
        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc = accuracy_score(y_test, y_pred_test)
        precision = precision_score(y_test, y_pred_test)
        recall = recall_score(y_test, y_pred_test)
        f1 = f1_score(y_test, y_pred_test)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = {
            'model': model,
            'scaler': scaler,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'y_pred': y_pred_test,
            'y_pred_proba': y_pred_proba,
            'cm': confusion_matrix(y_test, y_pred_test),
            'report': classification_report(y_test, y_pred_test),
        }
        
        print(f"  Train Accuracy: {train_acc:.4f}")
        print(f"  Test Accuracy: {test_acc:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  AUC-ROC: {auc:.4f}")
        
        # Track best model
        if f1 > best_score:
            best_score = f1
            best_model = model
            best_name = name
    
    print("\n" + "=" * 70)
    print(f"✓ Best Model: {best_name} (F1-Score: {best_score:.4f})")
    print("=" * 70)
    
    return best_model, scaler, results, X_test, y_test


def save_model(model, scaler, feature_names):
    """Save trained model and scaler."""
    print("\nSaving trained model...")
    
    model_path = MODEL_DIR / "scholarship_fraud_detector.pkl"
    scaler_path = MODEL_DIR / "feature_scaler.pkl"
    metadata_path = MODEL_DIR / "model_metadata.json"
    
    # Save model
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Model saved: {model_path}")
    
    # Save scaler
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"✓ Scaler saved: {scaler_path}")
    
    # Save metadata
    metadata = {
        'model_type': str(type(model).__name__),
        'features': feature_names,
        'feature_count': len(feature_names),
        'trained_date': datetime.now().isoformat(),
        'description': 'Trained on real scholarship data with genuine and fraudulent examples'
    }
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved: {metadata_path}")


def plot_results(results, y_test):
    """Create visualization of model results."""
    print("\nGenerating evaluation plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Scholarship Fraud Detection Model Evaluation', fontsize=16, fontweight='bold')
    
    for idx, (name, result) in enumerate(results.items()):
        if idx >= 2:
            break
        
        # Confusion Matrix
        ax = axes[idx, 0]
        sns.heatmap(result['cm'], annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'{name} - Confusion Matrix')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
        # ROC Curve
        ax = axes[idx, 1]
        fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
        ax.plot(fpr, tpr, label=f"AUC = {result['auc']:.3f}")
        ax.plot([0, 1], [0, 1], 'k--', label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{name} - ROC Curve')
        ax.legend()
    
    plt.tight_layout()
    plot_path = MODEL_DIR / "model_evaluation.png"
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    print(f"✓ Plots saved: {plot_path}")
    plt.close()


def main():
    """Train real fraud detection model."""
    print("\n" + "=" * 70)
    print("Training ML Model on Real Scholarship Data")
    print("=" * 70)
    
    # Load and process data
    dataset = ScholarshipFraudDataset()
    
    if not dataset.load_data():
        print("\n✗ Failed to load data")
        return False
    
    if not dataset.extract_features_from_scholarships():
        print("\n✗ Failed to extract features")
        return False
    
    # Train models
    best_model, scaler, results, X_test, y_test = train_model(
        dataset.features,
        dataset.labels
    )
    
    # Save model
    save_model(best_model, scaler, dataset.features.columns.tolist())
    
    # Generate plots
    plot_results(results, y_test)
    
    # Print results
    print("\n" + "=" * 70)
    print("✓ Training Complete!")
    print("=" * 70)
    print(f"\nModel saved to: {MODEL_DIR}")
    print(f"Files created:")
    print(f"  - scholarship_fraud_detector.pkl (trained model)")
    print(f"  - feature_scaler.pkl (feature scaler)")
    print(f"  - model_metadata.json (model info)")
    print(f"  - model_evaluation.png (performance charts)")
    
    print(f"\nThe system is now using the trained ML model for fraud detection.")
    print(f"To test: Upload scholarship PDFs through the web interface")
    
    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
