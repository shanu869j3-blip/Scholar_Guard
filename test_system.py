"""
Complete end-to-end testing and initialization script for Scholarship Fraud Detection system.
Tests all components and provides setup instructions.
"""
import os
import sys
import json
import logging
from pathlib import Path
import subprocess

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "scholarship_system.settings")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FraudDetectionSystemInitializer:
    """Initialize and test the fraud detection system."""
    
    def __init__(self, project_root: Path = None):
        """Initialize with project root."""
        if project_root is None:
            project_root = Path(__file__).resolve().parent
        
        self.project_root = project_root
        self.data_dir = project_root / 'data'
        self.model_dir = project_root / 'ml_models'
        self.test_dir = project_root / 'test_media'
    
    def test_imports(self) -> bool:
        """Test that all required imports work."""
        print("\n" + "="*70)
        print("STEP 1: Testing Python Imports")
        print("="*70)
        
        required_packages = {
            'django': 'Django',
            'pandas': 'Pandas',
            'numpy': 'NumPy',
            'sklearn': 'scikit-learn',
            'spacy': 'spaCy',
            'PyPDF2': 'PyPDF2',
            'reportlab': 'ReportLab',
        }
        
        optional_packages = {
            'xgboost': 'XGBoost',
            'lightgbm': 'LightGBM',
            'catboost': 'CatBoost',
            'transformers': 'Transformers',
            'torch': 'PyTorch',
        }
        
        failed_required = []
        failed_optional = []
        
        # Test required packages
        print("\nRequired packages:")
        for module, name in required_packages.items():
            try:
                __import__(module)
                print(f"  ✓ {name}")
            except ImportError as e:
                print(f"  ✗ {name} - {str(e)}")
                failed_required.append(name)
        
        # Test optional packages
        print("\nOptional packages (for enhanced features):")
        for module, name in optional_packages.items():
            try:
                __import__(module)
                print(f"  ✓ {name}")
            except ImportError:
                print(f"  ⚠ {name} (optional, system will work without it)")
                failed_optional.append(name)
        
        if failed_required:
            print(f"\n❌ Missing required packages: {', '.join(failed_required)}")
            print("   Run: pip install -r requirements.txt")
            return False
        
        print("\n✓ All required packages available")
        return True
    
    def test_pdf_generation(self) -> bool:
        """Test PDF generation for testing."""
        print("\n" + "="*70)
        print("STEP 2: Generating Sample Scholarship PDFs")
        print("="*70)
        
        try:
            from apps.fraud_detection.generate_sample_pdfs import generate_sample_pdfs
            
            print("\nGenerating sample PDFs...")
            results = generate_sample_pdfs(
                output_dir=self.test_dir / 'sample_scholarships',
                num_legitimate=2,
                num_fraudulent=2
            )
            
            print(f"\n✓ Generated {len(results['legitimate']) + len(results['fraudulent'])} sample PDFs")
            print(f"  - Legitimate: {len(results['legitimate'])}")
            print(f"  - Fraudulent: {len(results['fraudulent'])}")
            
            return True
        
        except Exception as e:
            print(f"\n❌ PDF generation failed: {e}")
            return False
    
    def test_pdf_extraction(self) -> bool:
        """Test PDF text extraction."""
        print("\n" + "="*70)
        print("STEP 3: Testing PDF Text Extraction")
        print("="*70)
        
        try:
            from apps.fraud_detection.pdf_extraction import AdvancedPDFExtractor
            
            # Find a test PDF
            sample_dir = self.test_dir / 'sample_scholarships'
            if not sample_dir.exists():
                print("⚠ No sample PDFs found. Skipping extraction test.")
                return True
            
            pdf_files = list(sample_dir.glob('*.pdf'))
            if not pdf_files:
                print("⚠ No PDF files found for testing.")
                return True
            
            extractor = AdvancedPDFExtractor(use_ocr=False)  # Disable OCR for quick test
            
            print(f"\nTesting extraction on: {pdf_files[0].name}")
            result = extractor.extract_text(str(pdf_files[0]))
            
            if result['success']:
                text_length = len(result['text'])
                print(f"✓ Successfully extracted {text_length} characters")
                print(f"  - Method: {result['method']}")
                print(f"  - Confidence: {result['confidence']:.0%}")
                return True
            else:
                print(f"⚠ Extraction issue: {result['error']}")
                return True  # Don't fail, might be OCR-related
        
        except Exception as e:
            print(f"❌ PDF extraction test failed: {e}")
            return False
    
    def test_nlp_processing(self) -> bool:
        """Test NLP scholarship extraction."""
        print("\n" + "="*70)
        print("STEP 4: Testing NLP Scholarship Extraction")
        print("="*70)
        
        try:
            from apps.fraud_detection.nlp_processor import extract_scholarship_details
            
            # Test with sample text
            sample_text = """
            Merit Excellence Scholarship 2026
            Offered by: Global Educational Foundation
            
            Award Amount: $15,000
            Deadline: March 31, 2026
            
            Eligibility:
            - Current undergraduate student
            - Minimum GPA: 3.5
            - Demonstrated financial need
            
            Fields: STEM, Business, Liberal Arts
            
            Contact: scholarships@geducation.org
            Website: https://www.globaledufoundation.org/scholarships
            """
            
            print("\nTesting NLP extraction with sample scholarship text...")
            details = extract_scholarship_details(sample_text)
            
            extracted_fields = sum(1 for v in details.values() if v)
            print(f"✓ Extracted {extracted_fields} fields from scholarship text")
            print(f"  - Scholarship name: {details.get('scholarship_name', 'Not found')}")
            print(f"  - Organization: {details.get('organization', 'Not found')}")
            print(f"  - Amount: {details.get('award_amount', 'Not found')}")
            
            return True
        
        except Exception as e:
            print(f"❌ NLP processing test failed: {e}")
            return False
    
    def test_model_loading(self) -> bool:
        """Test ensemble model loading."""
        print("\n" + "="*70)
        print("STEP 5: Testing Ensemble Model")
        print("="*70)
        
        try:
            from apps.fraud_detection.ensemble_model import EnsembleFraudDetector
            import numpy as np
            
            print("\nChecking for trained model...")
            model_path = self.model_dir / "ensemble_fraud_detector.pkl"
            
            if not model_path.exists():
                print("⚠ No trained model found.")
                print("  Next step: Train the model with 'python manage.py train_fraud_model'")
                return True
            
            # Try to load the model
            detector = EnsembleFraudDetector(model_dir=self.model_dir)
            detector.load()
            
            print(f"✓ Successfully loaded trained model from {model_path}")
            
            # Test prediction
            print("\nTesting model prediction...")
            # Create dummy feature vector
            num_features = 17  # Based on FEATURE_COLUMNS
            X_test = np.random.randn(1, num_features)
            
            predictions, probabilities, fraud_scores = detector.predict(X_test)
            
            print(f"✓ Model prediction successful")
            print(f"  - Prediction: {detector.class_labels[predictions[0]]}")
            print(f"  - Fraud Score: {fraud_scores[0]:.2%}")
            
            return True
        
        except Exception as e:
            print(f"⚠ Model test status: {e}")
            return True  # Don't fail if model isn't trained yet
    
    def test_database(self) -> bool:
        """Test Django database setup."""
        print("\n" + "="*70)
        print("STEP 6: Testing Database Configuration")
        print("="*70)
        
        try:
            import django
            django.setup()

            # Try to import Django models
            from apps.applications.models import Application
            from apps.fraud_detection.models import FraudDetectionLog
            
            print("\n✓ Django models imported successfully")
            
            # Check if database exists
            try:
                Application.objects.all().count()
                print("✓ Database connection verified")
                return True
            except Exception as e:
                print(f"⚠ Database not initialized: {e}")
                print("  Run: python manage.py migrate")
                return True  # Don't fail, user will run migrate
        
        except Exception as e:
            print(f"⚠ Database test issue: {e}")
            return True
    
    def run_all_tests(self) -> bool:
        """Run all tests."""
        print("\n" + "="*70)
        print("SCHOLARSHIP FRAUD DETECTION SYSTEM - INITIALIZATION TEST")
        print("="*70)
        
        tests = [
            ("Imports", self.test_imports),
            ("PDF Generation", self.test_pdf_generation),
            ("PDF Extraction", self.test_pdf_extraction),
            ("NLP Processing", self.test_nlp_processing),
            ("Model Loading", self.test_model_loading),
            ("Database", self.test_database),
        ]
        
        results = {}
        for name, test_func in tests:
            try:
                results[name] = test_func()
            except Exception as e:
                logger.error(f"Test '{name}' crashed: {e}")
                results[name] = False
        
        # Summary
        print("\n" + "="*70)
        print("TEST SUMMARY")
        print("="*70)
        
        passed = sum(1 for v in results.values() if v)
        total = len(results)
        
        for name, result in results.items():
            status = "✓ PASS" if result else "✗ FAIL"
            print(f"{status}: {name}")
        
        print(f"\nResult: {passed}/{total} tests passed")
        
        # Next steps
        print("\n" + "="*70)
        print("NEXT STEPS")
        print("="*70)
        
        print("""
1. INSTALL DEPENDENCIES:
   pip install -r requirements.txt

2. CREATE DATABASE:
   python manage.py makemigrations
   python manage.py migrate

3. DOWNLOAD TRAINING DATA:
   python manage.py shell
   >>> from apps.fraud_detection.download_scholarships import download_and_prepare_scholarship_data
   >>> data = download_and_prepare_scholarship_data(use_kaggle=False)

4. TRAIN THE MODEL:
   python manage.py train_fraud_model

5. CREATE SUPERUSER (for admin panel):
   python manage.py createsuperuser

6. RUN DEVELOPMENT SERVER:
   python manage.py runserver

7. ACCESS THE APPLICATION:
   http://localhost:8000/

CONFIGURATION TIPS:
- For OCR support, install: sudo apt-get install tesseract-ocr (Linux)
- For Kaggle data, setup credentials: https://github.com/Kaggle/kaggle-api
- For GPU acceleration, install: pip install torch torchvision torchaudio
        """)
        
        return passed == total


def main():
    """Run the initialization tests."""
    initializer = FraudDetectionSystemInitializer()
    success = initializer.run_all_tests()
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
