#!/usr/bin/env python
"""
Complete pipeline to download data, train model, and test.
Run this script to get started with the ML fraud detection system.
"""

import os
import sys
import subprocess
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SCRIPTS = {
    'download': BASE_DIR / 'apps' / 'fraud_detection' / 'download_scholarship_data.py',
    'train': BASE_DIR / 'apps' / 'fraud_detection' / 'train_real_model.py',
    'test': BASE_DIR / 'apps' / 'fraud_detection' / 'use_trained_model.py',
}


def run_step(name, script_path, description):
    """Run a single step of the pipeline."""
    print("\n" + "=" * 70)
    print(f"Step: {name.upper()}")
    print(f"Description: {description}")
    print("=" * 70)
    
    if not script_path.exists():
        print(f"✗ Script not found: {script_path}")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(BASE_DIR),
            capture_output=False
        )
        
        if result.returncode == 0:
            print(f"\n✓ {name} completed successfully")
            return True
        else:
            print(f"\n✗ {name} failed with code {result.returncode}")
            return False
    except Exception as e:
        print(f"\n✗ Error running {name}: {e}")
        return False


def main():
    """Run complete ML pipeline."""
    print("\n" + "=" * 70)
    print("SCHOLARSHIP FRAUD DETECTION - COMPLETE ML PIPELINE")
    print("=" * 70)
    
    print("\nThis script will:")
    print("1. Download real scholarship data")
    print("2. Train ML models on the data")
    print("3. Test the trained models")
    print("4. Set up the system for fraud detection")
    
    steps = [
        ("Download Real Scholarship Data", 
         SCRIPTS['download'],
         "Downloads scholarship examples from open sources"),
        
        ("Train ML Models",
         SCRIPTS['train'],
         "Trains Random Forest and Gradient Boosting models"),
        
        ("Test Trained Models",
         SCRIPTS['test'],
         "Verifies models work correctly on test cases"),
    ]
    
    completed = 0
    failed = 0
    
    for step_name, script, description in steps:
        if run_step(step_name, script, description):
            completed += 1
        else:
            failed += 1
            # Continue despite failures
    
    # Summary
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\nCompleted: {completed}/{len(steps)}")
    print(f"Failed: {failed}/{len(steps)}")
    
    if failed == 0:
        print("\n✓ All steps completed successfully!")
        print("\nNext steps:")
        print("1. Start the server: python manage.py runserver")
        print("2. Upload scholarship PDFs: http://localhost:8000/upload/")
        print("3. View results with ML fraud detection")
        print("\nThe system now uses the trained ML model for fraud detection!")
    else:
        print("\n⚠ Some steps failed. Check error messages above.")
        print("Troubleshooting:")
        print("- Ensure all dependencies are installed: pip install -r requirements.txt")
        print("- Download spaCy model: python -m spacy download en_core_web_sm")
        print("- Check internet connection for data download")
    
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
