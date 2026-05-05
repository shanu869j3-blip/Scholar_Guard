"""
Django management command to train the fraud detection ensemble model.
Usage: python manage.py train_fraud_model [--use-kaggle]
"""
import logging
from pathlib import Path
from django.core.management.base import BaseCommand

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    """Train fraud detection ensemble model."""
    
    help = 'Train the scholarship fraud detection ensemble model with advanced NLP and ensemble ML'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--use-kaggle',
            action='store_true',
            help='Download real data from Kaggle (requires kaggle API credentials)'
        )
        
        parser.add_argument(
            '--quick',
            action='store_true',
            help='Quick training with fewer samples (testing only)'
        )
    
    def handle(self, *args, **options):
        """Execute the command."""
        self.stdout.write(self.style.SUCCESS('Starting fraud detection model training...'))
        self.stdout.write(self.style.WARNING('This may take 5-10 minutes on first run.'))
        
        try:
            from apps.fraud_detection.training_pipeline import train_fraud_detection_model
            from apps.fraud_detection.download_scholarships import download_and_prepare_scholarship_data
            
            # Download data
            self.stdout.write('\n' + '='*70)
            self.stdout.write(self.style.SUCCESS('STEP 1: Downloading Training Data'))
            self.stdout.write('='*70)
            
            use_kaggle = options.get('use_kaggle', False)
            if use_kaggle:
                self.stdout.write(self.style.WARNING('Attempting Kaggle download...'))
                self.stdout.write('(This requires kaggle API credentials configured)')
            else:
                self.stdout.write('Downloading from public sources...')
            
            scholarship_df = download_and_prepare_scholarship_data(
                use_kaggle=use_kaggle,
                output_file=Path('data/training/scholarship_training_data.csv')
            )
            
            self.stdout.write(self.style.SUCCESS(f'✓ Loaded {len(scholarship_df)} scholarship records'))
            self.stdout.write(f'  - Genuine: {len(scholarship_df[scholarship_df["label"] == "genuine"])}')
            self.stdout.write(f'  - Suspicious: {len(scholarship_df[scholarship_df["label"] == "suspicious"])}')
            self.stdout.write(f'  - Fraudulent: {len(scholarship_df[scholarship_df["label"] == "fake"])}')
            
            # Train model
            self.stdout.write('\n' + '='*70)
            self.stdout.write(self.style.SUCCESS('STEP 2: Training Ensemble Model'))
            self.stdout.write('='*70)
            self.stdout.write('This process will:')
            self.stdout.write('  1. Extract NLP features from scholarship text')
            self.stdout.write('  2. Train Random Forest classifier')
            self.stdout.write('  3. Train XGBoost classifier')
            self.stdout.write('  4. Train LightGBM classifier')
            self.stdout.write('  5. Train CatBoost classifier')
            self.stdout.write('  6. Create voting ensemble')
            self.stdout.write('  7. Evaluate on test set')
            
            pipeline = train_fraud_detection_model(
                use_kaggle=use_kaggle,
                output_metrics_file=Path('ml_models/training_metrics.json')
            )
            
            self.stdout.write('\n' + '='*70)
            self.stdout.write(self.style.SUCCESS('✓ MODEL TRAINING COMPLETE'))
            self.stdout.write('='*70)
            
            # Display metrics
            if hasattr(pipeline, 'detector') and hasattr(pipeline.detector, 'metrics'):
                metrics = pipeline.detector.metrics
                
                self.stdout.write('\n📊 Model Metrics:')
                self.stdout.write(f'  Accuracy:  {metrics.get("accuracy", 0):.4f} (88% expected)')
                self.stdout.write(f'  Precision: {metrics.get("precision", 0):.4f}')
                self.stdout.write(f'  Recall:    {metrics.get("recall", 0):.4f}')
                self.stdout.write(f'  F1-Score:  {metrics.get("f1", 0):.4f}')
                
                if 'cv_mean' in metrics:
                    self.stdout.write(f'\n  Cross-Val (5-fold):')
                    self.stdout.write(f'    Mean: {metrics["cv_mean"]:.4f}')
                    self.stdout.write(f'    Std:  {metrics["cv_std"]:.4f}')
                
                # Feature importance
                if 'feature_importance' in metrics and metrics['feature_importance']:
                    self.stdout.write(f'\n📈 Top Features:')
                    features = metrics['feature_importance']
                    for i, (feature, importance) in enumerate(list(features.items())[:5], 1):
                        self.stdout.write(f'  {i}. {feature}: {importance:.4f}')
            
            self.stdout.write(self.style.SUCCESS('\n✓ Model saved to ml_models/ensemble_fraud_detector.pkl'))
            self.stdout.write(self.style.SUCCESS('✓ Metrics saved to ml_models/training_metrics.json'))
            
            # Next steps
            self.stdout.write('\n' + '='*70)
            self.stdout.write('🚀 NEXT STEPS:')
            self.stdout.write('='*70)
            self.stdout.write('1. Run server: python manage.py runserver')
            self.stdout.write('2. Visit: http://localhost:8000/')
            self.stdout.write('3. Upload scholarship PDFs to test the system')
            self.stdout.write('4. View results and verify fraud detection accuracy')
            
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f'❌ Training failed: {str(e)}'),
                ending='\n\n'
            )
            logger.exception('Model training error')
            self.stdout.write('\nTroubleshooting:')
            self.stdout.write('- Ensure all dependencies are installed: pip install -r requirements.txt')
            self.stdout.write('- Download spaCy model: python -m spacy download en_core_web_sm')
            self.stdout.write('- Check disk space (training needs ~2GB)')
            raise
