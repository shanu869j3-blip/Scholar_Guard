"""
Auto-generated migration for FraudDetectionLog model
"""
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ('fraud_detection', '0002_scholarship_red_flag'),
    ]

    operations = [
        migrations.CreateModel(
            name='FraudDetectionLog',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('text_authenticity_score', models.FloatField(default=0.0, help_text='Score for text quality and authenticity (0=not authentic, 1=authentic)')),
                ('organization_legitimacy_score', models.FloatField(default=0.0, help_text='Score for organization legitimacy (0=suspicious, 1=legitimate)')),
                ('award_amount_reasonableness_score', models.FloatField(default=0.0, help_text='Score for award amount reasonableness (0=unreasonable, 1=reasonable)')),
                ('completeness_score', models.FloatField(default=0.0, help_text='Score for information completeness (0=incomplete, 1=complete)')),
                ('overall_fraud_risk', models.FloatField(default=0.5, help_text='Overall fraud risk score (0=genuine, 1=fraudulent)')),
                ('confidence_level', models.FloatField(default=0.5, help_text='Confidence in the assessment (0=low, 1=high)')),
                ('fraud_indicators', models.TextField(blank=True, help_text='JSON list of fraud indicators found')),
                ('extraction_method', models.CharField(default='direct', help_text='PDF extraction method used (direct, ocr, hybrid)', max_length=50)),
                ('extraction_confidence', models.FloatField(default=0.0, help_text='Confidence of PDF text extraction')),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('updated_at', models.DateTimeField(auto_now=True)),
                ('application', models.OneToOneField(on_delete=django.db.models.deletion.CASCADE, related_name='detection_log', to='applications.application')),
            ],
            options={
                'verbose_name': 'Fraud Detection Log',
                'verbose_name_plural': 'Fraud Detection Logs',
                'ordering': ['-created_at'],
            },
        ),
    ]
