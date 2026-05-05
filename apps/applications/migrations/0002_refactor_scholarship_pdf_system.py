# Generated migration for refactored scholarship fraud detection system
# This migration replaces the old applicant-based models with scholarship PDF models

from django.db import migrations, models
import django.db.models.deletion
import django.utils.timezone


class Migration(migrations.Migration):

    dependencies = [
        ('accounts', '0001_initial'),
        ('applications', '0001_initial'),
    ]

    operations = [
        # Remove old Application fields and add new ones
        migrations.RemoveField(
            model_name='application',
            name='full_name',
        ),
        migrations.RemoveField(
            model_name='application',
            name='dob',
        ),
        migrations.RemoveField(
            model_name='application',
            name='email',
        ),
        migrations.RemoveField(
            model_name='application',
            name='phone',
        ),
        migrations.RemoveField(
            model_name='application',
            name='aadhaar_number',
        ),
        migrations.RemoveField(
            model_name='application',
            name='bank_account',
        ),
        migrations.RemoveField(
            model_name='application',
            name='address',
        ),
        migrations.RemoveField(
            model_name='application',
            name='annual_income',
        ),
        migrations.RemoveField(
            model_name='application',
            name='academic_percentage',
        ),
        migrations.RemoveField(
            model_name='application',
            name='ip_address',
        ),
        migrations.RemoveField(
            model_name='application',
            name='device_fingerprint',
        ),
        migrations.RemoveField(
            model_name='application',
            name='submitted_at',
        ),
        # Add new Application fields
        migrations.AddField(
            model_name='application',
            name='organization_name',
            field=models.CharField(default='', help_text='University or firm name', max_length=255),
            preserve_default=False,
        ),
        migrations.AddField(
            model_name='application',
            name='scholarship_pdf',
            field=models.FileField(default='', upload_to='scholarships/%Y/%m/'),
            preserve_default=False,
        ),
        migrations.AddField(
            model_name='application',
            name='extracted_details',
            field=models.JSONField(blank=True, default=dict),
        ),
        migrations.AddField(
            model_name='application',
            name='raw_text',
            field=models.TextField(blank=True, help_text='Raw extracted text from PDF'),
        ),
        migrations.AddField(
            model_name='application',
            name='processing_error',
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name='application',
            name='risk_level',
            field=models.CharField(
                choices=[('low', 'Low Risk'), ('medium', 'Medium Risk'), ('high', 'High Risk')],
                default='medium',
                max_length=10,
            ),
        ),
        migrations.AddField(
            model_name='application',
            name='reviewed_at',
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='application',
            name='reviewed_by',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, 
                                   related_name='reviewed_applications', to='accounts.customuser'),
        ),
        migrations.AddField(
            model_name='application',
            name='uploaded_at',
            field=models.DateTimeField(default=django.utils.timezone.now),
        ),
        # Update status field choices
        migrations.AlterField(
            model_name='application',
            name='status',
            field=models.CharField(
                choices=[
                    ('pending', 'Pending Review'),
                    ('processing', 'Processing PDF'),
                    ('genuine', 'Genuine Scholarship'),
                    ('suspicious', 'Suspicious - Review Needed'),
                    ('fake', 'Fraudulent Scholarship'),
                ],
                default='pending',
                max_length=20,
            ),
        ),
        # Delete Document model
        migrations.DeleteModel(
            name='Document',
        ),
    ]
