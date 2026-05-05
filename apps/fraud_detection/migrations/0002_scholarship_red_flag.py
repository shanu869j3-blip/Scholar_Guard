# Migration for fraud_detection app - replace FraudFlag with ScholarshipRedFlag

from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ('fraud_detection', '0001_initial'),
    ]

    operations = [
        # Delete old FraudFlag model
        migrations.DeleteModel(
            name='FraudFlag',
        ),
        # Create new ScholarshipRedFlag model
        migrations.CreateModel(
            name='ScholarshipRedFlag',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('flag_type', models.CharField(
                    choices=[
                        ('missing_details', 'Missing Important Details'),
                        ('suspicious_organization', 'Suspicious Organization Name'),
                        ('unrealistic_amount', 'Unrealistic Award Amount'),
                        ('poor_grammar', 'Poor Grammar or Spelling'),
                        ('spam_content', 'Spam-like Content Detected'),
                        ('vague_eligibility', 'Vague Eligibility Criteria'),
                        ('missing_deadline', 'Missing Application Deadline'),
                        ('suspicious_links', 'Suspicious Links in PDF'),
                        ('inconsistent_formatting', 'Inconsistent Formatting'),
                    ],
                    max_length=50,
                )),
                ('description', models.TextField()),
                ('severity', models.CharField(
                    choices=[('low', 'Low'), ('medium', 'Medium'), ('high', 'High')],
                    default='medium',
                    max_length=10,
                )),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('application', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, 
                                                 related_name='red_flags', to='applications.application')),
            ],
            options={
                'verbose_name': 'Scholarship Red Flag',
                'verbose_name_plural': 'Scholarship Red Flags',
                'ordering': ['-severity', '-created_at'],
            },
        ),
    ]
