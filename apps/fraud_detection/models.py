from django.db import models
from apps.applications.models import Application


class ScholarshipRedFlag(models.Model):
    """
    Flags indicating potential fraud in scholarship PDF.
    Replaces previous FraudFlag with scholarship-specific issues.
    """
    FLAG_TYPES = [
        ('missing_details', 'Missing Important Details'),
        ('suspicious_organization', 'Suspicious Organization Name'),
        ('unrealistic_amount', 'Unrealistic Award Amount'),
        ('poor_grammar', 'Poor Grammar or Spelling'),
        ('spam_content', 'Spam-like Content Detected'),
        ('vague_eligibility', 'Vague Eligibility Criteria'),
        ('missing_deadline', 'Missing Application Deadline'),
        ('suspicious_links', 'Suspicious Links in PDF'),
        ('inconsistent_formatting', 'Inconsistent Formatting'),
    ]
    
    application = models.ForeignKey(Application, on_delete=models.CASCADE, related_name='red_flags')
    flag_type = models.CharField(max_length=50, choices=FLAG_TYPES)
    description = models.TextField()
    severity = models.CharField(
        max_length=10,
        choices=[('low', 'Low'), ('medium', 'Medium'), ('high', 'High')],
        default='medium'
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = 'Scholarship Red Flag'
        verbose_name_plural = 'Scholarship Red Flags'
        ordering = ['-severity', '-created_at']

    def __str__(self):
        scholarship = self.application.get_extracted_scholarship_name()
        return f"{self.flag_type} - {scholarship}"


class FraudDetectionLog(models.Model):
    """
    Detailed fraud detection analysis results for a scholarship submission.
    Stores component scores and indicators for fraud risk assessment.
    """
    application = models.OneToOneField(
        Application,
        on_delete=models.CASCADE,
        related_name='detection_log'
    )
    
    # Component scores (0-1 range)
    text_authenticity_score = models.FloatField(
        default=0.0,
        help_text="Score for text quality and authenticity (0=not authentic, 1=authentic)"
    )
    organization_legitimacy_score = models.FloatField(
        default=0.0,
        help_text="Score for organization legitimacy (0=suspicious, 1=legitimate)"
    )
    award_amount_reasonableness_score = models.FloatField(
        default=0.0,
        help_text="Score for award amount reasonableness (0=unreasonable, 1=reasonable)"
    )
    completeness_score = models.FloatField(
        default=0.0,
        help_text="Score for information completeness (0=incomplete, 1=complete)"
    )
    
    # Overall assessment
    overall_fraud_risk = models.FloatField(
        default=0.5,
        help_text="Overall fraud risk score (0=genuine, 1=fraudulent)"
    )
    confidence_level = models.FloatField(
        default=0.5,
        help_text="Confidence in the assessment (0=low, 1=high)"
    )
    
    # Fraud indicators and metadata
    fraud_indicators = models.TextField(
        blank=True,
        help_text="JSON list of fraud indicators found"
    )
    extraction_method = models.CharField(
        max_length=50,
        default='direct',
        help_text="PDF extraction method used (direct, ocr, hybrid)"
    )
    extraction_confidence = models.FloatField(
        default=0.0,
        help_text="Confidence of PDF text extraction"
    )
    
    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        verbose_name = 'Fraud Detection Log'
        verbose_name_plural = 'Fraud Detection Logs'
        ordering = ['-created_at']
    
    def __str__(self):
        scholarship = self.application.get_extracted_scholarship_name()
        return f"Fraud Analysis - {scholarship} ({self.overall_fraud_risk:.2%} risk)"