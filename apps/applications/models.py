from django.db import models
from django.conf import settings
from django.utils import timezone
import json


class Application(models.Model):
    """
    Scholarship PDF submission for fraud detection.
    Focus on uploaded PDF and extracted scholarship details.
    """
    STATUS_CHOICES = [
        ('pending', 'Pending Review'),
        ('processing', 'Processing PDF'),
        ('genuine', 'Genuine Scholarship'),
        ('suspicious', 'Suspicious - Review Needed'),
        ('fake', 'Fraudulent Scholarship'),
    ]
    
    RISK_LEVEL_CHOICES = [
        ('low', 'Low Risk'),
        ('medium', 'Medium Risk'),
        ('high', 'High Risk'),
    ]

    # User and metadata
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    organization_name = models.CharField(max_length=255, help_text="University or firm name")
    uploaded_at = models.DateTimeField(default=timezone.now)
    
    # PDF file
    scholarship_pdf = models.FileField(upload_to='scholarships/%Y/%m/', blank=False)
    
    # Extracted scholarship details (stored as JSON)
    extracted_details = models.JSONField(default=dict, blank=True)
    raw_text = models.TextField(blank=True, help_text="Raw extracted text from PDF")
    
    # Processing and detection
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    fraud_score = models.FloatField(default=0.0, help_text="0.0=genuine, 1.0=fake")
    risk_level = models.CharField(max_length=10, choices=RISK_LEVEL_CHOICES, default='medium')
    processing_error = models.TextField(blank=True)
    
    # Review and notes
    admin_notes = models.TextField(blank=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)
    reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='reviewed_applications'
    )
    
    class Meta:
        ordering = ['-uploaded_at']
        verbose_name = 'Scholarship Fraud Report'
        verbose_name_plural = 'Scholarship Fraud Reports'

    def __str__(self):
        scholarship_name = self.extracted_details.get('scholarship_name', 'Unknown')
        return f"{scholarship_name} - {self.status}"
    
    def get_extracted_scholarship_name(self) -> str:
        """Get scholarship name from extracted details."""
        return self.extracted_details.get('scholarship_name', 'Unknown Scholarship')
    
    def get_extracted_organization(self) -> str:
        """Get organization from extracted details."""
        return self.extracted_details.get('organization', 'Unknown Organization')
    
    def set_extracted_details(self, details_dict: dict):
        """Store extracted scholarship details as JSON."""
        self.extracted_details = details_dict
        self.save(update_fields=['extracted_details'])
    
    def mark_as_processing(self):
        """Mark application as currently processing."""
        self.status = 'processing'
        if self.pk:
            self.save(update_fields=['status'])
    
    def mark_as_complete(self):
        """Mark application processing as complete (auto-classify based on fraud_score)."""
        if self.fraud_score < 0.3:
            self.status = 'genuine'
            self.risk_level = 'low'
        elif self.fraud_score < 0.6:
            self.status = 'suspicious'
            self.risk_level = 'medium'
        else:
            self.status = 'fake'
            self.risk_level = 'high'
        if self.pk:
            self.save(update_fields=['status', 'risk_level'])
