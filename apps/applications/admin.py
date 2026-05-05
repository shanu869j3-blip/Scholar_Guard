from django.contrib import admin
from apps.applications.models import Application
from apps.fraud_detection.models import FraudDetectionLog, ScholarshipRedFlag


@admin.register(Application)
class ApplicationAdmin(admin.ModelAdmin):
    """Admin interface for scholarship fraud reports."""
    
    list_display = (
        'get_scholarship_name',
        'organization_name',
        'user',
        'status',
        'fraud_score',
        'risk_level',
        'uploaded_at',
    )
    list_filter = ('status', 'risk_level', 'uploaded_at')
    search_fields = ('extracted_details__scholarship_name', 'organization_name', 'user__email')
    readonly_fields = (
        'extracted_details',
        'raw_text',
        'fraud_score',
        'processing_error',
        'uploaded_at',
    )
    fieldsets = (
        ('Submission Info', {
            'fields': ('user', 'organization_name', 'scholarship_pdf', 'uploaded_at')
        }),
        ('Processing', {
            'fields': ('status', 'processing_error'),
            'classes': ('collapse',)
        }),
        ('Fraud Assessment', {
            'fields': ('fraud_score', 'risk_level')
        }),
        ('Extracted Details', {
            'fields': ('extracted_details', 'raw_text'),
            'classes': ('collapse',)
        }),
        ('Review', {
            'fields': ('admin_notes', 'reviewed_by', 'reviewed_at')
        }),
    )
    
    def get_scholarship_name(self, obj):
        return obj.get_extracted_scholarship_name()
    get_scholarship_name.short_description = 'Scholarship Name'
    
    actions = ['mark_as_genuine', 'mark_as_suspicious', 'mark_as_fake']
    
    def mark_as_genuine(self, request, queryset):
        updated = queryset.update(status='genuine', risk_level='low')
        self.message_user(request, f"{updated} applications marked as genuine.")
    mark_as_genuine.short_description = "Mark selected as Genuine"
    
    def mark_as_suspicious(self, request, queryset):
        updated = queryset.update(status='suspicious', risk_level='medium')
        self.message_user(request, f"{updated} applications marked as suspicious.")
    mark_as_suspicious.short_description = "Mark selected as Suspicious"
    
    def mark_as_fake(self, request, queryset):
        updated = queryset.update(status='fake', risk_level='high')
        self.message_user(request, f"{updated} applications marked as fake.")
    mark_as_fake.short_description = "Mark selected as Fake"


@admin.register(FraudDetectionLog)
class FraudDetectionLogAdmin(admin.ModelAdmin):
    """Admin interface for fraud detection analysis logs."""
    
    list_display = (
        'application',
        'overall_fraud_risk',
        'confidence_level',
        'created_at',
    )
    list_filter = ('created_at', 'overall_fraud_risk')
    search_fields = ('application__organization_name',)
    readonly_fields = (
        'application',
        'text_authenticity_score',
        'organization_legitimacy_score',
        'award_amount_reasonableness_score',
        'completeness_score',
        'overall_fraud_risk',
        'confidence_level',
        'created_at',
        'updated_at',
    )
    
    fieldsets = (
        ('Detection Scores', {
            'fields': (
                'text_authenticity_score',
                'organization_legitimacy_score',
                'award_amount_reasonableness_score',
                'completeness_score',
            )
        }),
        ('Results', {
            'fields': ('overall_fraud_risk', 'confidence_level')
        }),
        ('Analysis', {
            'fields': ('fraud_indicators', 'extraction_method', 'extraction_confidence')
        }),
        ('Metadata', {
            'fields': ('created_at', 'updated_at'),
            'classes': ('collapse',)
        }),
    )


@admin.register(ScholarshipRedFlag)
class ScholarshipRedFlagAdmin(admin.ModelAdmin):
    """Admin interface for scholarship red flags."""
    
    list_display = ('application', 'flag_type', 'severity', 'created_at')
    list_filter = ('flag_type', 'severity', 'created_at')
    search_fields = ('application__organization_name', 'description')
    readonly_fields = ('created_at',)
    
    fieldsets = (
        ('Flag Info', {
            'fields': ('application', 'flag_type', 'severity')
        }),
        ('Description', {
            'fields': ('description',)
        }),
        ('Metadata', {
            'fields': ('created_at',),
            'classes': ('collapse',)
        }),
    )
