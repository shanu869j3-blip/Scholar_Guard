from django import forms
from django.core.exceptions import ValidationError
import logging

from .models import Application

logger = logging.getLogger(__name__)


class ScholarshipPDFUploadForm(forms.ModelForm):
    """
    Enhanced form for uploading scholarship PDF for fraud detection.
    Includes comprehensive validation for PDF quality and size.
    """
    
    # Additional field for note/description
    notes = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={
            'class': 'form-control',
            'rows': 4,
            'placeholder': 'Optional: Add any notes about this scholarship (e.g., where you found it, context)',
        }),
        help_text='Optional notes to help with the analysis'
    )
    
    class Meta:
        model = Application
        fields = ['organization_name', 'scholarship_pdf']
        widgets = {
            'organization_name': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': 'e.g., Harvard University, XYZ Foundation, Online Scholarship Portal',
                'required': True,
            }),
            'scholarship_pdf': forms.FileInput(attrs={
                'class': 'form-control',
                'accept': '.pdf',
                'required': True,
            }),
        }
        labels = {
            'organization_name': 'Organization/Source Name',
            'scholarship_pdf': 'Scholarship PDF (Upload Only)',
        }
        help_texts = {
            'organization_name': 'Name of the university, foundation, or organization offering the scholarship',
            'scholarship_pdf': 'Upload the scholarship PDF document (max 20MB)',
        }
    
    def clean_organization_name(self):
        """Validate organization name."""
        org_name = self.cleaned_data.get('organization_name', '').strip()
        
        if not org_name:
            raise ValidationError("Organization name is required.")
        
        if len(org_name) < 3:
            raise ValidationError(
                "Organization name must be at least 3 characters long."
            )
        
        if len(org_name) > 255:
            raise ValidationError(
                "Organization name must be less than 255 characters."
            )
        
        # Check for suspicious patterns
        suspicious_phrases = [
            'free money', 'guaranteed', 'no work', 'nigerian', 'prince',
            'click here', 'western union'
        ]
        
        if any(phrase in org_name.lower() for phrase in suspicious_phrases):
            logger.warning(f"Suspicious organization name detected: {org_name}")
        
        return org_name
    
    def clean_scholarship_pdf(self):
        """Validate PDF file with comprehensive checks."""
        pdf_file = self.cleaned_data.get('scholarship_pdf')
        
        if not pdf_file:
            raise ValidationError("PDF file is required.")
        
        # 1. Check file type
        filename = pdf_file.name.lower()
        if not filename.endswith('.pdf'):
            raise ValidationError(
                "❌ Invalid file type. Only PDF files are allowed. "
                "Please upload a .pdf file."
            )
        
        # 2. Check file extension security
        if filename.count('.') > 1:
            raise ValidationError(
                "❌ Invalid filename. Please use a standard PDF filename."
            )
        
        # 3. Check file size (max 20MB)
        max_size = 20 * 1024 * 1024  # 20MB
        if pdf_file.size > max_size:
            size_mb = pdf_file.size / (1024 * 1024)
            raise ValidationError(
                f"❌ PDF file is too large ({size_mb:.1f}MB). "
                f"Maximum size allowed is 20MB."
            )
        
        # 4. Check minimum size (at least 1KB)
        min_size = 1024  # 1KB
        if pdf_file.size < min_size:
            raise ValidationError(
                "❌ PDF file appears to be empty or corrupted. "
                "Please check the file and try again."
            )
        
        # 5. Validate PDF magic number (file signature)
        pdf_file.seek(0)
        header = pdf_file.read(5)
        pdf_file.seek(0)
        
        if header != b'%PDF-':
            logger.warning(f"Invalid PDF header for file: {filename}")
            raise ValidationError(
                "❌ File does not appear to be a valid PDF. "
                "Please ensure you upload an actual PDF file."
            )
        
        # 6. Check filename reasonableness
        if len(filename) > 100:
            raise ValidationError(
                "❌ Filename is too long. Please use a shorter filename."
            )
        
        return pdf_file
    
    def clean(self):
        """
        Perform form-level validation.
        """
        cleaned_data = super().clean()
        
        # Ensure both fields are present
        if not cleaned_data.get('organization_name'):
            raise ValidationError(
                "Please provide the organization name."
            )
        
        if not cleaned_data.get('scholarship_pdf'):
            raise ValidationError(
                "Please upload a PDF file."
            )
        
        return cleaned_data


class BulkScholarshipUploadForm(forms.Form):
    """
    Form for bulk uploading multiple scholarship PDFs.
    """
    pdf_files = forms.FileField(
        widget=forms.ClearableFileInput(attrs={
            'multiple': True,
            'accept': '.pdf',
            'class': 'form-control',
        }),
        label='Upload Scholarship PDFs',
        help_text='Select multiple PDF files to analyze together'
    )
    
    organization_name = forms.CharField(
        max_length=255,
        required=True,
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Organization name for all uploads',
        }),
        help_text='Common organization for all uploaded PDFs'
    )
    
    def clean_pdf_files(self):
        """Validate multiple PDF files."""
        files = self.files.getlist('pdf_files')
        
        if not files:
            raise ValidationError("Please select at least one PDF file.")
        
        if len(files) > 10:
            raise ValidationError("You can upload a maximum of 10 files at once.")
        
        for file in files:
            if not file.name.lower().endswith('.pdf'):
                raise ValidationError(
                    f"Invalid file: {file.name}. Only PDF files are allowed."
                )
            
            if file.size > 20 * 1024 * 1024:  # 20MB
                raise ValidationError(
                    f"File {file.name} is too large (>20MB)."
                )
            
            if file.size < 1024:  # 1KB
                raise ValidationError(
                    f"File {file.name} appears to be corrupted."
                )
        
        return files

