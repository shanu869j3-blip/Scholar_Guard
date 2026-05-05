from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.views.decorators.http import require_http_methods
from django.core.files.storage import default_storage
from django.http import JsonResponse
import json
import logging
import numpy as np

from .forms import ScholarshipPDFUploadForm
from .models import Application
from apps.fraud_detection.pdf_extraction import AdvancedPDFExtractor, preprocess_text
from apps.fraud_detection.nlp_processor import extract_scholarship_details
from apps.fraud_detection.ensemble_model import EnsembleFraudDetector
from apps.fraud_detection.models import FraudDetectionLog

logger = logging.getLogger(__name__)
_PDF_TEXT_MODEL_CACHE = None


def _load_fraud_detector():
    """Load trained fraud detection model."""
    try:
        from pathlib import Path
        model_path = Path(__file__).parent.parent.parent / "ml_models" / "ensemble_fraud_detector.pkl"
        
        detector = EnsembleFraudDetector()
        if model_path.exists():
            detector.load(model_path)
            return detector
        else:
            logger.warning("No trained model found at {model_path}")
            return None
    except Exception as e:
        logger.error(f"Error loading fraud detector: {e}")
        return None


def _load_pdf_text_model():
    """Load the public-PDF text classifier when it has been trained."""
    global _PDF_TEXT_MODEL_CACHE
    if _PDF_TEXT_MODEL_CACHE is not None:
        return _PDF_TEXT_MODEL_CACHE

    try:
        from apps.fraud_detection.public_pdf_dataset import load_pdf_text_model
        _PDF_TEXT_MODEL_CACHE = load_pdf_text_model()
    except Exception as e:
        logger.warning(f"Could not load PDF text classifier: {e}")
        _PDF_TEXT_MODEL_CACHE = None

    return _PDF_TEXT_MODEL_CACHE


def _extract_text_from_pdf(pdf_file):
    """
    Extract text from uploaded PDF file.
    
    Returns:
        Dict with 'text', 'success', 'method', 'confidence', and 'error'
    """
    try:
        # Save temporary file
        temp_path = default_storage.save(f'temp/{pdf_file.name}', pdf_file)
        full_path = default_storage.path(temp_path)
        
        # Extract text using advanced extractor
        extractor = AdvancedPDFExtractor(use_ocr=True)
        result = extractor.extract_text(full_path)
        
        # Clean up temp file
        try:
            default_storage.delete(temp_path)
        except:
            pass
        
        return result
    
    except Exception as e:
        logger.error(f"PDF extraction error: {e}")
        return {
            'text': '',
            'success': False,
            'method': 'none',
            'error': f'PDF extraction failed: {str(e)}',
            'confidence': 0.0
        }


def _analyze_scholarship_fraud(text, extracted_details):
    """
    Comprehensive fraud analysis using NLP and ML.
    
    Returns:
        Dict with fraud assessment results
    """
    assessment = {
        'text_authenticity_score': 0.0,
        'organization_legitimacy_score': 0.0,
        'award_amount_reasonableness': 0.0,
        'completeness_score': 0.0,
        'fraud_risk_score': 0.5,
        'risk_level': 'medium',
        'fraud_indicators': [],
        'confidence': 0.5,
    }
    
    try:
        # 1. Text Authenticity Analysis
        text_lower = text.lower()
        
        # Check for professional language
        professional_terms = [
            'scholarship', 'award', 'merit', 'academic', 'achievement',
            'excellence', 'candidate', 'eligibility', 'requirements'
        ]
        professional_score = sum(1 for term in professional_terms if term in text_lower) / len(professional_terms)
        assessment['text_authenticity_score'] = professional_score
        
        # Check for suspicious content
        suspicious_indicators = [
            'free money', 'guaranteed', 'no effort', 'nigerian', 'western union',
            'wire transfer', 'bitcoin', 'urgent action', 'limited time',
            'click here', 'act now', 'no credit check'
        ]
        
        suspicious_count = sum(1 for indicator in suspicious_indicators if indicator in text_lower)
        if suspicious_count > 0:
            assessment['text_authenticity_score'] -= (suspicious_count * 0.15)
            for indicator in suspicious_indicators:
                if indicator in text_lower:
                    assessment['fraud_indicators'].append(f'Suspicious phrase: "{indicator}"')
        
        assessment['text_authenticity_score'] = max(0.0, min(assessment['text_authenticity_score'], 1.0))
        
        # 2. Organization Legitimacy
        org = extracted_details.get('organization')
        if org:
            org_lower = org.lower()
            
            # Check if organization name seems legitimate
            suspicious_org_patterns = [
                'unknown', 'click here', 'contact us', 'email address'
            ]
            
            if any(pattern in org_lower for pattern in suspicious_org_patterns):
                assessment['organization_legitimacy_score'] = 0.2
                assessment['fraud_indicators'].append('Organization name appears generic or suspicious')
            else:
                # Legitimate-looking org name
                assessment['organization_legitimacy_score'] = 0.8
        else:
            assessment['organization_legitimacy_score'] = 0.1
            assessment['fraud_indicators'].append('No organization specified')
        
        # 3. Award Amount Reasonableness
        amount = extracted_details.get('award_amount')
        if amount:
            try:
                # Try to parse amount
                amount_str = amount.replace('$', '').replace(',', '').strip()
                amount_float = float(''.join(c for c in amount_str if c.isdigit() or c == '.'))
                
                # Reasonable scholarship amounts (0 to $200,000)
                if 0 < amount_float <= 200000:
                    assessment['award_amount_reasonableness'] = 0.9
                elif amount_float == 0 or amount_float > 1000000:
                    assessment['award_amount_reasonableness'] = 0.3
                    assessment['fraud_indicators'].append(f'Unusual award amount: {amount}')
                else:
                    assessment['award_amount_reasonableness'] = 0.6
            except:
                assessment['award_amount_reasonableness'] = 0.5
        else:
            assessment['award_amount_reasonableness'] = 0.1
            assessment['fraud_indicators'].append('No award amount specified')
        
        # 4. Completeness Score (how much information is provided)
        completeness_score = 0.0
        info_fields = [
            'scholarship_name', 'organization', 'award_amount', 'deadline',
            'eligibility_criteria', 'contact_email', 'website'
        ]
        
        found_fields = sum(1 for field in info_fields if extracted_details.get(field))
        completeness_score = found_fields / len(info_fields)
        assessment['completeness_score'] = completeness_score
        
        if completeness_score < 0.4:
            assessment['fraud_indicators'].append('Incomplete scholarship information')
        
        # 5. Calculate overall fraud risk (weighted average)
        # Inverse logic: higher scores = more legitimate
        fraud_risk = (
            (1 - assessment['text_authenticity_score']) * 0.30 +  # 30% text quality
            (1 - assessment['organization_legitimacy_score']) * 0.25 +  # 25% org legitimacy
            (1 - assessment['award_amount_reasonableness']) * 0.20 +  # 20% amount reasonableness
            (1 - assessment['completeness_score']) * 0.25  # 25% completeness
        )
        
        assessment['fraud_risk_score'] = max(0.0, min(fraud_risk, 1.0))
        
        # 6. Determine risk level
        if assessment['fraud_risk_score'] < 0.35:
            assessment['risk_level'] = 'low'
        elif assessment['fraud_risk_score'] < 0.65:
            assessment['risk_level'] = 'medium'
        else:
            assessment['risk_level'] = 'high'
        
        # 7. Set confidence (based on how much data we have)
        assessment['confidence'] = assessment['completeness_score'] * 0.7 + assessment['text_authenticity_score'] * 0.3

        # 8. Blend in trained public-PDF text classifier when available.
        model_artifact = _load_pdf_text_model()
        if model_artifact:
            model = model_artifact.get('model')
            if model:
                probabilities = model.predict_proba([text])[0]
                class_order = list(model.classes_)
                probability_map = {
                    label: float(probabilities[index])
                    for index, label in enumerate(class_order)
                }
                pdf_model_risk = probability_map.get('fake', 0.0)
                assessment['pdf_model_fraud_risk'] = pdf_model_risk
                assessment['fraud_risk_score'] = max(
                    0.0,
                    min((assessment['fraud_risk_score'] * 0.65) + (pdf_model_risk * 0.35), 1.0)
                )
                assessment['confidence'] = max(assessment['confidence'], max(probability_map.values()))

                if pdf_model_risk >= 0.65:
                    assessment['fraud_indicators'].append(
                        f'Public PDF text model predicts high fraud risk ({pdf_model_risk:.0%})'
                    )
                elif pdf_model_risk <= 0.25:
                    assessment['fraud_indicators'].append(
                        f'Public PDF text model found similarity to legitimate forms ({1 - pdf_model_risk:.0%})'
                    )

                if assessment['fraud_risk_score'] < 0.35:
                    assessment['risk_level'] = 'low'
                elif assessment['fraud_risk_score'] < 0.65:
                    assessment['risk_level'] = 'medium'
                else:
                    assessment['risk_level'] = 'high'
        
    except Exception as e:
        logger.error(f"Fraud analysis error: {e}")
    
    return assessment


@login_required
@require_http_methods(["GET", "POST"])
def upload_scholarship(request):
    """
    Upload a scholarship PDF for fraud detection.
    Simplified workflow - single PDF upload per submission.
    Uses advanced PDF extraction with OCR support and ensemble ML model.
    """
    if request.method == 'POST':
        form = ScholarshipPDFUploadForm(request.POST, request.FILES)
        if form.is_valid():
            application = form.save(commit=False)
            application.user = request.user
            application.mark_as_processing()
            
            try:
                # Extract text from PDF (with OCR support)
                pdf_result = _extract_text_from_pdf(request.FILES['scholarship_pdf'])
                
                if not pdf_result['success']:
                    application.processing_error = pdf_result['error']
                    application.status = 'pending'
                    application.save()
                    messages.error(request, f"PDF Processing Error: {pdf_result['error']}")
                    return redirect('upload_scholarship')
                
                raw_text = pdf_result['text']
                extraction_method = pdf_result['method']
                extraction_confidence = pdf_result['confidence']
                
                # Preprocess text
                cleaned_text = preprocess_text(raw_text)
                application.raw_text = cleaned_text
                
                # Extract scholarship details using advanced NLP
                extracted_details = extract_scholarship_details(cleaned_text)
                application.extracted_details = extracted_details
                
                # Perform comprehensive fraud analysis
                fraud_assessment = _analyze_scholarship_fraud(cleaned_text, extracted_details)
                
                application.fraud_score = fraud_assessment['fraud_risk_score']
                application.risk_level = fraud_assessment['risk_level'].lower()
                
                # Auto-classify based on fraud score
                fraud_score = fraud_assessment['fraud_risk_score']
                if fraud_score < 0.35:
                    application.status = 'genuine'
                elif fraud_score < 0.65:
                    application.status = 'suspicious'
                else:
                    application.status = 'fake'
                
                application.save()
                
                # Save detailed fraud detection log
                log, created = FraudDetectionLog.objects.get_or_create(application=application)
                log.text_authenticity_score = fraud_assessment['text_authenticity_score']
                log.organization_legitimacy_score = fraud_assessment['organization_legitimacy_score']
                log.award_amount_reasonableness_score = fraud_assessment['award_amount_reasonableness']
                log.completeness_score = fraud_assessment['completeness_score']
                log.overall_fraud_risk = fraud_assessment['fraud_risk_score']
                log.confidence_level = fraud_assessment['confidence']
                log.fraud_indicators = json.dumps(fraud_assessment['fraud_indicators'])
                log.extraction_method = extraction_method
                log.extraction_confidence = extraction_confidence
                log.save()
                
                messages.success(
                    request,
                    f"✓ Scholarship PDF processed! Status: {application.get_status_display()}"
                )
                return redirect('scholarship_results', pk=application.pk)
                
            except Exception as e:
                logger.exception(f"Error processing scholarship PDF: {e}")
                application.processing_error = str(e)
                application.status = 'pending'
                application.save()
                messages.error(request, f"Error: {str(e)}")
                return redirect('upload_scholarship')
    else:
        form = ScholarshipPDFUploadForm()
    
    context = {
        'form': form,
        'info_message': 'Upload a scholarship PDF file. Our system will automatically analyze it for fraudulent content.',
    }
    
    return render(request, 'applications/upload_scholarship.html', context)


@login_required
def scholarship_results(request, pk):
    """
    Display comprehensive fraud detection results for a scholarship PDF submission.
    Shows extracted details, fraud risk assessment, and detailed analysis.
    """
    application = get_object_or_404(Application, pk=pk, user=request.user)
    
    # Get fraud detection log
    try:
        fraud_log = FraudDetectionLog.objects.get(application=application)
    except FraudDetectionLog.DoesNotExist:
        fraud_log = None
    
    # Parse fraud indicators if available
    fraud_indicators = []
    if fraud_log and fraud_log.fraud_indicators:
        try:
            fraud_indicators = json.loads(fraud_log.fraud_indicators)
        except:
            pass
    
    # Risk level colors and descriptions
    risk_config = {
        'low': {
            'color': 'green',
            'icon': '✓',
            'description': 'This scholarship appears to be legitimate based on our analysis.',
        },
        'medium': {
            'color': 'orange',
            'icon': '⚠',
            'description': 'This scholarship has some questionable elements. Review carefully before applying.',
        },
        'high': {
            'color': 'red',
            'icon': '✗',
            'description': 'This scholarship shows signs of fraud. We recommend not applying.',
        },
    }
    
    context = {
        'application': application,
        'scholarship': application.extracted_details,
        'fraud_log': fraud_log,
        'fraud_indicators': fraud_indicators,
        'risk_config': risk_config.get(application.risk_level, risk_config['medium']),
        'fraud_score_percentage': int(application.fraud_score * 100),
    }
    
    return render(request, 'applications/scholarship_results.html', context)


@login_required
def my_submissions(request):
    """
    List all scholarship fraud reports submitted by the current user.
    Shows summary statistics and allows filtering by status.
    """
    submissions = Application.objects.filter(user=request.user).order_by('-uploaded_at')
    
    # Filter by status if provided
    status_filter = request.GET.get('status')
    if status_filter:
        submissions = submissions.filter(status=status_filter)
    
    context = {
        'submissions': submissions,
        'total_submissions': Application.objects.filter(user=request.user).count(),
        'genuine_count': Application.objects.filter(user=request.user, status='genuine').count(),
        'suspicious_count': Application.objects.filter(user=request.user, status='suspicious').count(),
        'fake_count': Application.objects.filter(user=request.user, status='fake').count(),
        'status_filter': status_filter,
    }
    
    return render(request, 'applications/my_submissions.html', context)


@login_required
def submission_detail(request, pk):
    """
    View detailed information about a specific fraud report submission.
    Includes raw text, extracted details, and fraud analysis.
    """
    application = get_object_or_404(Application, pk=pk, user=request.user)
    
    try:
        fraud_log = FraudDetectionLog.objects.get(application=application)
    except FraudDetectionLog.DoesNotExist:
        fraud_log = None
    
    # Parse indicators
    fraud_indicators = []
    if fraud_log and fraud_log.fraud_indicators:
        try:
            fraud_indicators = json.loads(fraud_log.fraud_indicators)
        except:
            pass
    
    context = {
        'application': application,
        'scholarship': application.extracted_details,
        'fraud_log': fraud_log,
        'fraud_indicators': fraud_indicators,
        'raw_text': application.raw_text,
        'text_preview': application.raw_text[:500] + '...' if len(application.raw_text) > 500 else application.raw_text,
        'fraud_score_percentage': int(application.fraud_score * 100),
        'text_authenticity_percentage': int((fraud_log.text_authenticity_score if fraud_log else 0) * 100),
        'organization_legitimacy_percentage': int((fraud_log.organization_legitimacy_score if fraud_log else 0) * 100),
        'award_amount_percentage': int((fraud_log.award_amount_reasonableness_score if fraud_log else 0) * 100),
        'completeness_percentage': int((fraud_log.completeness_score if fraud_log else 0) * 100),
    }
    
    return render(request, 'applications/submission_detail.html', context)
