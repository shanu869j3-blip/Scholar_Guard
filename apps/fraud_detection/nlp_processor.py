"""
Advanced NLP-based extraction of scholarship details from text.
Uses spaCy for NER, transformers for semantic understanding, and pattern matching.
"""
import json
import re
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Lazy loading for heavy dependencies
_nlp_model = None
_transformer_model = None
_tokenizer = None


def _load_spacy_model():
    """Lazy load spaCy model."""
    global _nlp_model
    if _nlp_model is None:
        try:
            import spacy
            _nlp_model = spacy.load("en_core_web_sm")
        except Exception as e:
            logger.warning(f"Could not load spaCy model: {e}")
            _nlp_model = False
    return _nlp_model if _nlp_model else None


def _load_transformer_models():
    """Lazy load transformer models for semantic analysis."""
    global _transformer_model, _tokenizer
    if _transformer_model is None:
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            
            # Using a lightweight model for fraud detection
            model_name = "distilroberta-base"
            _tokenizer = AutoTokenizer.from_pretrained(model_name)
            _transformer_model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=3  # genuine, suspicious, fake
            )
        except Exception as e:
            logger.warning(f"Could not load transformer models: {e}")
            _transformer_model = False
            _tokenizer = False
    
    return (_transformer_model if _transformer_model else None, 
            _tokenizer if _tokenizer else None)


class AdvancedScholarshipExtractor:
    """
    Extract structured scholarship information from unstructured text.
    Uses multiple NLP techniques: regex, spaCy NER, transformers, and domain heuristics.
    """
    
    def __init__(self, use_transformers=False):
        """
        Initialize extractor with optional transformer support.
        
        Args:
            use_transformers: Enable transformer-based semantic analysis
        """
        self.nlp = _load_spacy_model()
        self.use_transformers = use_transformers
        if use_transformers:
            self.transformer_model, self.tokenizer = _load_transformer_models()
        else:
            self.transformer_model = None
            self.tokenizer = None
    
    def extract(self, text: str) -> Dict[str, Any]:
        """
        Extract scholarship details from text using multiple techniques.
        
        Args:
            text: Scholarship PDF text content
            
        Returns:
            Dictionary with extracted scholarship details and confidence scores
        """
        # Normalize text
        text = self._normalize_text(text)
        
        # Extract all fields
        result = {
            'scholarship_name': self._extract_scholarship_name(text),
            'organization': self._extract_organization(text),
            'award_amount': self._extract_award_amount(text),
            'currency': self._extract_currency(text),
            'deadline': self._extract_deadline(text),
            'eligibility_criteria': self._extract_eligibility(text),
            'fields_of_study': self._extract_fields_of_study(text),
            'grade_requirement': self._extract_grade_requirement(text),
            'gpa_requirement': self._extract_gpa_requirement(text),
            'essay_required': self._check_essay_requirement(text),
            'submission_requirements': self._extract_submission_requirements(text),
            'contact_email': self._extract_email(text),
            'contact_phone': self._extract_phone(text),
            'website': self._extract_website(text),
            'key_benefits': self._extract_key_benefits(text),
            'raw_text_length': len(text),
            'text_quality_score': self._assess_text_quality(text),
            'language_quality_score': self._assess_language_quality(text),
            'field_completion_score': self._calculate_field_completion(result if 'result' in locals() else {}),
        }
        
        return result
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for better processing."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Standardize currency symbols
        text = text.replace('Rs.', '₹').replace('Rs', '₹')
        return text.strip()
    
    def _extract_scholarship_name(self, text: str) -> Optional[str]:
        """Extract scholarship name using multiple strategies."""
        patterns = [
            # Pattern 1: "The X Scholarship"
            r'(?:the\s+)?([A-Z][A-Za-z\s&\-\.]+?)\s+(?:scholarship|grant|award|fellowship)',
            # Pattern 2: Beginning of document (title-like)
            r'^([A-Z][A-Za-z0-9\s&\-\.]+?)[\n\r]',
            # Pattern 3: Quoted scholarships
            r'["\']([A-Za-z\s&\-]+?)["\'](?:\s+(?:scholarship|grant))?',
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                name = match.group(1).strip()
                if 5 < len(name) < 200 and not self._is_common_word(name):
                    return name
        
        # Fallback: Use spaCy NER to find proper nouns
        if self.nlp:
            try:
                doc = self.nlp(text[:2000])
                for ent in doc.ents:
                    if ent.label_ in ['PRODUCT', 'ORG', 'GPE'] and 'scholarship' in text.lower():
                        if 'scholarship' in ent.text.lower() or len(ent.text) > 10:
                            return ent.text
            except:
                pass
        
        return None
    
    def _extract_organization(self, text: str) -> Optional[str]:
        """Extract issuing organization."""
        patterns = [
            # Pattern 1: "offered by X"
            r'(?:offered|provided|awarded|given|administered)\s+(?:by|from|through)\s+([A-Za-z\s&,\.]+?)(?:\.|,|\n|$)',
            # Pattern 2: "organization/institution: X"
            r'(?:issuer|organization|institution|university|college|foundation|trust)\s*[:\-]\s*([A-Za-z\s&,\.]+?)(?:\.|,|\n)',
            # Pattern 3: Common org name patterns
            r'(?:https?://)?(?:www\.)?([A-Za-z0-9\s&\-]+?)\.(?:org|com|edu|gov)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                org = match.group(1).strip()
                if 3 < len(org) < 300:
                    return org
        
        # Use spaCy NER as fallback
        if self.nlp:
            try:
                doc = self.nlp(text[:1500])
                orgs = [ent.text for ent in doc.ents if ent.label_ == 'ORG']
                if orgs:
                    return orgs[0]
            except:
                pass
        
        return None
    
    def _extract_award_amount(self, text: str) -> Optional[str]:
        """Extract award amount with improved pattern matching."""
        patterns = [
            # "$X" format
            r'\$\s*([0-9]{1,3}(?:,?[0-9]{3})*(?:\.[0-9]{2})?)',
            # "amount: $X" or "award: $X"
            r'(?:amount|award|prize|grant)[\s:\-]*\$?\s*([0-9]{1,3}(?:,?[0-9]{3})*(?:\.[0-9]{2})?)',
            # "up to $X"
            r'(?:up\s+to|upto|maximum|max)[\s:\-]*\$?\s*([0-9]{1,3}(?:,?[0-9]{3})*)',
            # "₹X" or "Rs X" format
            r'(?:₹|Rs\.?)\s*([0-9]{1,3}(?:,?[0-9]{3})*)',
            # "X USD/USD X" format
            r'([0-9]{1,3}(?:,?[0-9]{3})*)\s*(?:USD|EUR|GBP|INR)',
        ]
        
        largest_amount = None
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                amount_str = match.group(1).replace(',', '')
                try:
                    amount = float(amount_str)
                    if amount > 0:  # Valid amount
                        if largest_amount is None or amount > float(largest_amount):
                            largest_amount = amount_str
                except ValueError:
                    continue
        
        return largest_amount
    
    def _extract_currency(self, text: str) -> str:
        """Extract currency type from text."""
        currency_patterns = {
            'USD': [r'\$', r'\busd\b', r'\bdollars?\b'],
            'EUR': [r'€', r'\beur\b', r'\beuros?\b'],
            'GBP': [r'£', r'\bgbp\b', r'\bpounds?\b'],
            'INR': [r'₹', r'\bins\b', r'\brupees?\b', r'\brs\.?\b'],
            'CAD': [r'\bcad\b', r'\bcanadian\s+dollars?\b'],
            'AUD': [r'\baud\b', r'\baustralian\s+dollars?\b'],
        }
        
        text_lower = text.lower()
        for currency, patterns in currency_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return currency
        
        return 'USD'  # Default
    
    def _extract_deadline(self, text: str) -> Optional[str]:
        """Extract application deadline."""
        patterns = [
            # Date patterns
            r'(?:deadline|due\s+date|closes?|application\s+closes?)\s*[:\-]?\s*([A-Za-z]+\s+\d{1,2},?\s+\d{4})',
            # DD/MM/YYYY or MM/DD/YYYY
            r'(?:deadline|due\s+date|closes?)\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            # "by Month DD, YYYY"
            r'(?:by|before|until|on)\s+([A-Za-z]+\s+\d{1,2},?\s+\d{4})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        return None
    
    def _extract_eligibility(self, text: str) -> List[str]:
        """Extract eligibility criteria using sentence extraction."""
        # Find sentences containing eligibility keywords
        keywords = ['eligible', 'eligible for', 'requirements', 'criteria', 'must', 'should', 
                   'must be', 'applicants', 'qualifications', 'who can apply']
        
        sentences = re.split(r'[.!?]+', text)
        eligibility_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if any(keyword in sentence.lower() for keyword in keywords):
                # Clean up sentence
                sentence = re.sub(r'^[\s\-\•\*]+', '', sentence).strip()
                if 10 < len(sentence) < 500:
                    eligibility_sentences.append(sentence)
        
        return eligibility_sentences[:8]  # Return top 8 criteria
    
    def _extract_fields_of_study(self, text: str) -> List[str]:
        """Extract fields of study the scholarship covers."""
        # Extended field of study list
        fields_dict = {
            'engineering': ['engineering', 'mechanical', 'electrical', 'civil', 'chemical', 'software'],
            'medicine': ['medicine', 'medical', 'doctor', 'physician', 'healthcare'],
            'business': ['business', 'mba', 'commerce', 'accounting', 'finance'],
            'technology': ['computer science', 'it', 'technology', 'programming', 'ai', 'machine learning'],
            'science': ['science', 'biology', 'chemistry', 'physics', 'research'],
            'arts': ['arts', 'liberal arts', 'humanities', 'literature'],
            'law': ['law', 'legal', 'jd', 'attorney'],
            'nursing': ['nursing', 'nurse', 'rn', 'healthcare'],
            'agriculture': ['agriculture', 'farming', 'agri'],
            'education': ['education', 'teaching', 'teacher training'],
        }
        
        text_lower = text.lower()
        found_fields = []
        
        for field_name, keywords in fields_dict.items():
            for keyword in keywords:
                if re.search(r'\b' + keyword + r'\b', text_lower):
                    if field_name.title() not in found_fields:
                        found_fields.append(field_name.title())
                    break
        
        return found_fields
    
    def _extract_grade_requirement(self, text: str) -> Optional[str]:
        """Extract minimum grade/percentage requirement."""
        patterns = [
            # "Grade: X%" or "Minimum Grade: X%"
            r'(?:minimum\s+)?grade[\s:\-]*([0-9]{1,3})%?',
            # "Score: X or above"
            r'(?:minimum\s+)?(?:score|marks)[\s:\-]*([0-9]{1,3})',
            # "X% or higher"
            r'([0-9]{1,3})%\s+(?:or\s+higher|above)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1) + '%'
        
        return None
    
    def _extract_gpa_requirement(self, text: str) -> Optional[str]:
        """Extract GPA requirement (usually 0-4.0 scale)."""
        patterns = [
            r'(?:minimum\s+)?(?:gpa|cgpa)[\s:\-]*([0-3](?:\.[0-9]{1,2})?)',
            r'gpa\s+(?:of\s+)?([0-3](?:\.[0-9]{1,2})?)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                gpa = match.group(1)
                try:
                    gpa_float = float(gpa)
                    if 0 <= gpa_float <= 4.0:
                        return gpa
                except ValueError:
                    pass
        
        return None
    
    def _check_essay_requirement(self, text: str) -> bool:
        """Check if essay or personal statement is required."""
        patterns = [
            r'essay', r'statement\s+of\s+purpose', r'personal\s+statement', 
            r'motivation\s+letter', r'cover\s+letter', r'500\s+word'
        ]
        
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        
        return False
    
    def _extract_submission_requirements(self, text: str) -> List[str]:
        """Extract what documents/information are required for submission."""
        requirements = []
        keywords = {
            'transcript': ['transcript', 'academic record', 'grades'],
            'recommendation letter': ['recommendation letter', 'reference letter', 'lor'],
            'essay': ['essay', 'statement of purpose', 'personal statement'],
            'resume': ['resume', 'cv', 'curriculum vitae'],
            'proof of enrollment': ['proof of enrollment', 'enrollment certificate'],
            'financial aid form': ['fafsa', 'financial aid form'],
        }
        
        text_lower = text.lower()
        for req_name, keywords_list in keywords.items():
            for keyword in keywords_list:
                if re.search(r'\b' + keyword + r'\b', text_lower):
                    if req_name not in requirements:
                        requirements.append(req_name)
                    break
        
        return requirements
    
    def _extract_email(self, text: str) -> Optional[str]:
        """Extract contact email."""
        match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
        return match.group(0) if match else None
    
    def _extract_phone(self, text: str) -> Optional[str]:
        """Extract phone number."""
        # International format
        match = re.search(r'[\+]?[0-9]{1,4}[-\s]?[0-9]{1,4}[-\s]?[0-9]{1,4}[-\s]?[0-9]{1,9}', text)
        return match.group(0) if match else None
    
    def _extract_website(self, text: str) -> Optional[str]:
        """Extract website URL."""
        # First try http/https
        match = re.search(r'https?://[^\s]+', text)
        if match:
            return match.group(0)
        
        # Then try www
        match = re.search(r'www\.[^\s]+', text)
        if match:
            return 'https://' + match.group(0)
        
        return None
    
    def _extract_key_benefits(self, text: str) -> List[str]:
        """Extract key benefits of the scholarship."""
        keywords = ['covers', 'includes', 'provides', 'grant', 'fund', 'tuition', 'living expenses', 
                   'travel', 'books', 'fees', 'paid', 'award']
        
        sentences = re.split(r'[.!?]+', text)
        benefits = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if any(keyword in sentence.lower() for keyword in keywords):
                if 10 < len(sentence) < 400:
                    benefits.append(sentence)
        
        return benefits[:5]
    
    def _assess_text_quality(self, text: str) -> float:
        """Assess overall quality of extracted text (0-1)."""
        # Check for reasonable length
        length_score = min(len(text) / 2000, 1.0)
        
        # Check for common words
        common_words = len([w for w in text.lower().split() if len(w) > 3])
        word_score = min(common_words / 200, 1.0)
        
        # Check for structure (periods, newlines)
        structure_score = min((text.count('.') + text.count('\n')) / 10, 1.0)
        
        return round((length_score + word_score + structure_score) / 3, 2)
    
    def _assess_language_quality(self, text: str) -> float:
        """Assess language quality (grammar, professionalism) - 0-1."""
        # Simple heuristics
        score = 0.7  # Base score
        
        # Check for professional language
        professional_words = ['award', 'merit', 'academic', 'achievement', 'excellence', 'select']
        if sum(1 for word in professional_words if word in text.lower()) > 2:
            score += 0.1
        
        # Check for suspicious language
        suspicious_words = ['free money', 'no effort', 'guaranteed', 'nigerian prince']
        if any(word in text.lower() for word in suspicious_words):
            score -= 0.3
        
        # Check spelling errors (simple heuristic)
        common_misspellings = {'receieve': 'receive', 'occured': 'occurred', 'seperate': 'separate'}
        errors = sum(1 for wrong in common_misspellings.keys() if wrong in text.lower())
        score -= errors * 0.05
        
        return max(0.0, min(score, 1.0))
    
    def _calculate_field_completion(self, extracted_data: Dict) -> float:
        """Calculate what percentage of important fields were extracted."""
        important_fields = [
            'scholarship_name', 'organization', 'award_amount', 'deadline',
            'eligibility_criteria', 'contact_email'
        ]
        
        found_count = sum(1 for field in important_fields if extracted_data.get(field))
        return round(found_count / len(important_fields), 2)
    
    def _is_common_word(self, text: str) -> bool:
        """Check if text is a common word (not a proper noun)."""
        common_words = {'the', 'and', 'or', 'for', 'is', 'are', 'this', 'that', 'scholarship'}
        return text.lower() in common_words


def extract_scholarship_details(text: str, use_transformers: bool = False) -> Dict[str, Any]:
    """
    Convenience function to extract scholarship details.
    
    Args:
        text: Scholarship PDF text
        use_transformers: Enable transformer-based analysis
        
    Returns:
        Dictionary with extracted details
    """
    extractor = AdvancedScholarshipExtractor(use_transformers=use_transformers)
    return extractor.extract(text)


# Backward compatibility
def extract_scholarship_details_simple(text: str) -> Dict[str, Any]:
    """Legacy function for backward compatibility."""
    return extract_scholarship_details(text, use_transformers=False)
