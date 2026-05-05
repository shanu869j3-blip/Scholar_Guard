"""
Scholarship data schema and validation.
Defines structure of extracted scholarship information.
"""
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
from datetime import datetime
from decimal import Decimal


@dataclass
class ScholarshipDetails:
    """Structured scholarship information extracted from PDF."""
    
    scholarship_name: Optional[str] = None
    organization: Optional[str] = None
    award_amount: Optional[str] = None
    currency: str = 'USD'
    deadline: Optional[str] = None
    eligibility_criteria: List[str] = None
    fields_of_study: List[str] = None
    minimum_grade: Optional[str] = None
    essay_required: bool = False
    contact_email: Optional[str] = None
    contact_website: Optional[str] = None
    
    def __post_init__(self):
        """Initialize list fields."""
        if self.eligibility_criteria is None:
            self.eligibility_criteria = []
        if self.fields_of_study is None:
            self.fields_of_study = []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def completeness_score(self) -> float:
        """
        Calculate how complete the extracted data is.
        Returns 0.0 to 1.0
        """
        essential_fields = [
            self.scholarship_name,
            self.organization,
            self.award_amount,
            self.deadline,
        ]
        
        filled = sum(1 for field in essential_fields if field)
        return round(filled / len(essential_fields), 2)
    
    def is_valid(self) -> bool:
        """Check if scholarship has minimum required fields."""
        return bool(
            self.scholarship_name and
            self.organization and
            self.award_amount and
            self.deadline
        )


class ScholarshipValidator:
    """Validate extracted scholarship information."""
    
    @staticmethod
    def validate_award_amount(amount: str) -> bool:
        """Check if award amount looks reasonable."""
        try:
            # Remove currency symbols and commas
            cleaned = amount.replace('$', '').replace(',', '').replace('₹', '').strip()
            value = float(cleaned)
            # Check if amount is reasonable (between 100 and 1,000,000)
            return 100 <= value <= 1000000
        except (ValueError, AttributeError):
            return False
    
    @staticmethod
    def validate_organization_name(org: str) -> bool:
        """Check if organization name looks legitimate."""
        if not org or len(org) < 3:
            return False
        # Organization name should have at least 3 characters
        # Should not be all numbers
        return not org.isdigit()
    
    @staticmethod
    def validate_email(email: str) -> bool:
        """Check if email format is valid."""
        if not email:
            return False
        # Simple email validation
        return '@' in email and '.' in email.split('@')[-1]
    
    @staticmethod
    def validate_deadline(deadline: str) -> bool:
        """Check if deadline looks like a date."""
        if not deadline:
            return False
        # Should contain numbers and month name or numbers
        has_numbers = any(c.isdigit() for c in deadline)
        has_month = any(month in deadline.lower() for month in 
                       ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
                        'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])
        return has_numbers and (has_month or deadline.count('/') >= 1)
    
    @classmethod
    def validate_scholarship(cls, details: ScholarshipDetails) -> Dict[str, bool]:
        """
        Validate all fields of a scholarship.
        
        Returns:
            Dictionary with field validation results
        """
        return {
            'scholarship_name': bool(details.scholarship_name),
            'organization': cls.validate_organization_name(details.organization),
            'award_amount': cls.validate_award_amount(details.award_amount),
            'deadline': cls.validate_deadline(details.deadline),
            'has_contact': bool(details.contact_email or details.contact_website),
        }


class FraudRiskAssessment:
    """Assess fraud risk based on extracted scholarship data."""
    
    # Known legitimate scholarship organizations (can be expanded)
    KNOWN_LEGITIMATE_ORGS = {
        'college', 'university', 'foundation', 'government',
        'committee', 'council', 'board', 'ministry', 'department',
        'trust', 'charity', 'institute', 'association'
    }
    
    @staticmethod
    def assess_text_authenticity(text: str) -> float:
        """
        Assess how authentic the text appears.
        Returns 0.0 (high fraud risk) to 1.0 (low fraud risk)
        
        Checks:
        - Professional language
        - Complete sentences
        - Proper formatting
        - Specific details
        """
        risk_score = 0.5  # Start at neutral
        
        # Check text length (longer = more likely legitimate)
        if len(text) > 1000:
            risk_score += 0.1
        
        # Check for professional terms
        professional_terms = ['applicant', 'criteria', 'eligibility', 'requirement',
                            'deadline', 'award', 'candidate', 'institution']
        pro_term_count = sum(1 for term in professional_terms if term in text.lower())
        if pro_term_count >= 3:
            risk_score += 0.15
        
        # Check for suspicious spam terms
        spam_terms = ['click here', 'limited time', 'winner', 'guaranteed',
                     'claim now', 'act now', 'urgent']
        spam_count = sum(1 for term in spam_terms if term in text.lower())
        if spam_count > 0:
            risk_score -= 0.2 * spam_count
        
        # Check grammar/spelling (very basic)
        # Count uppercase words (could indicate spam)
        words = text.split()
        all_caps = sum(1 for w in words if len(w) > 2 and w.isupper())
        if all_caps / max(len(words), 1) > 0.3:
            risk_score -= 0.15
        
        return max(0.0, min(1.0, risk_score))
    
    @staticmethod
    def assess_organization_legitimacy(org_name: str) -> float:
        """
        Assess if organization name looks legitimate.
        Returns 0.0 to 1.0 (higher = more legitimate)
        """
        if not org_name:
            return 0.0
        
        score = 0.5
        
        # Check if it contains known legitimate types
        for org_type in FraudRiskAssessment.KNOWN_LEGITIMATE_ORGS:
            if org_type in org_name.lower():
                score += 0.2
                break
        
        # Check length (too short or too long is suspicious)
        if 5 < len(org_name) < 100:
            score += 0.1
        
        return min(1.0, score)
    
    @staticmethod
    def assess_award_amount_reasonableness(amount: str, currency: str = 'USD') -> float:
        """
        Assess if award amount is reasonable.
        Returns 0.0 to 1.0 (higher = more reasonable)
        """
        try:
            cleaned = amount.replace('$', '').replace(',', '').replace('₹', '').strip()
            value = float(cleaned)
            
            # Define reasonable ranges by currency
            ranges = {
                'USD': (500, 100000),
                'EUR': (500, 100000),
                'GBP': (400, 80000),
                'INR': (25000, 2000000),
            }
            
            min_val, max_val = ranges.get(currency, (500, 100000))
            
            if min_val <= value <= max_val:
                return 1.0
            elif value < min_val:
                return 0.3
            else:
                return 0.2
        except (ValueError, AttributeError):
            return 0.0
    
    @classmethod
    def calculate_fraud_risk(cls, details: ScholarshipDetails, text: str) -> Dict[str, Any]:
        """
        Calculate overall fraud risk.
        
        Returns:
            Dictionary with risk assessment details
        """
        completeness = details.completeness_score()
        text_auth = cls.assess_text_authenticity(text)
        org_legit = cls.assess_organization_legitimacy(details.organization)
        amount_reason = cls.assess_award_amount_reasonableness(
            details.award_amount,
            details.currency
        )
        
        # Calculate weighted fraud risk (inverted from legitimacy scores)
        weights = {
            'completeness': 0.2,
            'text_authenticity': 0.3,
            'organization_legitimacy': 0.25,
            'award_amount_reasonableness': 0.25,
        }
        
        fraud_risk = 1.0 - (
            completeness * weights['completeness'] +
            text_auth * weights['text_authenticity'] +
            org_legit * weights['organization_legitimacy'] +
            amount_reason * weights['award_amount_reasonableness']
        )
        
        # Classify risk level
        if fraud_risk < 0.3:
            risk_level = 'LOW'
        elif fraud_risk < 0.6:
            risk_level = 'MEDIUM'
        else:
            risk_level = 'HIGH'
        
        return {
            'fraud_risk_score': round(fraud_risk, 4),  # 0.0 = genuine, 1.0 = fake
            'risk_level': risk_level,
            'confidence': round((completeness + text_auth + org_legit + amount_reason) / 4, 2),
            'completeness_score': completeness,
            'text_authenticity_score': text_auth,
            'organization_legitimacy_score': org_legit,
            'award_amount_reasonableness': amount_reason,
        }
