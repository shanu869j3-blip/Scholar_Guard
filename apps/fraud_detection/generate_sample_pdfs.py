"""
Generate sample scholarship PDFs for testing and demonstration.
Creates realistic legitimate and fraudulent scholarship documents.
"""
import random
from pathlib import Path
from typing import List, Optional

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


class ScholarshipPDFGenerator:
    """Generate sample scholarship PDFs for testing."""
    
    # Sample legitimate scholarship data
    LEGITIMATE_SCHOLARSHIPS = [
        {
            'title': 'Merit Excellence Scholarship 2026',
            'organization': 'Global Educational Foundation',
            'amount': '$15,000',
            'currency': 'USD',
            'deadline': 'March 31, 2026',
            'eligibility': [
                'Current undergraduate student',
                'Minimum GPA: 3.5',
                'Demonstrated financial need',
                'U.S. Citizen or Permanent Resident',
                'Full-time enrollment status'
            ],
            'fields': 'All STEM fields, Business, Liberal Arts',
            'requirements': [
                'Completed application form',
                'Official academic transcript',
                'Two letters of recommendation',
                '500-word essay on leadership',
                'FAFSA confirmation'
            ],
            'contact': 'scholarships@geducation.org',
            'website': 'https://www.globaledufoundation.org/scholarships',
            'description': '''The Merit Excellence Scholarship recognizes outstanding academic achievement and leadership potential in undergraduate students. This prestigious award is designed to support talented individuals who demonstrate commitment to their field of study and community service.
            
Requirements:
- Maintain minimum GPA throughout award period
- Complete at least 12 credit hours per semester
- Participate in mentorship program
- Submit annual progress report

This scholarship is fully funded by the Global Educational Foundation and does not require repayment. Recipients are notified within 4 weeks of application deadline.'''
        },
        {
            'title': 'Women in Technology Scholarship',
            'organization': 'Tech Diversity Initiative',
            'amount': '$20,000 per year',
            'currency': 'USD',
            'deadline': 'April 30, 2026',
            'eligibility': [
                'Identify as a woman',
                'Majoring in Computer Science, Engineering, or related field',
                'High school or college student',
                'Commitment to mentoring other women in tech'
            ],
            'fields': 'Computer Science, Software Engineering, IT, Computer Engineering',
            'requirements': [
                'Online application',
                'Academic transcripts',
                'Essay: Women in Technology',
                'Portfolio of technical work (GitHub, projects)',
                'Reference letter from academic advisor'
            ],
            'contact': 'apply@techdivinit.org',
            'website': 'https://www.techdivenity.org',
            'description': '''The Women in Technology Scholarship aims to increase representation of women in technology careers. We support exceptional female students pursuing degrees in computer science and engineering fields.

Award Benefits:
- $20,000 annual scholarship
- Access to exclusive mentorship program
- Internship opportunities with partner companies
- Network with female technology leaders

Our mission is to empower the next generation of female technologists.'''
        }
    ]
    
    # Fraudulent scholarship templates
    FRAUDULENT_SCHOLARSHIPS = [
        {
            'title': 'URGENT: FREE $25,000 SCHOLARSHIP - NO ESSAY REQUIRED!!!',
            'organization': 'International Grant Services LLC',
            'amount': '$25,000 GUARANTEED',
            'currency': 'USD',
            'deadline': 'LIMITED TIME OFFER - APPLY NOW',
            'eligibility': [
                'Anyone can apply!',
                'No credit checks',
                'No essay required',
                'Get money FAST'
            ],
            'fields': 'All fields',
            'requirements': [
                'Send $99 processing fee via Western Union',
                'Provide credit card for verification',
                'Click here to apply'
            ],
            'contact': 'apply@scholarships-grants-money.biz',
            'website': 'https://get-free-scholarship-now.tk',
            'description': '''DON'T MISS OUT! We have FREE MONEY for YOU!

CONGRATULATIONS! You have been selected as a recipient of the International Grants and Scholarships Program. This is a REAL opportunity to get $25,000 with NO EFFORT!

No credit check needed!
No essay needed!
No experience needed!
NO WORK REQUIRED!

How to Apply:
1. Send $99 processing fee to secure your grant
2. Click here to complete the application
3. Receive your funds within 24 hours!

URGENT: Limited spots available! Act now before it's too late!
Only 5 scholarships remaining for today!

WARNING: This is a time-sensitive offer. Apply immediately!

Contact: Dr. John Smith (Ph.D.)
International Grant Services LLC
scholarships-grants-money.biz

P.S. - Tell your friends and family! Earn referral bonuses!'''
        },
        {
            'title': 'Nigerian Prince Educational Trust Fund',
            'organization': 'His Royal Highness Scholarships',
            'amount': 'Variable - up to $500,000',
            'currency': 'USD',
            'deadline': 'Immediate',
            'eligibility': [
                'All ages and backgrounds welcome',
                'No academic requirements',
                'International applications accepted'
            ],
            'fields': 'Any field of study',
            'requirements': [
                'Send bank account details',
                'Transfer $5,000 registration fee',
                'Provide personal identification'
            ],
            'contact': 'royalscholarship@nigerianprince.com',
            'website': 'https://nigerian-scholarships-now.ml',
            'description': '''DEAR PROSPECTIVE SCHOLAR,

I am pleased to notify you that your email address has been randomly selected by our computer system from over 500,000 entries as a beneficiary of this charitable educational program.

As His Royal Highness Scholarships, we are pleased to offer you a FULLY SPONSORED EDUCATIONAL PACKAGE worth up to $500,000 USD.

This is a legitimate opportunity. No joke. No spam.

QUICK PROCESS:
1. Reply with your full details
2. Send $5000 processing fee immediately
3. Receive scholarship transfer within 24 hours

Contact our scholarship committee immediately to secure your place.

Regards,
Dr. Emmanuel Okafor
Director of Educational Services
His Royal Highness Scholarships Foundation

P.S. - This is your lucky day! Act immediately!'''
        }
    ]
    
    def __init__(self, output_dir: Optional[Path] = None):
        """Initialize PDF generator."""
        if output_dir is None:
            output_dir = Path(__file__).parent.parent.parent / 'test_media' / 'sample_scholarships'
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def _create_styles(self):
        """Create document styles."""
        styles = getSampleStyleSheet()
        
        styles.add(ParagraphStyle(
            name='ScholarshipTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#003366'),
            spaceAfter=12,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        ))
        
        styles.add(ParagraphStyle(
            name='ScholarshipSubtitle',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#666666'),
            spaceAfter=6,
            alignment=TA_CENTER
        ))
        
        styles.add(ParagraphStyle(
            name='ScholarshipBody',
            parent=styles['BodyText'],
            fontSize=11,
            alignment=TA_JUSTIFY,
            spaceAfter=6
        ))
        
        return styles
    
    def generate_legitimate_pdf(self, scholarship: dict, filename: str) -> Path:
        """Generate a legitimate-looking scholarship PDF."""
        filepath = self.output_dir / filename
        
        doc = SimpleDocTemplate(
            str(filepath),
            pagesize=letter,
            rightMargin=0.75*inch,
            leftMargin=0.75*inch,
            topMargin=0.75*inch,
            bottomMargin=0.75*inch
        )
        
        styles = self._create_styles()
        story = []
        
        # Title
        story.append(Paragraph(scholarship['title'], styles['ScholarshipTitle']))
        story.append(Paragraph(f"Offered by: {scholarship['organization']}", styles['ScholarshipSubtitle']))
        story.append(Spacer(1, 0.3*inch))
        
        # Key Information Table
        key_info = [
            ['Award Amount', scholarship['amount']],
            ['Deadline', scholarship['deadline']],
            ['Contact', scholarship['contact']],
            ['Website', scholarship['website']]
        ]
        
        table = Table(key_info, colWidths=[2*inch, 4*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8F4F8')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        story.append(table)
        story.append(Spacer(1, 0.2*inch))
        
        # Description
        story.append(Paragraph('<b>Program Description</b>', styles['Heading2']))
        story.append(Paragraph(scholarship['description'], styles['ScholarshipBody']))
        story.append(Spacer(1, 0.2*inch))
        
        # Eligibility
        story.append(Paragraph('<b>Eligibility Requirements:</b>', styles['Heading3']))
        for item in scholarship['eligibility']:
            story.append(Paragraph(f"• {item}", styles['ScholarshipBody']))
        story.append(Spacer(1, 0.2*inch))
        
        # Fields of Study
        story.append(Paragraph(f'<b>Fields of Study:</b> {scholarship["fields"]}', styles['ScholarshipBody']))
        story.append(Spacer(1, 0.2*inch))
        
        # Requirements
        story.append(Paragraph('<b>Application Requirements:</b>', styles['Heading3']))
        for item in scholarship['requirements']:
            story.append(Paragraph(f"• {item}", styles['ScholarshipBody']))
        
        doc.build(story)
        return filepath
    
    def generate_fraudulent_pdf(self, scholarship: dict, filename: str) -> Path:
        """Generate a fraudulent-looking scholarship PDF."""
        filepath = self.output_dir / filename
        
        doc = SimpleDocTemplate(
            str(filepath),
            pagesize=letter,
            rightMargin=0.5*inch,
            leftMargin=0.5*inch,
            topMargin=0.5*inch,
            bottomMargin=0.5*inch
        )
        
        styles = self._create_styles()
        story = []
        
        # Flashy title
        story.append(Paragraph(scholarship['title'], styles['ScholarshipTitle']))
        story.append(Spacer(1, 0.1*inch))
        
        # Quick info
        quick_table = [
            [scholarship['amount'], 'GUARANTEED!', scholarship['deadline']]
        ]
        
        table = Table(quick_table)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#FFFF00')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.red),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 2, colors.red)
        ]))
        story.append(table)
        story.append(Spacer(1, 0.2*inch))
        
        # Description
        story.append(Paragraph(scholarship['description'], styles['ScholarshipBody']))
        story.append(Spacer(1, 0.2*inch))
        
        # Contact
        story.append(Paragraph(
            f'<b>APPLY NOW!</b> Contact: {scholarship["contact"]}',
            styles['Heading3']
        ))
        
        doc.build(story)
        return filepath
    
    def generate_test_pdfs(self, num_legitimate: int = 3, num_fraudulent: int = 2) -> dict:
        """
        Generate sample PDFs for testing.
        
        Returns:
            Dict with paths to generated PDFs
        """
        results = {'legitimate': [], 'fraudulent': []}
        
        # Generate legitimate scholarships
        for i in range(min(num_legitimate, len(self.LEGITIMATE_SCHOLARSHIPS))):
            scholarship = self.LEGITIMATE_SCHOLARSHIPS[i]
            filename = f"legitimate_scholarship_{i+1}.pdf"
            path = self.generate_legitimate_pdf(scholarship, filename)
            results['legitimate'].append(path)
            print(f"Generated: {path}")
        
        # Generate fraudulent scholarships
        for i in range(min(num_fraudulent, len(self.FRAUDULENT_SCHOLARSHIPS))):
            scholarship = self.FRAUDULENT_SCHOLARSHIPS[i]
            filename = f"fraudulent_scholarship_{i+1}.pdf"
            path = self.generate_fraudulent_pdf(scholarship, filename)
            results['fraudulent'].append(path)
            print(f"Generated: {path}")
        
        return results


def generate_sample_pdfs(
    output_dir: Optional[Path] = None,
    num_legitimate: int = 3,
    num_fraudulent: int = 2
) -> dict:
    """
    Generate sample scholarship PDFs for testing.
    
    Args:
        output_dir: Directory to save PDFs
        num_legitimate: Number of legitimate PDFs to generate
        num_fraudulent: Number of fraudulent PDFs to generate
        
    Returns:
        Dictionary with paths to generated PDFs
    """
    generator = ScholarshipPDFGenerator(output_dir=output_dir)
    return generator.generate_test_pdfs(
        num_legitimate=num_legitimate,
        num_fraudulent=num_fraudulent
    )


if __name__ == '__main__':
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Generating sample scholarship PDFs...")
    results = generate_sample_pdfs(
        num_legitimate=3,
        num_fraudulent=2
    )
    
    print("\n" + "="*60)
    print("GENERATED SAMPLE PDFS")
    print("="*60)
    print(f"\nLegitimate Scholarships: {len(results['legitimate'])}")
    for path in results['legitimate']:
        print(f"  - {path}")
    
    print(f"\nFraudulent Scholarships: {len(results['fraudulent'])}")
    for path in results['fraudulent']:
        print(f"  - {path}")
    
    print("\n" + "="*60)
    print("Sample PDFs ready for testing!")
    print("="*60)
