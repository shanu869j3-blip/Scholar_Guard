# ScholarGuard AI - Refactored for PDF Scholarship Fraud Detection

## What Changed

This project has been completely refactored from an **applicant-based form submission system** to an **automatic scholarship PDF fraud detection system**.

### Previous System (Form-Based)
- Applicants manually filled out forms with personal details (name, DOB, Aadhaar, bank account, etc.)
- Uploaded 4 separate document types (identity, income, academic, bank)
- System performed OCR, duplicate checking, and fraud scoring
- Focused on detecting fraud in applicant submissions

### New System (PDF-Based)
- University/firm employees upload scholarship PDF files directly
- System automatically extracts scholarship details using NLP
- Advanced fraud detection using text authenticity analysis
- Real-world focused: detects fake/suspicious scholarship documents
- No personal applicant information required

---

## Key Architecture Changes

### Database Models

#### Old: `Application`
- Fields: full_name, dob, email, phone, aadhaar_number, bank_account, address, annual_income, academic_percentage
- Relationships: Many documents (identity, income, academic, bank)

#### New: `Application`
- Fields: organization_name, scholarship_pdf, extracted_details (JSON), raw_text, fraud_score, risk_level
- Relationships: One PDF, One FraudDetectionLog
- Purpose: Store scholarship PDF submissions and detection results

#### New: `FraudDetectionLog`
- Stores detailed fraud detection analysis results
- Tracks individual component scores (text authenticity, org legitimacy, amount reasonableness, completeness)
- Provides breakdown of how fraud risk was calculated

#### Old: `FraudFlag` → New: `ScholarshipRedFlag`
- Changed from applicant-centric flags (duplicate phone, Aadhaar) to scholarship-centric flags
- New flag types: missing_details, suspicious_organization, unrealistic_amount, poor_grammar, spam_content, etc.

### Processing Pipeline

```
PDF Upload → Text Extraction → NLP Processing → Feature Extraction
                                                        ↓
                                                 ML Fraud Detection
                                                        ↓
                                                 Risk Assessment
                                                        ↓
                                                 Display Results
```

### New Modules

1. **pdf_extraction.py**
   - Extract text from PDF files using PyPDF2
   - Preprocess and clean text
   - Extract emails, URLs, phone numbers, dates, amounts

2. **nlp_processor.py**
   - ScholarshipExtractor class using spaCy NER
   - Extracts: scholarship name, organization, award amount, deadline, eligibility, fields of study, etc.
   - Pattern-based extraction for structured data

3. **scholarship_schema.py**
   - ScholarshipDetails dataclass: represents extracted data
   - ScholarshipValidator: validates extracted fields
   - FraudRiskAssessment: calculates fraud risk based on text authenticity, org legitimacy, amount reasonableness, data completeness

---

## Installation & Setup

### 1. Install New Dependencies

```bash
pip install -r requirements.txt
```

Key new packages:
- `PyPDF2` - PDF text extraction
- `spacy` - NLP and named entity recognition
- Removed: `pytesseract`, `pdf2image` (OCR focus changed)

### 2. Download spaCy Model

```bash
python -m spacy download en_core_web_sm
```

### 3. Create Database Migrations

```bash
python manage.py makemigrations applications fraud_detection
python manage.py migrate
```

### 4. Create Superuser (if needed)

```bash
python manage.py createsuperuser
```

### 5. Run Development Server

```bash
python manage.py runserver
```

Visit: `http://localhost:8000/`

---

## Usage

### For End Users

1. **Register/Login**: Create account or login
2. **Upload PDF**: Go to "Upload PDF" page
3. **Provide Details**: 
   - Organization name (University/Foundation)
   - Scholarship PDF file (max 20MB)
4. **View Results**: 
   - Fraud risk score (0-100%)
   - Extracted scholarship details
   - Risk level: LOW, MEDIUM, or HIGH
   - Detailed breakdown of fraud assessment

### For Administrators

1. **View Dashboard**: Access `/admin/` with superuser credentials
2. **Review Reports**: See all scholarship fraud reports
3. **Filter & Search**: By status, risk level, date, etc.
4. **Add Notes**: Document findings and decisions
5. **Bulk Actions**: Mark multiple as genuine/suspicious/fake

---

## Fraud Detection Scoring

The system uses 4 key components (each 0.0-1.0 scale):

1. **Text Authenticity (30% weight)**
   - Professional language usage
   - Complete sentences
   - Specific details
   - Absence of spam terms
   - Grammar and spelling quality

2. **Organization Legitimacy (25% weight)**
   - Known legitimate organization keywords (university, foundation, etc.)
   - Organization name length and format
   - Verification against known sponsors

3. **Award Amount Reasonableness (25% weight)**
   - Amount falls within reasonable range (varies by currency)
   - Consistency with scholarship type
   - Unrealistic offers (e.g., $1M from unknown org = suspicious)

4. **Data Completeness (20% weight)**
   - All essential fields present
   - Minimum information extracted
   - Supporting details included

**Final Fraud Risk = 1.0 - weighted_sum(above_scores)**

- **< 0.3**: Genuine Scholarship (GREEN)
- **0.3 - 0.6**: Suspicious (YELLOW) - Review recommended
- **> 0.6**: Likely Fraudulent (RED) - High risk

---

## Training Data & ML Model

### Current Implementation
Uses scikit-learn RandomForestClassifier for fraud scoring based on extracted features.

### Future Enhancements
1. Download real scholarship PDFs from Kaggle
2. Create labeled dataset (genuine vs fake/suspicious)
3. Train on real scholarship text patterns
4. Integrate transformer-based models (BERT for text understanding)
5. Add image-based fraud detection (document tampering)

### Dataset Sources
- Kaggle Scholarships Dataset: https://www.kaggle.com/datasets/
- Open scholarships APIs and databases
- Community-contributed real examples

---

## File Structure

```
├── apps/
│   ├── applications/
│   │   ├── models.py (refactored Application, FraudDetectionLog)
│   │   ├── views.py (upload_scholarship, scholarship_results, etc.)
│   │   ├── forms.py (ScholarshipPDFUploadForm)
│   │   ├── urls.py (new URL routes)
│   │   └── admin.py (admin interface)
│   │
│   ├── fraud_detection/
│   │   ├── pdf_extraction.py (NEW)
│   │   ├── nlp_processor.py (NEW)
│   │   ├── models.py (ScholarshipRedFlag)
│   │   └── ml_scorer.py (updated for scholarships)
│   │
│   └── verification/
│       └── scholarship_schema.py (NEW - ScholarshipDetails, FraudRiskAssessment)
│
├── templates/
│   ├── base.html (updated navigation)
│   ├── core/home.html (updated for scholarship focus)
│   └── applications/
│       ├── upload_scholarship.html (NEW)
│       ├── scholarship_results.html (NEW)
│       ├── my_submissions.html (NEW)
│       └── submission_detail.html (NEW)
│
├── requirements.txt (updated)
└── manage.py
```

---

## API Endpoints

### User Endpoints
- `POST /upload/` - Upload scholarship PDF
- `GET /results/<id>/` - View fraud detection results
- `GET /submissions/` - List all user submissions
- `GET /submission/<id>/` - Detailed view of one submission

### Admin Endpoints
- `/admin/` - Admin dashboard (all models)
- Filter, search, and manage all scholarship reports

---

## Configuration

### Settings
- **Max PDF Size**: 20MB (configurable in forms.py)
- **Fraud Score Thresholds**:
  - Genuine: < 0.3
  - Suspicious: 0.3 - 0.6
  - Fake: > 0.6
- **NLP Model**: spaCy English (en_core_web_sm)

### Customize Thresholds
Edit `apps/verification/scholarship_schema.py` FraudRiskAssessment class:
```python
KNOWN_LEGITIMATE_ORGS = {...}  # Add/remove organizations
# Adjust score weights in calculate_fraud_risk()
```

---

## Troubleshooting

### PDF Processing Fails
- Ensure PDF is valid and not corrupted
- Check PDF size (< 20MB)
- Scanned PDFs may require better OCR (future enhancement)

### No Details Extracted
- PDF may have poor text quality
- Scholarship info might be in images only
- NLP model may need retraining with more examples

### Inconsistent Fraud Scores
- Model needs more training data
- Feature engineering may need adjustment
- Download real scholarship PDFs from Kaggle to improve

### spaCy Model Not Found
```bash
python -m spacy download en_core_web_sm
```

---

## Future Roadmap

1. **Real Training Data**
   - Download from Kaggle Scholarships Dataset
   - Create community-contributed examples
   - Build labeled fake vs genuine dataset

2. **Advanced NLP**
   - Fine-tune spaCy models on scholarship text
   - Transformer models (BERT, GPT) for better understanding
   - Multi-language support

3. **Image-Based Detection**
   - Detect document tampering
   - Verify official letterheads
   - OCR for scanned documents

4. **Organization Verification**
   - Integration with university databases
   - Real-time verification of scholarship sponsors
   - Domain-based legitimacy scoring

5. **Enhanced UI**
   - Real-time processing status
   - PDF preview with highlighted extractions
   - Batch PDF upload
   - Export reports

6. **Mobile App**
   - Mobile-friendly interface
   - Offline processing capability
   - Integration with notification systems

---

## Contributing

To improve the fraud detection accuracy:

1. Test with real scholarship PDFs
2. Report false positives/negatives
3. Contribute training examples
4. Improve NLP extraction patterns
5. Enhance validation rules

---

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the admin dashboard for error messages
3. Check application logs: `python manage.py shell`
4. Open an issue with PDF examples

---

## License

This project is refactored from the original ScholarGuard AI system.
All original contributors acknowledged.
