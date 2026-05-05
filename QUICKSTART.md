# Quick Start Guide - ScholarGuard AI (Refactored)

## 🎯 What's New

Your scholarship fraud detection system has been completely transformed:

**Before**: Applicants filled forms + uploaded 4 documents → Fraud detection on applicant data
**After**: Upload scholarship PDFs → NLP extracts details → Fraud detection on scholarship document

---

## ⚡ Quick Setup (5 minutes)

### Step 1: Install Dependencies
```bash
# Navigate to project directory
cd Scholarship_Fraud_detection-main

# Install required packages
pip install -r requirements.txt

# Download spaCy English model (required for NLP)
python -m spacy download en_core_web_sm
```

### Step 2: Run Setup Script
```bash
# This creates database, migrations, and (optionally) superuser
python setup.py
```

Alternatively, manually:
```bash
python manage.py makemigrations
python manage.py migrate
python manage.py createsuperuser  # Create admin account
```

### Step 3: Start Development Server
```bash
python manage.py runserver
```

Visit: `http://localhost:8000/`

---

## 📱 How to Use

### For Regular Users (Upload PDF)

1. **Go to Upload Page**: Click "Upload PDF" in navigation
2. **Fill Form**:
   - Organization Name: e.g., "Harvard University" or "XYZ Scholarship Foundation"
   - Scholarship PDF: Select PDF file (max 20MB)
3. **Submit**: Click "Analyze Scholarship"
4. **View Results**:
   - ✅ **Green** (< 30% fraud risk) = Genuine scholarship
   - ⚠️ **Orange** (30-60% risk) = Suspicious - Review carefully
   - ❌ **Red** (> 60% risk) = Likely fraudulent - Don't apply

### For Administrators

1. **Go to Admin Panel**: `http://localhost:8000/admin/`
2. **Login**: Use superuser credentials
3. **Review Reports**:
   - Click "Applications" to see all scholarship fraud reports
   - Filter by Status, Risk Level, or Date
   - Click report to see extracted details
   - Add notes and mark as "Genuine", "Suspicious", or "Fake"
4. **View Analysis**: Check "Fraud Detection Logs" for detailed scoring breakdown

---

## 📊 What the System Analyzes

When you upload a scholarship PDF, the system automatically:

1. **Extracts Text** from PDF
2. **Identifies Key Fields**:
   - Scholarship name
   - Issuing organization
   - Award amount & currency
   - Application deadline
   - Eligibility requirements
   - Fields of study
   - Contact information
3. **Analyzes Authenticity**:
   - Text quality and professionalism
   - Organization legitimacy
   - Award amount reasonableness
   - Data completeness
4. **Generates Fraud Risk Score** (0-100%)

---

## 🗂️ Important Files Changed

| File | Change |
|------|--------|
| `requirements.txt` | Updated with NLP libraries (PyPDF2, spaCy) |
| `apps/applications/models.py` | Refactored Application model (PDF-focused) |
| `apps/fraud_detection/pdf_extraction.py` | NEW - PDF text extraction |
| `apps/fraud_detection/nlp_processor.py` | NEW - NLP scholarship extraction |
| `apps/verification/scholarship_schema.py` | NEW - Fraud risk assessment |
| `apps/applications/views.py` | Refactored for PDF upload workflow |
| `templates/applications/upload_scholarship.html` | NEW - Upload form |
| `templates/applications/scholarship_results.html` | NEW - Results display |

---

## 🔧 Customization

### Change Fraud Risk Thresholds
Edit `apps/verification/scholarship_schema.py`:
```python
# In calculate_fraud_risk() method:
if fraud_risk < 0.25:  # Change from 0.3
    risk_level = 'LOW'
elif fraud_risk < 0.55:  # Change from 0.6
    risk_level = 'MEDIUM'
else:
    risk_level = 'HIGH'
```

### Adjust Fraud Detection Weights
Edit the same file, `calculate_fraud_risk()` method:
```python
weights = {
    'completeness': 0.3,  # Increase from 0.2
    'text_authenticity': 0.3,
    'organization_legitimacy': 0.2,  # Decrease from 0.25
    'award_amount_reasonableness': 0.2,
}
```

### Add Organization Keywords
Edit `KNOWN_LEGITIMATE_ORGS` in scholarship_schema.py:
```python
KNOWN_LEGITIMATE_ORGS = {
    'college', 'university', 'foundation', 'government',
    'committee', 'council', 'board', 'ministry', 'department',
    'trust', 'charity', 'institute', 'association', 'fund',  # ADD MORE
}
```

---

## 🚨 Troubleshooting

### "spaCy model not found"
```bash
python -m spacy download en_core_web_sm
```

### "Database migration error"
```bash
# Reset database (WARNING: deletes data)
python manage.py migrate applications zero
python manage.py migrate applications
```

### "PDF processing failed"
- Ensure PDF is not corrupted
- Check file size (< 20MB)
- Verify PDF has text (not just scanned image)

### "No details extracted"
- PDF may contain mostly images
- Scholarship info might be in non-standard format
- Try uploading a different PDF to test

### Templates not loading
```bash
python manage.py collectstatic --noinput
```

---

## 📈 Next Steps / Enhancements

### Immediate (Easy)
- [ ] Test with 10+ real scholarship PDFs
- [ ] Adjust thresholds based on results
- [ ] Add more organization keywords
- [ ] Fine-tune extraction patterns

### Short-term (Medium)
- [ ] Download Kaggle Scholarships Dataset for training data
- [ ] Create labeled dataset (genuine vs fake)
- [ ] Retrain ML model with real examples
- [ ] Add batch PDF upload feature

### Long-term (Advanced)
- [ ] Integrate university database verification
- [ ] Add document image analysis (tampering detection)
- [ ] Multi-language support
- [ ] Mobile app
- [ ] Real-time API for integrations

---

## 📚 File Organization

```
apps/
├── applications/           # Core app
│   ├── models.py          # Application, FraudDetectionLog models
│   ├── views.py           # Upload, results, submissions views
│   ├── forms.py           # ScholarshipPDFUploadForm
│   ├── urls.py            # URL routes
│   └── admin.py           # Admin interface
│
├── fraud_detection/
│   ├── pdf_extraction.py  # Extract text from PDFs
│   ├── nlp_processor.py   # NLP extraction of scholarship details
│   ├── models.py          # ScholarshipRedFlag model
│   └── ml_scorer.py       # ML-based fraud scoring
│
└── verification/
    └── scholarship_schema.py  # Data structures & fraud assessment

templates/applications/
├── upload_scholarship.html     # PDF upload form
├── scholarship_results.html    # Results & fraud score display
├── my_submissions.html         # List of all submissions
└── submission_detail.html      # Detailed view of one report
```

---

## 🔐 Security Notes

- PDFs are stored in `media/scholarships/%Y/%m/` directory
- Only logged-in users can upload PDFs
- Set `SECURE_BROWSER_XSS_FILTER = True` in production
- Configure `ALLOWED_HOSTS` before deploying
- Use `SECRET_KEY` from environment variable in production

---

## 📞 Support

**Having issues?**

1. Check the troubleshooting section above
2. Review REFACTORING_GUIDE.md for detailed architecture
3. Check admin panel for error messages
4. Review Django logs for detailed errors

**Want to improve?**

1. Test with real scholarship PDFs
2. Report false positives/negatives
3. Contribute better extraction patterns
4. Help with training data

---

## ✅ Verification Checklist

After setup, verify everything works:

- [ ] Can access `http://localhost:8000/`
- [ ] Can login with superuser account
- [ ] Can access admin panel at `/admin/`
- [ ] Can upload a PDF from upload page
- [ ] See results with fraud score
- [ ] Can view all submissions in "My Submissions"
- [ ] Can see reports in admin dashboard

---

Good luck! 🚀
