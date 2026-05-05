from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings

from apps.applications.models import Application
from apps.fraud_detection.duplicate_checker import check_duplicates
from apps.fraud_detection.ml_scorer import classify_application, extract_feature_dict, rule_based_score
from apps.fraud_detection.models import ScholarshipRedFlag


@override_settings(MEDIA_ROOT="test_media")
class FraudDetectionTests(TestCase):
    def setUp(self):
        self.user_model = get_user_model()
        self.primary_user = self.user_model.objects.create_user(
            username="primary",
            password="test-pass-123",
        )
        self.secondary_user = self.user_model.objects.create_user(
            username="secondary",
            password="test-pass-123",
        )

    def _create_application(self, user, **overrides):
        payload = {
            "user": user,
            "organization_name": "Example Scholarship Foundation",
            "scholarship_pdf": SimpleUploadedFile(
                "scholarship.pdf",
                b"%PDF-1.4\n% test scholarship pdf\n" + (b"0" * 1200) + b"\n%%EOF",
                content_type="application/pdf",
            ),
            "extracted_details": {
                "scholarship_name": "Example Merit Scholarship",
                "organization": "Example Scholarship Foundation",
                "award_amount": "$5000",
                "deadline": "May 30, 2026",
                "eligibility_criteria": ["Academic merit"],
                "contact_email": "aid@example.org",
                "website": "https://example.org",
            },
            "raw_text": "Example Merit Scholarship from Example Scholarship Foundation. Award Amount: $5000.",
        }
        payload.update(overrides)
        return Application.objects.create(**payload)

    def test_duplicate_checks_are_idempotent(self):
        self._create_application(self.primary_user)
        target = self._create_application(
            self.secondary_user,
            organization_name="Example Scholarship Foundation",
            raw_text="Example Merit Scholarship from Example Scholarship Foundation. Award Amount: $5000.",
        )

        check_duplicates(target)
        check_duplicates(target)

        self.assertEqual(ScholarshipRedFlag.objects.filter(application=target).count(), 2)

    @patch("apps.fraud_detection.ml_scorer._load_ml_backend", return_value=None)
    def test_classifier_falls_back_when_ml_backend_is_unavailable(self, _load_backend):
        application = self._create_application(self.primary_user)

        score = classify_application(application)
        application.refresh_from_db()

        self.assertGreaterEqual(score, 0.0)
        self.assertLess(score, 0.45)
        self.assertEqual(application.status, "genuine")

    def test_extract_feature_dict_reflects_scholarship_pdf_fields(self):
        application = self._create_application(
            self.primary_user,
            extracted_details={
                "scholarship_name": "Incomplete Offer",
                "organization": "",
                "award_amount": "$1000000",
            },
            raw_text="Guaranteed free money. Act now. Bitcoin processing fee required.",
        )
        ScholarshipRedFlag.objects.create(
            application=application,
            flag_type="spam_content",
            description="Spam-like language",
            severity="high",
        )

        features = extract_feature_dict(application)

        self.assertEqual(features["document_count"], 1)
        self.assertEqual(features["missing_document_count"], 0)
        self.assertEqual(features["high_severity_flag_count"], 1)
        self.assertGreater(features["document_issue_count"], 0)
        self.assertEqual(features["has_device_fingerprint"], 1)

    def test_rule_based_score_rises_for_risky_scholarship(self):
        application = self._create_application(
            self.primary_user,
            extracted_details={
                "scholarship_name": "Guaranteed Award",
                "organization": "",
                "award_amount": "$2500000",
            },
            raw_text="Guaranteed free money. Click here. Wire transfer fee. Urgent action.",
        )
        ScholarshipRedFlag.objects.create(
            application=application,
            flag_type="suspicious_organization",
            description="Missing organization",
            severity="high",
        )
        ScholarshipRedFlag.objects.create(
            application=application,
            flag_type="spam_content",
            description="Spam-like language",
            severity="medium",
        )

        score = rule_based_score(application)

        self.assertGreater(score, 0.5)

    @patch(
        "apps.fraud_detection.ml_scorer.predict_application",
        return_value=("fake", 0.91, {"genuine": 0.02, "suspicious": 0.08, "fake": 0.90}),
    )
    def test_classifier_creates_ml_flag_for_high_risk_prediction(self, _prediction):
        application = self._create_application(self.primary_user)

        score = classify_application(application)
        application.refresh_from_db()
        ml_flag = ScholarshipRedFlag.objects.get(application=application, flag_type="spam_content")

        self.assertEqual(score, 0.91)
        self.assertEqual(application.status, "fake")
        self.assertEqual(ml_flag.severity, "high")
        self.assertIn("Classifier predicted fake", ml_flag.description)
