from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from apps.applications.models import Application
from apps.fraud_detection.models import FraudDetectionLog


@override_settings(MEDIA_ROOT="test_media")
class ApplicationFlowTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username="applicant",
            password="test-pass-123",
        )
        self.client.force_login(self.user)

    def _pdf_upload(self, name="scholarship.pdf"):
        return SimpleUploadedFile(
            name,
            b"%PDF-1.4\n% test scholarship pdf\n" + (b"0" * 1200) + b"\n%%EOF",
            content_type="application/pdf",
        )

    def test_my_submissions_loads_without_existing_submission(self):
        response = self.client.get(reverse("my_submissions"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "0")

    def test_invalid_non_pdf_upload_is_rejected(self):
        response = self.client.post(
            reverse("upload_scholarship"),
            {
                "organization_name": "Test Foundation",
                "scholarship_pdf": SimpleUploadedFile(
                    "scholarship.txt",
                    b"not a pdf",
                    content_type="text/plain",
                ),
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Only PDF files are allowed")
        self.assertEqual(Application.objects.count(), 0)

    @patch("apps.applications.views.extract_scholarship_details")
    @patch("apps.applications.views._extract_text_from_pdf")
    def test_valid_pdf_upload_creates_result_and_detection_log(
        self,
        extract_text_from_pdf,
        extract_scholarship_details,
    ):
        extract_text_from_pdf.return_value = {
            "success": True,
            "text": "Merit Scholarship from Test Foundation. Award Amount: $5000.",
            "method": "direct",
            "confidence": 0.95,
        }
        extract_scholarship_details.return_value = {
            "scholarship_name": "Merit Scholarship",
            "organization": "Test Foundation",
            "award_amount": "$5000",
            "deadline": "May 30, 2026",
            "eligibility_criteria": ["Good academic record"],
            "contact_email": "aid@testfoundation.org",
            "website": "https://testfoundation.org",
        }

        response = self.client.post(
            reverse("upload_scholarship"),
            {
                "organization_name": "Test Foundation",
                "scholarship_pdf": self._pdf_upload(),
            },
            follow=True,
        )

        application = Application.objects.get()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.request["PATH_INFO"], reverse("scholarship_results", kwargs={"pk": application.pk}))
        self.assertEqual(application.get_extracted_scholarship_name(), "Merit Scholarship")
        self.assertTrue(FraudDetectionLog.objects.filter(application=application).exists())
