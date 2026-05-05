from apps.applications.models import Application
from apps.fraud_detection.models import ScholarshipRedFlag


def check_duplicates(application):
    """Flag repeated scholarship sources or identical extracted text."""
    duplicate_flag_types = [
        "suspicious_organization",
        "spam_content",
    ]
    ScholarshipRedFlag.objects.filter(
        application=application,
        flag_type__in=duplicate_flag_types,
    ).delete()

    flags = []

    same_org = Application.objects.filter(
        organization_name__iexact=application.organization_name
    ).exclude(id=application.id)
    if application.organization_name and same_org.exists():
        flags.append(ScholarshipRedFlag(
            application=application,
            flag_type="suspicious_organization",
            description=f"Organization/source '{application.organization_name}' appears in another submission.",
            severity="medium",
        ))

    raw_text = (application.raw_text or "").strip()
    if raw_text and Application.objects.filter(raw_text=raw_text).exclude(id=application.id).exists():
        flags.append(ScholarshipRedFlag(
            application=application,
            flag_type="spam_content",
            description="This PDF text exactly matches another submitted scholarship.",
            severity="high",
        ))

    ScholarshipRedFlag.objects.bulk_create(flags)
    return flags
