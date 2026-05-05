import pickle
import re

import numpy as np

from apps.fraud_detection.training import CLASS_LABELS, FEATURE_COLUMNS, MODEL_ARTIFACT_PATH


def _load_ml_backend():
    try:
        from sklearn.ensemble import RandomForestClassifier
    except Exception:
        return None
    return RandomForestClassifier


def extract_feature_dict(application):
    """Convert an application into the numeric feature set used by the classifier."""
    from apps.applications.models import Application

    details = application.extracted_details or {}
    flags = application.red_flags.exclude(flag_type="ml_anomaly")
    text = application.raw_text or ""
    lower_text = text.lower()

    same_org_count = 0
    if application.organization_name:
        same_org_count = Application.objects.filter(
            organization_name__iexact=application.organization_name
        ).exclude(id=application.id).count()

    hour = application.uploaded_at.hour
    is_weekend = 1 if application.uploaded_at.weekday() >= 5 else 0
    has_pdf = 1 if application.scholarship_pdf else 0
    required_fields = [
        "scholarship_name",
        "organization",
        "award_amount",
        "deadline",
        "eligibility_criteria",
        "contact_email",
        "website",
    ]
    present_fields = sum(1 for field in required_fields if details.get(field))
    completeness = present_fields / len(required_fields)

    amount_text = str(details.get("award_amount", ""))
    amount_matches = re.findall(r"\d+(?:\.\d+)?", amount_text.replace(",", ""))
    award_amount = float(max((float(match) for match in amount_matches), default=0.0))

    suspicious_terms = [
        "free money",
        "guaranteed",
        "wire transfer",
        "bitcoin",
        "urgent action",
        "click here",
        "act now",
    ]
    suspicious_count = sum(1 for term in suspicious_terms if term in lower_text)
    text_length = len(text)
    organization_missing = 0 if details.get("organization") else 1
    amount_unreasonable = 1 if award_amount > 200000 or award_amount == 0 else 0

    return {
        "annual_income": min(award_amount, 1000000.0),
        "academic_percentage": round(completeness * 100.0, 2),
        "ip_count": same_org_count,
        "submission_hour": hour,
        "is_weekend": is_weekend,
        "flag_count": flags.count(),
        "duplicate_flag_count": flags.filter(flag_type__in=["suspicious_organization"]).count(),
        "high_severity_flag_count": flags.filter(severity="high").count(),
        "medium_severity_flag_count": flags.filter(severity="medium").count(),
        "document_count": has_pdf,
        "missing_document_count": 0 if has_pdf else 1,
        "verified_document_ratio": round(completeness, 4),
        "avg_tamper_score": round(min((suspicious_count * 0.12) + (organization_missing * 0.2), 1.0), 4),
        "max_tamper_score": round(min((suspicious_count * 0.18) + (amount_unreasonable * 0.25), 1.0), 4),
        "document_issue_count": suspicious_count + organization_missing + amount_unreasonable,
        "applicant_age": 21 if text_length else 0,
        "has_device_fingerprint": 1 if text_length else 0,
    }


def extract_features(application):
    """Return the model feature vector in the trained column order."""
    feature_dict = extract_feature_dict(application)
    return np.array([feature_dict[column] for column in FEATURE_COLUMNS], dtype=float)


def train_model(applications=None, **kwargs):
    """
    Backwards-compatible entry point for training the fraud classifier.

    The current implementation delegates to the supervised training pipeline that uses
    external scholarship reference data plus synthetic application-level fraud examples.
    """
    from apps.fraud_detection.training import train_and_save_model

    if applications is not None and "sample_count" not in kwargs:
        try:
            kwargs["sample_count"] = max(len(applications), 8000)
        except TypeError:
            pass

    return train_and_save_model(**kwargs)


def _load_model_artifact():
    if _load_ml_backend() is None:
        return None

    try:
        with open(MODEL_ARTIFACT_PATH, "rb") as model_file:
            artifact = pickle.load(model_file)
    except (FileNotFoundError, EOFError, pickle.UnpicklingError):
        return None

    if not isinstance(artifact, dict):
        return None
    if "model" not in artifact or "feature_names" not in artifact:
        return None
    if artifact["feature_names"] != FEATURE_COLUMNS:
        return None
    return artifact


def predict_application(application):
    """Return a tuple of (predicted_label, fraud_score, probability_map) when a model exists."""
    artifact = _load_model_artifact()
    if artifact is None:
        return None

    model = artifact["model"]
    features = extract_features(application).reshape(1, -1)
    predicted_label = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    probability_map = {}
    for index, label in enumerate(model.classes_):
        probability_map[label] = float(probabilities[index])

    # Weighted risk score: fake contributes full weight, suspicious contributes half.
    fraud_score = probability_map.get("fake", 0.0) + (0.5 * probability_map.get("suspicious", 0.0))
    fraud_score = float(np.clip(fraud_score, 0.0, 1.0))

    # Guard against missing classes in very small retraining runs.
    for label in CLASS_LABELS:
        probability_map.setdefault(label, 0.0)

    return predicted_label, fraud_score, probability_map


def score_application(application):
    """Return a fraud score between 0.0 (safe) and 1.0 (fraudulent)."""
    prediction = predict_application(application)
    if prediction is None:
        return rule_based_score(application)
    return prediction[1]


def rule_based_score(application):
    """Fallback scoring when no trained ML model exists."""
    features = extract_feature_dict(application)
    late_night = features["submission_hour"] < 5 or features["submission_hour"] > 22
    income_grade_mismatch = (
        features["annual_income"] > 700000 and features["academic_percentage"] > 94
    )
    unlikely_age = features["applicant_age"] < 17 or features["applicant_age"] > 35

    score = (
        0.18 * min(features["ip_count"] / 5.0, 1.0)
        + 0.22 * min(features["duplicate_flag_count"] / 3.0, 1.0)
        + 0.20 * min(features["high_severity_flag_count"] / 2.0, 1.0)
        + 0.12 * min(features["medium_severity_flag_count"] / 2.0, 1.0)
        + 0.18 * features["max_tamper_score"]
        + 0.15 * min(features["document_issue_count"] / 3.0, 1.0)
        + 0.10 * (1.0 - features["verified_document_ratio"])
        + 0.07 * min(features["missing_document_count"] / 2.0, 1.0)
        + 0.06 * features["is_weekend"]
        + (0.08 if late_night else 0.0)
        + (0.08 if income_grade_mismatch else 0.0)
        + (0.06 if unlikely_age else 0.0)
        + (0.05 if not features["has_device_fingerprint"] else 0.0)
    )
    return float(np.clip(score, 0.0, 1.0))


def _sync_ml_flag(application, probabilities):
    from apps.fraud_detection.models import ScholarshipRedFlag

    ScholarshipRedFlag.objects.filter(
        application=application,
        flag_type="spam_content",
        description__startswith="Classifier predicted",
    ).delete()

    if application.status == "genuine" and application.fraud_score < 0.45:
        return

    severity = "medium" if application.status == "suspicious" else "high"
    description = (
        f"Classifier predicted {application.status} with fraud score {application.fraud_score:.2f}."
    )
    if probabilities:
        description += (
            " Probabilities:"
            f" genuine={probabilities.get('genuine', 0.0):.2f},"
            f" suspicious={probabilities.get('suspicious', 0.0):.2f},"
            f" fake={probabilities.get('fake', 0.0):.2f}."
        )

    ScholarshipRedFlag.objects.create(
        application=application,
        flag_type="spam_content",
        description=description,
        severity=severity,
    )


def classify_application(application):
    """Classify and update the application status based on fraud score."""
    prediction = predict_application(application)
    probabilities = None

    if prediction is not None:
        predicted_label, score, probabilities = prediction
        application.status = predicted_label
    else:
        score = rule_based_score(application)
        if score < 0.3:
            application.status = "genuine"
        elif score < 0.65:
            application.status = "suspicious"
        else:
            application.status = "fake"

    application.fraud_score = score
    application.save(update_fields=["fraud_score", "status"])
    _sync_ml_flag(application, probabilities)
    return score
