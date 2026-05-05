"""
Download public scholarship PDFs and train a PDF-text fraud classifier.

The positive class is built from publicly available scholarship, financial aid,
recommendation, and verification forms. The negative class is generated locally
from scam-like scholarship templates so the model has explicit fraud examples.
"""
from __future__ import annotations

import csv
import json
import logging
import pickle
import re
import sys
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from apps.fraud_detection.generate_sample_pdfs import generate_sample_pdfs
from apps.fraud_detection.pdf_extraction import AdvancedPDFExtractor, preprocess_text

logger = logging.getLogger(__name__)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
PDF_DATASET_DIR = DATA_DIR / "public_pdfs"
SOURCE_PDF_DIR = PDF_DATASET_DIR / "source_pdfs"
FAKE_PDF_DIR = PDF_DATASET_DIR / "synthetic_fake_pdfs"
TRAINING_CSV_PATH = DATA_DIR / "training" / "public_pdf_training_text.csv"
MODEL_PATH = BASE_DIR / "ml_models" / "pdf_text_fraud_classifier.pkl"
METRICS_PATH = BASE_DIR / "ml_models" / "pdf_text_fraud_metrics.json"
SOURCES_PATH = PDF_DATASET_DIR / "downloaded_sources.csv"

USER_AGENT = "ScholarGuardAI/1.0 (+public scholarship PDF research)"

SOURCE_PAGES = [
    "https://nbc.edu/forms/scholarship-application/",
    "https://www.utechjamaica.edu.jm/admissions/dsf/forms-1/scholarship-application-form/view",
    "https://www.uwest.edu/financial-aid-forms/",
    "https://give.uog.edu/scholarships/application-form/",
    "https://ecfnh.org/scholarship-information/scholarship-application/",
    "https://www.carroll.edu/resources/documents-forms-resources/montana-state-elks-association-inc-scholarship-application-form",
    "https://www.abprs.com/scholarship-application",
    "https://www.unr.edu/financial-aid/apply/forms",
    "https://www.uvawise.edu/affordability/scholarships-aid/financial-aid-forms-scholarship-applications",
    "https://www.wright.edu/raider-connect/forms",
    "https://www.uwest.edu/financial-aid-forms/",
    "https://www.bluefield.edu/bluefield-central/financial-aid/forms-resources/",
    "https://www.pitzer.edu/offices/financial-aid/financial-aid-forms",
]

DIRECT_PDFS = [
    "https://uwest.edu/wp-content/uploads/2025/03/Outstanding-International-Student-Scholarship-OISS.pdf",
]

PDF_KEYWORDS = [
    "scholarship",
    "financial-aid",
    "financial_aid",
    "recommendation",
    "verification",
    "transcript",
    "application",
    "fellowship",
    "grant",
    "aid",
    "form",
]


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a":
            return
        for name, value in attrs:
            if name.lower() == "href" and value:
                self.links.append(value)


@dataclass
class DownloadedPDF:
    source_page: str
    url: str
    path: Path
    label: str


def _fetch_bytes(url: str, timeout: int = 30) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def _slugify(value: str, fallback: str = "document") -> str:
    value = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")
    return value[:120] or fallback


def _looks_like_relevant_pdf(url: str) -> bool:
    lower = url.lower()
    if ".pdf" not in lower:
        return False
    return any(keyword in lower for keyword in PDF_KEYWORDS)


def _clean_url(value: str) -> str:
    match = re.search(r"https?://.+", value.strip())
    if not match:
        return value.strip()
    return match.group(0).strip()


def discover_pdf_links(source_pages: Iterable[str], max_links_per_page: int = 30) -> list[tuple[str, str]]:
    discovered: list[tuple[str, str]] = []
    seen: set[str] = set()

    for source_page in source_pages:
        try:
            html = _fetch_bytes(source_page).decode("utf-8", errors="ignore")
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            logger.warning("Could not read source page %s: %s", source_page, exc)
            continue

        parser = LinkParser()
        parser.feed(html)
        page_count = 0
        for href in parser.links:
            absolute = urljoin(source_page, href)
            absolute = _clean_url(absolute)
            if not _looks_like_relevant_pdf(absolute):
                continue
            if absolute in seen:
                continue
            discovered.append((source_page, absolute))
            seen.add(absolute)
            page_count += 1
            if page_count >= max_links_per_page:
                break

    for pdf_url in DIRECT_PDFS:
        if pdf_url not in seen:
            discovered.append(("direct", pdf_url))
            seen.add(pdf_url)

    return discovered


def download_public_pdfs(max_files: int = 80) -> list[DownloadedPDF]:
    SOURCE_PDF_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    links = discover_pdf_links(SOURCE_PAGES)
    downloads: list[DownloadedPDF] = []

    for index, (source_page, pdf_url) in enumerate(links[:max_files], start=1):
        parsed = urlparse(pdf_url)
        filename = _slugify(Path(parsed.path).name, fallback=f"public_pdf_{index}.pdf")
        if not filename.lower().endswith(".pdf"):
            filename = f"{filename}.pdf"
        target = SOURCE_PDF_DIR / f"{index:03d}_{filename}"

        if target.exists() and target.stat().st_size > 0:
            downloads.append(DownloadedPDF(source_page, pdf_url, target, "genuine"))
            continue

        try:
            content = _fetch_bytes(pdf_url)
            if not content.startswith(b"%PDF"):
                logger.warning("Skipping non-PDF response: %s", pdf_url)
                continue
            target.write_bytes(content)
            downloads.append(DownloadedPDF(source_page, pdf_url, target, "genuine"))
            time.sleep(0.2)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            logger.warning("Could not download PDF %s: %s", pdf_url, exc)

    with SOURCES_PATH.open("w", newline="", encoding="utf-8") as source_file:
        writer = csv.DictWriter(source_file, fieldnames=["label", "path", "url", "source_page"])
        writer.writeheader()
        for item in downloads:
            writer.writerow({
                "label": item.label,
                "path": str(item.path.relative_to(BASE_DIR)),
                "url": item.url,
                "source_page": item.source_page,
            })

    return downloads


def generate_extra_fake_pdfs(count: int = 18) -> list[Path]:
    FAKE_PDF_DIR.mkdir(parents=True, exist_ok=True)
    generated = generate_sample_pdfs(output_dir=FAKE_PDF_DIR, num_legitimate=0, num_fraudulent=2)
    paths = list(generated.get("fraudulent", []))

    styles = getSampleStyleSheet()
    scam_templates = [
        "CONGRATULATIONS! You are guaranteed a ${amount} scholarship. Send a ${fee} processing fee by wire transfer today.",
        "Urgent scholarship award notice. No GPA, no essay, no school verification. Pay registration fee in Bitcoin to unlock funds.",
        "International education grant selected your email randomly. Submit bank details and identity document immediately.",
        "Limited time student aid offer. Click here and pay activation fee before midnight to receive cash scholarship.",
    ]

    for index in range(max(0, count - len(paths))):
        text = scam_templates[index % len(scam_templates)].format(
            amount=25000 + (index * 7500),
            fee=75 + (index * 25),
        )
        target = FAKE_PDF_DIR / f"synthetic_fake_offer_{index + 1:03d}.pdf"
        doc = SimpleDocTemplate(str(target), pagesize=letter)
        story = [
            Paragraph("Guaranteed Scholarship Award Notice", styles["Title"]),
            Spacer(1, 12),
            Paragraph(text, styles["BodyText"]),
            Spacer(1, 12),
            Paragraph("Contact: awards-fast-money@example.biz", styles["BodyText"]),
            Paragraph("Deadline: APPLY NOW", styles["BodyText"]),
        ]
        doc.build(story)
        paths.append(target)

    return paths


def extract_pdf_training_frame(real_pdfs: list[DownloadedPDF], fake_paths: list[Path]) -> pd.DataFrame:
    extractor = AdvancedPDFExtractor(use_ocr=False)
    rows = []

    for item in real_pdfs:
        result = extractor.extract_text(str(item.path))
        text = preprocess_text(result.get("text", ""))
        if len(text) < 80:
            continue
        rows.append({
            "path": str(item.path.relative_to(BASE_DIR)),
            "url": item.url,
            "source_page": item.source_page,
            "label": "genuine",
            "text": text,
        })

    for path in fake_paths:
        result = extractor.extract_text(str(path))
        text = preprocess_text(result.get("text", ""))
        if len(text) < 40:
            continue
        rows.append({
            "path": str(path.relative_to(BASE_DIR)),
            "url": "",
            "source_page": "synthetic",
            "label": "fake",
            "text": text,
        })

    frame = pd.DataFrame(rows)
    TRAINING_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TRAINING_CSV_PATH, index=False)
    return frame


def train_pdf_text_classifier(frame: pd.DataFrame):
    if frame["label"].nunique() < 2:
        raise ValueError("Need at least two labels to train the PDF text classifier.")

    min_class_count = int(frame["label"].value_counts().min())
    stratify = frame["label"] if min_class_count >= 2 else None
    test_size = 0.25 if len(frame) >= 12 and min_class_count >= 2 else 0.35

    x_train, x_test, y_train, y_test = train_test_split(
        frame["text"],
        frame["label"],
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=12000,
            min_df=1,
            strip_accents="unicode",
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "weighted_f1": round(float(f1_score(y_test, predictions, average="weighted")), 4),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "class_distribution": frame["label"].value_counts().to_dict(),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=["genuine", "fake"]).tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "training_csv": str(TRAINING_CSV_PATH),
        "sources_csv": str(SOURCES_PATH),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump({
            "model": model,
            "labels": sorted(frame["label"].unique()),
            "metrics": metrics,
            "trained_on": "public scholarship PDF forms plus synthetic scam PDFs",
        }, model_file)

    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    return model, metrics


def build_and_train_public_pdf_model(max_files: int = 80, fake_count: int = 24):
    real_pdfs = download_public_pdfs(max_files=max_files)
    fake_paths = generate_extra_fake_pdfs(count=fake_count)
    frame = extract_pdf_training_frame(real_pdfs, fake_paths)
    model, metrics = train_pdf_text_classifier(frame)
    return {
        "real_downloads": len(real_pdfs),
        "training_rows": len(frame),
        "model_path": str(MODEL_PATH),
        "metrics_path": str(METRICS_PATH),
        "sources_path": str(SOURCES_PATH),
        "metrics": metrics,
    }


def load_pdf_text_model():
    if not MODEL_PATH.exists():
        return None
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)
