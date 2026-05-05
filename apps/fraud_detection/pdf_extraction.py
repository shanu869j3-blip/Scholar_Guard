"""
Advanced PDF text extraction and preprocessing for scholarship documents.
Supports both digital PDFs and scanned documents using OCR.
"""
import re
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor

try:
    from PyPDF2 import PdfReader
    import pdfplumber
    import pytesseract
    from pdf2image import convert_from_path
    from PIL import Image
    import cv2
    import numpy as np
except ImportError:
    pass

logger = logging.getLogger(__name__)


class AdvancedPDFExtractor:
    """
    Extract text from PDFs using multiple methods:
    1. Direct text extraction (digital PDFs)
    2. OCR extraction (scanned documents)
    3. Hybrid approach combining both
    """
    
    def __init__(self, use_ocr=True, ocr_timeout=30):
        """
        Args:
            use_ocr: Enable OCR for scanned documents
            ocr_timeout: Timeout for OCR processing per page
        """
        self.use_ocr = use_ocr
        self.ocr_timeout = ocr_timeout
    
    def extract_text(self, pdf_path: str) -> Dict[str, any]:
        """
        Extract text from PDF using best available method.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dict with extracted text, confidence, and method used
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            return {
                'text': '',
                'success': False,
                'method': 'none',
                'error': f'File not found: {pdf_path}',
                'confidence': 0.0
            }
        
        # Try direct extraction first (fastest)
        direct_result = self._extract_direct(str(pdf_path))
        
        # If direct extraction successful and substantial, return it
        if direct_result['text'] and len(direct_result['text'].strip()) > 200:
            return {
                'text': direct_result['text'],
                'success': True,
                'method': 'direct',
                'error': '',
                'confidence': 0.95
            }
        
        # Fall back to OCR if available and text is sparse
        if self.use_ocr:
            ocr_result = self._extract_ocr(str(pdf_path))
            if ocr_result['text'] and len(ocr_result['text'].strip()) > 100:
                return {
                    'text': ocr_result['text'],
                    'success': True,
                    'method': 'ocr',
                    'error': '',
                    'confidence': ocr_result.get('confidence', 0.85)
                }
        
        # Hybrid: combine both methods
        if direct_result['text'] and self.use_ocr:
            ocr_result = self._extract_ocr(str(pdf_path))
            combined_text = direct_result['text'] + '\n' + ocr_result['text']
            return {
                'text': combined_text,
                'success': True,
                'method': 'hybrid',
                'error': '',
                'confidence': 0.90
            }
        
        return {
            'text': direct_result['text'],
            'success': len(direct_result['text'].strip()) > 0,
            'method': 'direct_only',
            'error': direct_result.get('error', 'Failed to extract text'),
            'confidence': 0.50 if direct_result['text'] else 0.0
        }
    
    def _extract_direct(self, pdf_path: str) -> Dict:
        """Extract text directly from PDF without OCR."""
        try:
            text_parts = []
            
            # Try PyPDF2 first
            try:
                pdf_reader = PdfReader(pdf_path)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")
            except Exception as e:
                logger.warning(f"PyPDF2 extraction failed: {e}")
            
            # Try pdfplumber as backup
            if not text_parts:
                try:
                    import pdfplumber
                    with pdfplumber.open(pdf_path) as pdf:
                        for page_num, page in enumerate(pdf.pages):
                            page_text = page.extract_text()
                            if page_text:
                                text_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")
                except Exception as e:
                    logger.warning(f"pdfplumber extraction failed: {e}")
            
            combined_text = "\n".join(text_parts)
            return {
                'text': combined_text.strip(),
                'error': '' if combined_text else 'No text extracted'
            }
        
        except Exception as e:
            return {
                'text': '',
                'error': f'Direct extraction error: {str(e)}'
            }
    
    def _extract_ocr(self, pdf_path: str) -> Dict:
        """Extract text using OCR for scanned documents."""
        try:
            import pytesseract
            from pdf2image import convert_from_path
            
            # Convert PDF pages to images
            images = convert_from_path(pdf_path, timeout=self.ocr_timeout)
            text_parts = []
            confidence_scores = []
            
            for page_num, image in enumerate(images):
                try:
                    # Preprocess image for better OCR
                    img_array = np.array(image)
                    
                    # Convert to grayscale if needed
                    if len(img_array.shape) == 3:
                        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                    else:
                        gray = img_array
                    
                    # Apply denoising
                    denoised = cv2.fastNlMeansDenoising(gray, h=10)
                    
                    # Apply thresholding
                    _, thresh = cv2.threshold(denoised, 150, 255, cv2.THRESH_BINARY)
                    
                    # Apply dilation to enhance text
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                    dilated = cv2.dilate(thresh, kernel, iterations=1)
                    
                    # Run OCR
                    text = pytesseract.image_to_string(dilated)
                    
                    if text.strip():
                        text_parts.append(f"--- Page {page_num + 1} ---\n{text}")
                        # Estimate confidence based on text length
                        confidence_scores.append(min(len(text.strip()) / 1000, 1.0))
                
                except Exception as e:
                    logger.warning(f"OCR failed on page {page_num + 1}: {e}")
                    # Try basic OCR without preprocessing
                    try:
                        text = pytesseract.image_to_string(image)
                        if text.strip():
                            text_parts.append(f"--- Page {page_num + 1} ---\n{text}")
                            confidence_scores.append(0.70)
                    except Exception as e2:
                        logger.warning(f"Basic OCR also failed: {e2}")
            
            combined_text = "\n".join(text_parts)
            avg_confidence = np.mean(confidence_scores) if confidence_scores else 0.0
            
            return {
                'text': combined_text.strip(),
                'confidence': float(avg_confidence),
                'error': '' if combined_text else 'OCR produced no text'
            }
        
        except ImportError:
            logger.warning("OCR dependencies not available")
            return {
                'text': '',
                'confidence': 0.0,
                'error': 'OCR dependencies not installed'
            }
        
        except Exception as e:
            logger.error(f"OCR extraction error: {e}")
            return {
                'text': '',
                'confidence': 0.0,
                'error': f'OCR error: {str(e)}'
            }


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Simple API: Extract all text from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Extracted text from all pages
    """
    extractor = AdvancedPDFExtractor(use_ocr=True)
    result = extractor.extract_text(pdf_path)
    return result['text'] if result['success'] else f"Error: {result['error']}"


def preprocess_text(text: str) -> str:
    """
    Preprocess extracted text: normalize whitespace, remove special chars.
    Enhanced version with better cleaning.
    
    Args:
        text: Raw extracted text
        
    Returns:
        Cleaned text
    """
    # Remove extra whitespace but preserve structure
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Remove control characters but keep newlines
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    
    # Remove common OCR artifacts
    text = re.sub(r'\|', 'l', text)  # pipe to l
    text = re.sub(r'0O([A-Z])', r'0\1', text)  # 0O to 0
    
    return text.strip()


def extract_sentences(text: str) -> List[str]:
    """
    Split text into sentences with improved handling.
    
    Args:
        text: Input text
        
    Returns:
        List of sentences
    """
    # Split on sentence boundaries
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    # Clean and filter
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return sentences


def find_email(text: str) -> Optional[str]:
    """Extract email address from text."""
    match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    return match.group(0) if match else None


def find_phone(text: str) -> Optional[str]:
    """Extract phone number from text."""
    match = re.search(r'[\+]?[0-9]{1,4}[-\s]?[0-9]{1,4}[-\s]?[0-9]{1,4}[-\s]?[0-9]{1,9}', text)
    return match.group(0) if match else None


def find_url(text: str) -> List[str]:
    """Extract URLs from text."""
    pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    return re.findall(pattern, text)


def find_currency_amounts(text: str) -> List[Tuple[str, str]]:
    """
    Extract currency amounts from text.
    Returns list of (currency_symbol, amount) tuples.
    """
    patterns = [
        (r'\$\s*([0-9]{1,3}(?:,?[0-9]{3})*(?:\.[0-9]{2})?)', '$'),
        (r'(₹|Rs\.?)\s*([0-9]{1,3}(?:,?[0-9]{3})*(?:\.[0-9]{2})?)', '₹'),
        (r'€\s*([0-9]{1,3}(?:,?[0-9]{3})*(?:\.[0-9]{2})?)', '€'),
        (r'£\s*([0-9]{1,3}(?:,?[0-9]{3})*(?:\.[0-9]{2})?)', '£'),
    ]
    
    amounts = []
    for pattern, symbol in patterns:
        matches = re.finditer(pattern, text)
        for match in matches:
            amount = match.group(1) if symbol != '₹' else match.group(2)
            amounts.append((symbol, amount))
    
    return amounts
    
    return amounts


def find_dates(text: str) -> List[str]:
    """
    Extract dates from text.
    Supports: DD/MM/YYYY, DD-MM-YYYY, MM/DD/YYYY, Month DD, YYYY
    """
    patterns = [
        r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',  # DD/MM/YYYY or MM/DD/YYYY
        r'(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{4}',
    ]
    
    dates = []
    for pattern in patterns:
        matches = re.finditer(pattern, text, re.IGNORECASE)
        dates.extend([match.group(0) for match in matches])
    
    return dates


def extract_pdf_metadata(pdf_path: str) -> dict:
    """
    Extract metadata from PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Dictionary with metadata
    """
    try:
        pdf_reader = PdfReader(pdf_path)
        metadata = pdf_reader.metadata
        
        return {
            'title': metadata.get('/Title', ''),
            'author': metadata.get('/Author', ''),
            'subject': metadata.get('/Subject', ''),
            'creator': metadata.get('/Creator', ''),
            'producer': metadata.get('/Producer', ''),
            'pages': len(pdf_reader.pages),
        }
    except Exception as e:
        return {'error': str(e)}
