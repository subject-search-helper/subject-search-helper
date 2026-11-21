""" Checks if pdf file is a course description"""

import re
import pymupdf
import pdfplumber as pdp
from pathlib import Path
from .utils import strip_diacritics, get_anchors_for_lang
from .get_subject_card import SubjectCard
from .get_program import Program
from .text_classifier import TextClassifier, LANG_MAP, DETECTOR, detect_lang
import logging

logger = logging.getLogger(__name__)

RERANK_FALLBACK_THRESHOLD = 0.08
NUMBER_LINE = re.compile(r"^\(?\d{1,3}(?:[.,]\d{1,2})?\)?$")
TABLE_NUMBER_RATIO = 0.15
LINK_LIST_MIN_LINKS = 5
LINK_LIST_LINKS_PER_PAGE = 2
MULTI_CARD_MIN_DESCRIPTIONS = 3
MULTI_CARD_MIN_HEADERS = 3
ECTS_HEADER_LINE = re.compile(r"^ects(?: credits?)?\s*:\s*\d", re.M)
TEACHER_HEADER_LINE = re.compile(r"^(?:teachers?|course leaders?|lecturers?|instructors?|professors?|course coordinators?)\s*:", re.M)
TEXT_URL = re.compile(r"https?://[^\s<>\"]+", re.I)
NON_CONTENT_LINK = re.compile(r"^https?://(?:[\w-]+\.)*(?:teams\.microsoft\.com|teams\.live\.com|meet\.google\.com|zoom\.us|webex\.com"
    r"|facebook\.com|instagram\.com|linkedin\.com|youtube\.com|youtu\.be|twitter\.com|x\.com|tiktok\.com"
    r"|wa\.me|t\.me|tinyurl\.com|bit\.ly|t\.ly|lc\.cx|l1nk\.dev|ow\.ly|is\.gd|goo\.gl|forms\.gle)(?:[/:?#]|$)",
    re.I)
COURSE_TABLE_MIN_VOCAB = 2

class PDF():
    detector = DETECTOR

    def __init__(self, doc):
        pdf = pdp.open(str(doc)) if isinstance(doc, (str, Path)) else pdp.open(doc)
        self.pages = pdf.pages
        self.cached_tables = None
        self.text = "".join(page.extract_text() or "" for page in self.pages)
        self.text_clean = strip_diacritics(self.text.lower())
        self.lang = self.detect_language()
        logger.debug(f"Detected language: {self.lang}")

    @property
    def tables(self):
        if self.cached_tables is None:
            self.cached_tables = [t for page in self.pages for t in (page.extract_tables() or [])]
        return self.cached_tables

    def detect_language(self):
        sample = self.text[:2500] if len(self.text) > 2500 else self.text
        if not sample.strip(): return "en"
        return LANG_MAP.get(self.detector.detect_language_of(sample), "en")


class PDFChecker(TextClassifier):
    def __init__(self):
        super().__init__()
        logger.info("PDFChecker initialized")

    def check_pdf(self, doc, lang=None):
        return self.inspect_pdf(doc, lang=lang)["is_card"]

    def inspect_pdf(self, doc, lang=None):
        opened = isinstance(doc, (str, Path))
        unreadable = {"category": "UNREADABLE", "is_card": False, "is_program": False, "links": []}
        try:
            if opened: doc = pymupdf.open(str(doc))
            if doc.page_count == 0:
                return unreadable
            if not lang:
                sample = "".join(doc.load_page(i).get_text() for i in range(min(3, doc.page_count)))
                lang = detect_lang(sample)
            return self.classify_pdf(doc, lang=lang)
        except Exception as e:
            logger.warning(f"PDF check failed ({doc}): {e}")
            return unreadable
        finally:
            if opened and isinstance(doc, pymupdf.Document):
                doc.close()

    @staticmethod
    def pdf_links(doc, text_urls=False):
        links = []
        for page in doc:
            for link in page.get_links():
                uri = (link.get("uri") or "").strip()
                if uri.lower().startswith(("http://", "https://")) and uri not in links \
                        and not NON_CONTENT_LINK.match(uri):
                    links.append(uri)
            if not text_urls:
                continue
            for uri in TEXT_URL.findall(page.get_text()):
                uri = uri.rstrip(".,;:)]")
                if uri not in links and not NON_CONTENT_LINK.match(uri):
                    links.append(uri)
        return links

    def course_vocabulary(self, text_clean, lang):
        fa = self.anchors["field_presence_anchors"]
        kws = {kw for f in ("course_name", "semester") for kw in get_anchors_for_lang(fa[f], lang)}
        return sum(len(re.findall(r"\b" + re.escape(kw) + r"\b", text_clean)) for kw in kws)

    @staticmethod
    def repeated_header_count(text_clean):
        return min(len(ECTS_HEADER_LINE.findall(text_clean)), len(TEACHER_HEADER_LINE.findall(text_clean)))

    @staticmethod
    def is_course_table(text):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) < 30:
            return False
        numbers = sum(bool(NUMBER_LINE.match(line)) for line in lines)
        return numbers / len(lines) >= TABLE_NUMBER_RATIO

    def classify_pdf(self, doc, lang="en", pdf=None):
        text = ""
        n = doc.page_count
        sample_pages = {0, 1, 2}
        if n > 5:
            sample_pages |= {round(i * (n - 1) / 8) for i in range(9)}

        for i in sorted(sample_pages):
            if i < doc.page_count:
                text += doc.load_page(i).get_text() + "\n"

        first_page_text = strip_diacritics(doc.load_page(0).get_text().lower())
        text_clean = strip_diacritics(text.lower())

        page_check, coverage = self.check_first_page(first_page_text, lang)
        logger.debug(f"Coverage: {coverage}")
        is_not_card = self.is_repetitive(self.repetition_counts(text_clean, lang, text_raw=text))
        found_sections = self.found_sections(text_clean, lang)
        doc_coverage = len(self.present_fields(text_clean, lang))
        repeated_desc = (self.repeated_label_count(text_clean, lang) >= MULTI_CARD_MIN_DESCRIPTIONS or self.repeated_header_count(text_clean) >= MULTI_CARD_MIN_HEADERS)
        data = {}

        source = "rule"

        if repeated_desc:
            category = "MULTI_CARD"
            is_card = True
            is_program = True

        elif is_not_card:
            if len(found_sections) >= 2 and doc.page_count >= 5:
                category = "MULTI_CARD"
                is_card = True
                is_program = True
            else:
                category = "IRRELEVANT"
                is_card = False
                is_program = False
        else:
            if (page_check and coverage >= 4) or (doc_coverage >= 5 and len(found_sections) >= 2):
                category = "SINGLE_CARD"
                is_card = True
                is_program = False
            elif coverage <= 1 and doc_coverage <= 2:
                category = "IRRELEVANT"
                is_card = False
                is_program = False
            elif self.is_course_table(text) and self.course_vocabulary(text_clean, lang) >= COURSE_TABLE_MIN_VOCAB:
                category = "CURRICULUM_TABLE"
                is_card = False
                is_program = True
            else:
                source = "uncertain_fallback"
                label = self.uncertain_fallback(text, rerank_if_down=True, rerank_threshold=RERANK_FALLBACK_THRESHOLD)
                if label == "card":
                    category = "SINGLE_CARD"
                    is_card = True
                    is_program = False
                elif label == "programme":
                    category = "CURRICULUM_TABLE"
                    is_card = False
                    is_program = True
                else:
                    category = "IRRELEVANT"
                    is_card = False
                    is_program = False


        links = self.pdf_links(doc)
        min_links = max(LINK_LIST_MIN_LINKS, LINK_LIST_LINKS_PER_PAGE * n)
        if category == "IRRELEVANT" and len(links) >= min_links:
            category = "LINK_LIST"
        elif category == "CURRICULUM_TABLE":
            text_links = self.pdf_links(doc, text_urls=True)
            if len(text_links) >= min_links:
                category = "LINK_LIST"
                links = text_links

        logger.debug(f"PDF {doc.name} pages={n} lang={lang} category={category} is_card={is_card} coverage={coverage} doc_coverage={doc_coverage} sections={len(found_sections)} links={len(links)} source={source}")

        if category == "SINGLE_CARD" and pdf:
            try:
                card = SubjectCard(pdf, doc, self.anchors, lang=lang)
                data = card.to_dict()
            except Exception as e:
                logger.warning(f"SubjectCard extraction failed: {e}")

        elif category == "MULTI_CARD" and pdf:
            try:
                program = Program(pdf, doc, self.anchors, lang=lang)
                data = {"courses_count": len(program.courses), "extraction_method": program.method, "courses": [c.to_dict() if hasattr(c, "to_dict") else c for c in program.courses]}
            except Exception as e:
                logger.warning(f"Program extraction failed: {e}")

        return {
            "category": category,
            "is_card": is_card,
            "is_program": is_program,
            "coverage": coverage,
            "doc_coverage": doc_coverage,
            "found_sections": found_sections,
            "links": links,
            "data": data,
        }

    def check_first_page(self, text, lang):
        doc_type_anchors = self.anchors['doc_type_anchors']

        positive_kw = get_anchors_for_lang(doc_type_anchors['positive_single_course'], lang)
        first_check = any(kw in text for kw in positive_kw)

        coverage = len(self.present_fields(text, lang))
        return first_check, coverage

    def check_repetition(self, text, lang):
        return self.is_repetitive(self.repetition_counts(text, lang))

def check_pdf(doc, lang=None):
    checker = PDFChecker()
    return checker.check_pdf(doc, lang=lang)
