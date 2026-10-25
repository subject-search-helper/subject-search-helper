''' Checks if pdf file is a course description'''

import pymupdf
import pdfplumber as pdp
from pathlib import Path
import json
from collections import Counter
from .utils import strip_diacritics, get_anchors_for_lang, clean_pdf_text
from .get_subject_card import SubjectCard
from .get_program import Program
import re
import logging
import math
from lingua import Language, LanguageDetectorBuilder

logger = logging.getLogger(__name__)

LANG_MAP = {
    Language.ENGLISH: "en",
    Language.POLISH: "pl",
    Language.GERMAN: "de",
    Language.FRENCH: "fr",
    Language.ITALIAN: "it",
    Language.SPANISH: "es",
    Language.PORTUGUESE: "pt",
    Language.BULGARIAN: "bg",
    Language.DUTCH: "nl",
    Language.CZECH: "cs",
    Language.SLOVAK: "sk",
    Language.HUNGARIAN: "hu",
    Language.ROMANIAN: "ro",
    Language.GREEK: "el",
    Language.SWEDISH: "sv",
    Language.CROATIAN: "hr",
}

class PDF():
    detector = LanguageDetectorBuilder.from_languages(*LANG_MAP.keys()).build()

    def __init__(self, doc):
        pdf = pdp.open(str(doc)) if isinstance(doc, (str, Path)) else pdp.open(doc)
        self.pages = pdf.pages
        self.cached_tables = None
        self.text = "".join(page.extract_text() or "" for page in self.pages)
        self.text_clean = strip_diacritics(self.text.lower())
        self.lang = self.detect_language()
        logger.info(f"Detected language: {self.lang}")

    @property
    def tables(self) -> list:
        if self.cached_tables is None:
            self.cached_tables = [t for page in self.pages for t in (page.extract_tables() or [])]
        return self.cached_tables

    def detect_language(self) -> str:
        '''Detects the language of the PDF using lingua

        Returns:
            str: Language as string
        '''
        sample = self.text[:2500] if len(self.text) > 2500 else self.text
        if not sample.strip(): return "en"
        return LANG_MAP.get(self.detector.detect_language_of(sample), "en")


class PDFChecker:
    def __init__(self):
        '''Class that checks if pdf file is a course description card.'''
        anchors_path = Path(__file__).parent / 'pdf_anchors.json'
        try:
            with open(anchors_path, 'r', encoding='utf-8') as f:
                self.anchors = json.load(f)
            logger.info("PDFChecker initialized")
        except FileNotFoundError:
            logger.error(f"PDFChecker initialization failed: {anchors_path} not found")
            raise

    def check_pdf(self, doc: pymupdf.Document | str | Path, lang: str = None) -> bool:
        if isinstance(doc, (str, Path)): doc = pymupdf.open(str(doc))
        if not lang:
            sample = "".join(doc.load_page(i).get_text() for i in range(min(3, doc.page_count)))
            lang = LANG_MAP.get(PDF.detector.detect_language_of(sample[:2500]), "en") if sample.strip() else "en"
        return self.classify_pdf(doc, lang=lang)["is_card"]

    def classify_pdf(self, doc: pymupdf.Document, lang: str = "en", pdf: PDF = None) -> dict:
        '''
        Classifies pdf into categories:
        - SINGLE_CARD: pojedyncza karta przedmiotu
        - MULTI_CARD: kilka kart przedmiotu w jednym pliku
        - CURRICULUM_TABLE: tabela z przedmiotami / siatka godzin / plan studiów
        - IRRELEVANT: inny dokument
        '''
        text = ""
        sample_pages = [0, 1, 2]
        if doc.page_count > 5:
            sample_pages += [min(10, doc.page_count - 1), min(15, doc.page_count - 1), min(25, doc.page_count - 1)]

        for i in set(sample_pages):
            if i < doc.page_count:
                text += doc.load_page(i).get_text() + "\n"

        first_page_text = strip_diacritics(doc.load_page(0).get_text().lower())
        text_clean = strip_diacritics(text.lower())

        page_check, coverage = self.check_first_page(first_page_text, lang)
        logger.info(f"Coverage: {coverage}")

        is_not_card = self.check_repetition(text_clean, lang)

        field_anchors = self.anchors['field_presence_anchors']
        syllabus_sections = ["learning_outcomes", "content_description", "assessment_method", "prerequisites"]
        found_sections = [sec for sec in syllabus_sections if any(kw in text_clean for kw in get_anchors_for_lang(field_anchors.get(sec, {}), lang))]
        doc_coverage = sum(1 for field, langs in field_anchors.items() if any(kw in text_clean for kw in get_anchors_for_lang(langs, lang)))

        data = {}

        if is_not_card:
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
            else:
                score = self.rerank_fallback(text[:1500])
                if score >= 0.52:
                    category = "SINGLE_CARD"
                    is_card = True
                    is_program = False
                else:
                    category = "IRRELEVANT"
                    is_card = False
                    is_program = False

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
            "data": data,
        }

    def rerank_fallback(self, text_sample: str) -> float:
        '''Fallback scoring using CrossEncoder reranker on uncertain cases'''
        try:
            from app.embeddings.reranker import get_reranker
            reranker = get_reranker()
            query = (
                "Course syllabus and subject description: course title, ECTS credits, "
                "intended learning outcomes, course contents, syllabus topics, lectures, "
                "prerequisites, and examination methods."
            )
            raw = reranker.predict(query, [clean_pdf_text(text_sample)])[0]
            return 1.0 / (1.0 + math.exp(-raw))
        except Exception as e:
            logger.warning(f"Reranker fallback failed: {e}")
            return 0.5

    def check_first_page(self, text: str, lang: str) -> tuple[bool, int]:
        '''
        Checks based on the first page if the pdf file is a course description card
        
        Args:
            text: text from the first page
            lang: detected language code
        
        Returns:
            tuple[bool, int]: Tuple of (is_course_card, coverage)
        '''
        doc_type_anchors = self.anchors['doc_type_anchors']
        field_anchors = self.anchors['field_presence_anchors']

        positive_kw = get_anchors_for_lang(doc_type_anchors['positive_single_course'], lang)
        first_check = any(kw in text for kw in positive_kw)

        if not first_check:
            negative_kw = get_anchors_for_lang(doc_type_anchors['negative_multi_course_plan'], lang)
            if any(kw in text for kw in negative_kw): first_check = False

        coverage = sum(1 for field, langs in field_anchors.items() if any(kw in text for kw in get_anchors_for_lang(langs, lang)))
        return first_check, coverage

    def check_repetition(self, text: str, lang: str) -> bool:
        '''
        Checks based on regex and anchors if pdf file is a syllabus or couple of course descriptions
        
        Args:
            text: Text from the pdf file
            lang: detected language code
            
        Returns:
            bool: True if in the pdf file courses repeat.
        '''
        repetition_anchors = self.anchors['repetition_signals']
        semester_regexes = repetition_anchors['semester_header_regex']

        patterns = []
        if lang in semester_regexes:
            patterns.append(semester_regexes[lang])
        if lang != "en" and "en" in semester_regexes:
            patterns.append(semester_regexes["en"])

        lang_keywords = []
        for pattern in patterns:
            lang_keywords += re.findall(pattern, text)

        semester_num = Counter(lang_keywords)

        course_code_re = repetition_anchors['course_code_regex']
        ects_re = repetition_anchors['ects_value_regex']

        code_num = Counter(re.findall(course_code_re, text, re.IGNORECASE))
        ects_num = Counter(re.findall(ects_re, text))

        logger.info(f"Semester_num: {semester_num}, Code_num: {code_num}, Ects_num: {ects_num}")

        if sum(semester_num.values()) > 3 or len(code_num) > 2 or len(ects_num) > 2:
            return True

        return False

def check_pdf(doc: pymupdf.Document | str | Path, lang: str = None) -> bool:
    checker = PDFChecker()
    return checker.check_pdf(doc, lang=lang)
