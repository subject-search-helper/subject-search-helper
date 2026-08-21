''' Checks if pdf file is a course description'''

import pymupdf
import pdfplumber as pdp
from pathlib import Path
import json
from collections import Counter
from .utils import strip_diacritics, get_anchors_for_lang
import re
import logging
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

    def __init__(self, doc: pymupdf.Document):
        """Class that stores all the information about a pdf file.

        Args:
            doc: pymupdf object
        """
        pdf = pdp.open(doc)
        self.pages = pdf.pages
        self.tables = self.get_tables_and_text()
        self.lang = self.detect_language()
        logger.info(f"Detected language: {self.lang}")

    def detect_language(self) -> str:
        '''Detects the language of the PDF using lingua

        Returns:
            str: Language as string
        '''
        detected = self.detector.detect_language_of(self.text)
        return LANG_MAP.get(detected, "en")

    def get_tables_and_text(self) -> list:
        '''Extracts tables and text from the PDF.
        
        Args:
            doc: pymupdf document object
            
        Returns:
            tables: tables extracted from the PDF
        ''' 
        tables = []
        text = ""
        for page in self.pages: 
            tables += page.extract_tables()
            text += page.extract_text() or ""

        self.text = text
        self.text_clean = strip_diacritics(text.lower())
        return tables


class PDFChecker:
    def __init__(self):
        '''Class that checks if pdf file is a course description card.'''
        anchors_path = Path(__file__).parent / 'pdf_anchors.json'
        try:
            with open(anchors_path, 'r', encoding='utf-8') as f:
                self.anchors = json.load(f)
            logger.info(f"PDFChecker initialized")
        except FileNotFoundError:
            logger.error(f"PDFChecker initialization failed: {anchors_path} not found")
            raise
            
    def check_pdf(self, doc: pymupdf.Document, lang: str = "en") -> tuple[bool, bool]:
        '''
            Checks based on couple criteria if the pdf file is a course description card
            
            Args:
                doc: pymupdf document object
                lang: detected language code (e.g. 'pl', 'en', 'de')
            
            Returns:
                tuple[bool, bool]: (is_course_card, is_program)
        '''
        text = ""
        for i in range(min(6, doc.page_count)):
            text += doc.load_page(i).get_text()

        text = strip_diacritics(text.lower())
    
        page_check, coverage = self.check_first_page(text, lang)
        
        logger.info(f"Coverage: {coverage}")

        is_not_card = self.check_repetition(text, lang)

        if not page_check or coverage < 5:
            if is_not_card:
                logger.info("PDF is a program or a couple of course description cards")
                return False, True
            else:
                return False, False
    
        return True, False
         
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

        positive_kw = get_anchors_for_lang(
            doc_type_anchors['positive_single_course'], lang
        )
        first_check = any(kw in text for kw in positive_kw)

        if not first_check:
            negative_kw = get_anchors_for_lang(
                doc_type_anchors['negative_multi_course_plan'], lang
            )
            if any(kw in text for kw in negative_kw):
                first_check = False
    
        coverage = sum(
            1 for field, langs in field_anchors.items()
            if any(kw in text for kw in get_anchors_for_lang(langs, lang))
        )
    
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

