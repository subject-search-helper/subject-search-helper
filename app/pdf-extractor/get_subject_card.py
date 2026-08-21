'Extracts information from a pdf file which has course information'
import pdfplumber as pdp
import pymupdf4llm
import pymupdf
import re
from .utils import *

ECTS_REGEX = "\\d{1,2}(?:[.,]\\d)?\\s*(?:ects|cfu|kredyt(?:y|ow)?|credits?|credit(?:o|i)s?|creditos?|kredity|kreditek|credite|studiepunten|hogskolepoang|hp|ects\\s*bodovi|πιστωτικες)"
SEM_REGEX = (
    r"(?:semestr(?:ze|u|alny)?|semester|semestre|cuatrimestre|semestrul|felev)"
    r"\s*[:\-]?\s*(\d{1,2})"
    r"|"
    r"(\d{1,2})\s*(?:er|º|st|nd|rd|th)?\s*"
    r"(?:semestr(?:ze|u)?|semester|semestre|cuatrimestre)"
)

class SubjectCard():
    def __init__(self, pdf: pdp.PDF, doc: pymupdf.Document, anchors: dict, lang: str = "en"):
        '''Class that stores all the information about a subject.

        Args:
            pdf: pdfplumber object
            doc: pymupdf object
            anchors: dict with anchors
            lang: language
        '''
        self.pages = pdf.pages
        self.tables = pdf.tables
        self.text = pdf.text
        self.text_clean = pdf.text_clean
        self.anchors = anchors
        self.lang = lang
        self.ects = self._extract_field('ects', regex=ECTS_REGEX)
        self.semester = self._extract_field('semester', regex=SEM_REGEX)
        self.language = self._extract_field('language_of_instruction')
        self.study_field = self._extract_field('field_of_study')
        self.tittle = self._extract_field('course_name')
        self.description = self.get_description(doc)

    def _extract_field(self, field_name:str, regex:str | None=None) -> str | None:
        '''Generic extraction: table lookup, then regex fallback, then text-near-anchor fallback.
        
        Args:
            field_name: name of the field
            regex: regex pattern

        Returns:
            string with the extracted value or None if not found
        '''
        anchors = get_anchors_for_lang(
            self.anchors['field_presence_anchors'][field_name], self.lang
        )
        value = search_tables_for_field(self.tables, anchors)
        if value:
            return value
        if regex:
            match = re.search(regex, self.text_clean)
            if match:
                return match.group()
        return search_text_near_anchor(self.text, anchors)

    def get_description(self, doc: pymupdf.Document) -> str:
        '''Extracts description from the document.

        Args:
            doc: pymupdf object

        Returns:
            description: string with the extracted description
        '''
        description = pymupdf4llm.to_markdown(doc)
        return description
