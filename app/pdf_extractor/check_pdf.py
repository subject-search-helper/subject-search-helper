""" Checks if pdf file is a course description"""

import logging
import re
from pathlib import Path

import pymupdf

from .text_classifier import TextClassifier, detect_lang
from .utils import get_anchors_for_lang, strip_diacritics

logger = logging.getLogger(__name__)

RERANK_FALLBACK_THRESHOLD = 0.08
NUMBER_LINE = re.compile(r"^\(?\d{1,3}(?:[.,]\d{1,2})?\)?$")
TABLE_NUMBER_RATIO = 0.15
LINK_LIST_MIN_LINKS = 5
LINK_LIST_LINKS_PER_PAGE = 2
MULTI_CARD_MIN_DESCRIPTIONS = 3
MULTI_CARD_MIN_HEADERS = 3
ECTS_HEADER_LINE = re.compile(r"^ects(?: credits?)?\s*:\s*\d", re.MULTILINE)
TEACHER_HEADER_LINE = re.compile(r"^(?:teachers?|course leaders?|lecturers?|instructors?|professors?|course coordinators?)\s*:", re.MULTILINE)
TEXT_URL = re.compile(r"https?://[^\s<>\"]+", re.IGNORECASE)
NON_CONTENT_LINK = re.compile(r"^https?://(?:[\w-]+\.)*(?:teams\.microsoft\.com|teams\.live\.com|meet\.google\.com|zoom\.us|webex\.com"
    r"|facebook\.com|instagram\.com|linkedin\.com|youtube\.com|youtu\.be|twitter\.com|x\.com|tiktok\.com"
    r"|wa\.me|t\.me|tinyurl\.com|bit\.ly|t\.ly|lc\.cx|l1nk\.dev|ow\.ly|is\.gd|goo\.gl|forms\.gle)(?:[/:?#]|$)",
    re.IGNORECASE)
COURSE_TABLE_MIN_VOCAB = 2

class PDFChecker(TextClassifier):
    def __init__(self):
        '''Initialization of Text Classifier'''        
        super().__init__()
        logger.info("PDFChecker initialized")

    def check_pdf(self, doc: str | Path | pymupdf.Document, lang: str | None = None) -> bool:
        '''Checks if the pdf is a subject card or couple of cards

        Args:
            doc (str or Path or pymupdf.Document): open pdf or path to the file
            lang (str, optional): Language of the pdf. Defaults to None.

        Returns:
            bool: True if is card or multi card
        '''        
        return self.inspect_pdf(doc, lang)["is_card"]

    def inspect_pdf(self, doc: str | Path | pymupdf.Document, lang: str | None = None) -> dict:
        '''Checks pdf 

        Args:
            doc (str or Path or pymupdf.Document): open pdf or path to the file
            lang (str, optional): Language of the pdf. Defaults to None.

        Returns:
            dict: classification result or unreadable
        '''        
        opened = isinstance(doc, (str, Path))
        unreadable = {"category": "UNREADABLE", "is_card": False, "is_program": False, "links": [], "source": "error"}
        try:
            if opened:
                doc = pymupdf.open(str(doc))
            if doc.page_count == 0:
                return unreadable
            if not lang:
                sample = "".join(doc.load_page(page_index).get_text() for page_index in range(min(3, doc.page_count)))
                lang = detect_lang(sample)
            return self.classify_pdf(doc, lang)
        except Exception as error:
            logger.warning(f"PDF check failed ({doc}): {error}")
            return unreadable
        finally:
            if opened and isinstance(doc, pymupdf.Document):
                doc.close()

    @staticmethod
    def pdf_links(doc: pymupdf.Document, text_urls: bool = False) -> list:
        '''Finds all links http in pdf file without social media, online meetings or forms

        Args:
            doc (pymupdf.Document): open pdf
            text_urls (bool, optional): should urls as text be found. Defaults to False.

        Returns:
            list: found links
        '''        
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

    def course_vocabulary(self, text_clean: str, lang: str) -> int:
        '''Counts how many times are found anchors semester and course_name

        Args:
            text_clean (str): text without special characters and lowercase 
            lang (str): Language of the pdf.

        Returns:
            int: number of how many times these anchors are found
        '''        
        field_anchors = self.anchors["field_presence_anchors"]
        keywords = {keyword for field in ("course_name", "semester") for keyword in get_anchors_for_lang(field_anchors[field], lang)}
        return sum(len(re.findall(r"\b" + re.escape(keyword) + r"\b", text_clean)) for keyword in keywords)

    @staticmethod
    def repeated_header_count(text_clean: str) -> int:
        '''Counts headers after "ects" or "teacher"

        Args:
            text_clean (str): text without special characters and lowercase

        Returns:
            int: lower number from these two
        '''        
        return min(len(ECTS_HEADER_LINE.findall(text_clean)), len(TEACHER_HEADER_LINE.findall(text_clean)))

    @staticmethod
    def is_course_table(text: str) -> bool:
        '''Checks if the text is a table with subjects like curriculum

        Args:
            text (str): raw text

        Returns:
            bool: True if the text looks like a course table
        '''        
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) < 30:
            return False
        numbers = sum(bool(NUMBER_LINE.match(line)) for line in lines)
        return numbers / len(lines) >= TABLE_NUMBER_RATIO

    @staticmethod
    def sample_text(doc: pymupdf.Document) -> str:
        '''Takes text from chosen pages of the pdf

        Args:
            doc (pymupdf.Document): open pdf

        Returns:
            str: raw text from the chosen pages
        '''        
        page_count = doc.page_count
        sample_pages = {0, 1, 2}
        if page_count > 5:
            sample_pages |= {round(page_index * (page_count - 1) / 8) for page_index in range(9)}
        return "".join(doc.load_page(page_index).get_text() + "\n" for page_index in sorted(sample_pages) if page_index < page_count)

    def has_many_cards(self, text_clean: str, lang: str) -> bool:
        '''Checks if in the file there is a couple of subject cards

        Args:
            text_clean (str): text without special characters and lowercase
            lang (str): Language of the pdf.

        Returns:
            bool: True if there is a couple of cards, False if not
        '''        
        return (self.repeated_label_count(text_clean, lang) >= MULTI_CARD_MIN_DESCRIPTIONS
                or self.repeated_header_count(text_clean) >= MULTI_CARD_MIN_HEADERS)

    def rule_category(self, text: str, text_clean: str, lang: str, page_count: int, page_check: bool, coverage: int, doc_coverage: int, found_sections: list) -> str | None:
        '''Decides in which category put the pdf

        Args:
            text (str): raw text
            text_clean (str): text without special characters and lowercase
            lang (str): language of the pdf.
            page_count (int): number of pages
            page_check (bool): True if on first page there is sth which shows that this pdf is a subject card
            coverage (int): found labels on first page
            doc_coverage (int): found label in text
            found_sections (list): found sections like prerequisites, content

        Returns:
            str or None: category or None if the rules don't decide
        '''        
        if self.has_many_cards(text_clean, lang):
            return "MULTI_CARD"
        if self.is_repetitive(self.repetition_counts(text_clean, lang, text_raw = text)):
            return "MULTI_CARD" if len(found_sections) >= 2 and page_count >= 5 else "IRRELEVANT"
        if (page_check and coverage >= 4) or (doc_coverage >= 5 and len(found_sections) >= 2):
            return "SINGLE_CARD"
        if coverage <= 1 and doc_coverage <= 2:
            return "IRRELEVANT"
        if self.is_course_table(text) and self.course_vocabulary(text_clean, lang) >= COURSE_TABLE_MIN_VOCAB:
            return "CURRICULUM_TABLE"
        return None

    def fallback_category(self, text: str) -> tuple:
        '''Fallback for uncertain files

        Args:
            text (str): raw text

        Returns:
            tuple (str, str): SINGLE_CARD, CURRICULUM_TABLE or IRRELEVANT and source of the decision
        '''
        label, source = self.uncertain_fallback(text, rerank_if_down = True, rerank_threshold = RERANK_FALLBACK_THRESHOLD)
        return {"card": "SINGLE_CARD", "programme": "CURRICULUM_TABLE"}.get(label, "IRRELEVANT"), source

    def find_link_list(self, doc: pymupdf.Document, category: str) -> tuple:
        '''Changes category from IRRELEVANT or CURRICULUM_TABLE to LINK_LIST if there is a lot of links

        Args:
            doc (pymupdf.Document): open pdf
            category (str): category of the document

        Returns:
            tuple: category of the document and list of links
        '''        
        links = self.pdf_links(doc)
        min_links = max(LINK_LIST_MIN_LINKS, LINK_LIST_LINKS_PER_PAGE * doc.page_count)
        if category == "IRRELEVANT" and len(links) >= min_links:
            return "LINK_LIST", links
        if category == "CURRICULUM_TABLE":
            text_links = self.pdf_links(doc, text_urls = True)
            if len(text_links) >= min_links:
                return "LINK_LIST", text_links
        return category, links

    def classify_pdf(self, doc: pymupdf.Document, lang: str = "en") -> dict:
        '''Classifies pdf based on signals and rules

        Args:
            doc (pymupdf.Document): open pdf
            lang (str, optional): language of the pdf. Defaults to "en".

        Returns:
            dict: dictionary with all signals
        '''        
        text = self.sample_text(doc)
        first_page_text = strip_diacritics(doc.load_page(0).get_text().lower())
        text_clean = strip_diacritics(text.lower())

        page_check, coverage = self.check_first_page(first_page_text, lang)
        logger.debug(f"Coverage: {coverage}")
        found_sections = self.found_sections(text_clean, lang)
        doc_coverage = len(self.present_fields(text_clean, lang))

        category = self.rule_category(text, text_clean, lang, doc.page_count, page_check, coverage, doc_coverage, found_sections)
        source = "rule"
        if category is None:
            category, source = self.fallback_category(text)

        is_card = category in ("SINGLE_CARD", "MULTI_CARD")
        is_program = category in ("MULTI_CARD", "CURRICULUM_TABLE")
        category, links = self.find_link_list(doc, category)

        logger.debug(f"PDF {doc.name} pages={doc.page_count} lang={lang} category={category} is_card={is_card} coverage={coverage} doc_coverage={doc_coverage} sections={len(found_sections)} links={len(links)} source={source}")

        return {
            "category": category,
            "is_card": is_card,
            "is_program": is_program,
            "coverage": coverage,
            "doc_coverage": doc_coverage,
            "found_sections": found_sections,
            "links": links,
            "source": source,
        }

    def check_first_page(self, text: str, lang: str) -> tuple:
        '''Checks first page if anchors are found and counts how many times

        Args:
            text (str): first page text without special characters and lowercase
            lang (str): language of the pdf.

        Returns:
            tuple (bool, int): True if a subject card phrase is found, and number of found fields
        '''        
        doc_type_anchors = self.anchors['doc_type_anchors']

        positive_kw = get_anchors_for_lang(doc_type_anchors['positive_single_course'], lang)
        first_check = any(keyword in text for keyword in positive_kw)

        coverage = len(self.present_fields(text, lang))
        return first_check, coverage


def check_pdf(doc: str | Path | pymupdf.Document, lang: str | None = None) -> bool:
    '''Creates PDFChecker and checks if the pdf is a subject card

    Args:
        doc (str or Path or pymupdf.Document): open pdf or path to the file
        lang (str): language of the pdf. Defaults to None.

    Returns:
        bool: True if pdf is a subject card
    '''    
    checker = PDFChecker()
    return checker.check_pdf(doc, lang)
