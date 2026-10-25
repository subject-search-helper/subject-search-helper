'Extracts information from a pdf file which has course information'
import pdfplumber as pdp
import pymupdf4llm
import pymupdf
import re
from .utils import strip_diacritics, get_anchors_for_lang, search_tables_for_field, search_text_near_anchor, clean_pdf_text

ECTS_REGEX = r"(?:\d{1,2}(?:[.,]\d)?\s*(?:ects|cfu|kredyt(?:y|ow)?|credits?|credit(?:o|i)s?|creditos?|kredity|kreditek|credite|studiepunten|hogskolepoang|hp|ects\s*bodovi|πιστωτικες)|(?:ects|cfu|credits?|kredyt(?:y|ow)?)\s*[:\-]?\s*(\d{1,2}(?:[.,]\d)?))"
SEM_REGEX = (
    r"(?:semestr(?:ze|u|alny)?|semester|semestre|cuatrimestre|semestrul|felev)"
    r"\s*[:\-]?\s*(\d{1,2})"
    r"|"
    r"(\d{1,2})\s*(?:er|º|st|nd|rd|th)?\s*"
    r"(?:semestr(?:ze|u)?|semester|semestre|cuatrimestre)"
)

class SubjectCard():
    def __init__(self, pdf: pdp.PDF, doc: pymupdf.Document, anchors: dict, lang: str = "en", description: str = None):
        self.pages = pdf.pages
        self.tables = pdf.tables
        self.text = pdf.text
        self.text_clean = pdf.text_clean
        self.anchors = anchors
        self.lang = lang
        self.ects = self.extract_field('ects', regex=ECTS_REGEX)
        self.semester = self.extract_field('semester', regex=SEM_REGEX)
        self.language = self.extract_field('language_of_instruction')
        self.study_field = self.extract_field('field_of_study')
        self.tittle = self.extract_field('course_name')
        if not self.tittle:
            m = re.search(r'(?i)\b(?:code|kod)\s*[:\-]?\s*([A-Za-z0-9\-_./]+)', self.text)
            if m: self.tittle = m.group(1).strip()
        self.description = description if description is not None else self.get_description(doc)
        self.learning_outcomes = self.extract_section('learning_outcomes')
        self.content = self.extract_section('content_description')
        self.prerequisites = self.extract_section('prerequisites')

    def extract_field(self, field_name: str, regex: str | None = None) -> str | None:
        anchors = get_anchors_for_lang(self.anchors['field_presence_anchors'][field_name], self.lang)
        value = search_tables_for_field(self.tables, anchors)
        if value: 
            return value
        if regex:
            match = re.search(regex, self.text_clean)
            if match:
                return match.group()
        return search_text_near_anchor(self.text, anchors)

    def extract_section(self, target_field: str) -> str | None:
        field_anchors = self.anchors.get('field_presence_anchors', {})
        if target_field not in field_anchors: return None
        target_kws = get_anchors_for_lang(field_anchors[target_field], self.lang)
        if target_field == 'learning_outcomes': target_kws += ['aims', 'objectives', 'competencies']
        elif target_field == 'content_description': target_kws += ['content', 'topics', 'cel przedmiotu']

        all_kws = [kw for f in ['learning_outcomes', 'content_description', 'prerequisites', 'assessment_method'] for kw in get_anchors_for_lang(field_anchors.get(f, {}), self.lang)]
        all_kws += ['aims', 'content', 'bibliography', 'contact', 'hours', 'identification', 'literatura', 'ocena', 'sposob weryfikacji', 'assesment method', 'teaching aids']

        text_to_search = self.description if self.description else self.text
        text_lower = strip_diacritics(text_to_search.lower())

        start_pos = -1
        for kw in target_kws:
            m = re.search(r'(?i)(?:^|\n)[#*\s]*' + re.escape(kw) + r'[#*\s:\-]*\n', text_lower)
            if m: start_pos = m.end(); break
            idx = text_lower.find(kw)
            if idx != -1 and (start_pos == -1 or idx < start_pos): start_pos = idx + len(kw)

        if start_pos == -1: return None

        end_pos = len(text_to_search)
        sub = text_lower[start_pos:]
        boundary_pat = r'(?i)(?:^|\n)[#*\s]*(?:' + '|'.join(map(re.escape, set(all_kws))) + r')[#*\s:\-]*\n'
        m = re.search(boundary_pat, sub[10:])
        if m: end_pos = start_pos + 10 + m.start()

        res = text_to_search[start_pos:end_pos].strip()
        return res if len(res) > 5 else None

    @property
    def comparison_text(self) -> str:
        parts = []
        if self.tittle: parts.append(f"Subject: {self.tittle}")
        if self.ects: parts.append(f"ECTS: {self.ects}")
        if self.learning_outcomes: parts.append(f"Learning outcomes: {self.learning_outcomes}")
        if self.content: parts.append(f"Content: {self.content}")
        if self.prerequisites: parts.append(f"Prerequisites: {self.prerequisites}")
        if len(parts) <= 2:
            clean = clean_pdf_text(self.description)
            parts.append(clean[:1500])
        return "\n".join(parts)

    def get_description(self, doc: pymupdf.Document) -> str:
        return pymupdf4llm.to_markdown(doc)

    def to_dict(self) -> dict:
        return {
            "title": self.tittle,
            "ects": self.ects,
            "semester": self.semester,
            "field_of_study": self.study_field,
            "language": self.language,
            "learning_outcomes": self.learning_outcomes,
            "content": self.content,
            "prerequisites": self.prerequisites,
            "comparison_text": self.comparison_text,
            "description": self.description,
        }
