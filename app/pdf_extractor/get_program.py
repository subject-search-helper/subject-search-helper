''' Extracts information about subject from a curriculum PDF'''

import re
import io
import pymupdf
import pdfplumber as pdp
from .utils import strip_diacritics, get_anchors_for_lang, clean_pdf_text
from .get_subject_card import SubjectCard

class SubPDF:
    def __init__(self, doc):
        self.doc = doc
        self.pages = doc
        self.text = "\n".join(p.get_text() for p in doc)
        self.text_clean = strip_diacritics(self.text.lower())
        self.tables = []

class Program:
    def __init__(self, pdf: pdp.PDF, doc: pymupdf.Document, anchors: dict = None, lang: str = "en"):
        self.pdf = pdf
        self.doc = doc
        self.anchors = anchors or {}
        self.lang = lang
        self.courses, self.method = self.extract_courses()

    def extract_courses(self):
        courses = self.extract_by_toc()
        if len(courses) >= 2: return courses, "toc"
        courses = self.extract_by_page_classification()
        if len(courses) >= 2: return courses, "page_classification"
        courses = self.extract_by_markdown_split()
        if len(courses) >= 2: return courses, "markdown_split"
        return [self.card_from_pages(0, self.doc.page_count - 1)], "fallback"

    def card_from_pages(self, start_page: int, end_page: int, title: str = None) -> SubjectCard:
        sub_doc = pymupdf.open()
        sub_doc.insert_pdf(self.doc, from_page=start_page, to_page=end_page)
        desc = "\n".join(self.doc[p].get_text() for p in range(start_page, end_page + 1))
        card = SubjectCard(SubPDF(sub_doc), sub_doc, self.anchors, lang=self.lang, description=desc)
        if title and not card.tittle: card.tittle = title
        return card

    def extract_by_toc(self):
        try:
            toc = self.doc.get_toc()
            if not toc or len(toc) < 2: return []
            valid_entries = []
            for item in toc:
                lvl, title, page = item[0], item[1].strip(), item[2]
                if 0 < page <= self.doc.page_count:
                    t_clean = strip_diacritics(title.lower())
                    if not any(ign in t_clean for ign in ["table of contents", "spis tresci", "sommaire", "inhaltsverzeichnis"]):
                        valid_entries.append((lvl, title, page))
            if len(valid_entries) < 2: return []
            courses = []
            for i in range(len(valid_entries)):
                _, title, start_p = valid_entries[i]
                end_p = valid_entries[i + 1][2] - 1 if i + 1 < len(valid_entries) else self.doc.page_count
                s_idx, e_idx = max(0, start_p - 1), min(self.doc.page_count - 1, max(start_p - 1, end_p - 1))
                courses.append(self.card_from_pages(s_idx, e_idx, title=title))
            return courses
        except Exception:
            return []

    def extract_by_page_classification(self):
        try:
            doc_type_anchors = self.anchors.get("doc_type_anchors", {})
            field_anchors = self.anchors.get("field_presence_anchors", {})
            rep_signals = self.anchors.get("repetition_signals", {})
            positive_kw = get_anchors_for_lang(doc_type_anchors.get("positive_single_course", {}), self.lang)
            course_name_kw = get_anchors_for_lang(field_anchors.get("course_name", {}), self.lang)
            sections = ["learning_outcomes", "content_description", "assessment_method", "prerequisites"]
            ects_re = re.compile(rep_signals.get("ects_value_regex", r"\bects\b"), re.IGNORECASE)
            code_re = re.compile(r"(?i)\b(?:code|kod|course\s*code|module\s*code|identifi(?:cation|catif))\b")
            start_pages = []
            for p_idx in range(self.doc.page_count):
                txt = self.doc[p_idx].get_text()
                if not txt.strip(): continue
                txt_clean = strip_diacritics(txt.lower())
                first_part = txt_clean[:500]
                has_code = bool(code_re.search(first_part))
                has_card_kw = any(kw in first_part for kw in positive_kw + course_name_kw)
                has_ects = bool(ects_re.search(txt_clean))
                found_sections = sum(1 for sec in sections if any(kw in txt_clean for kw in get_anchors_for_lang(field_anchors.get(sec, {}), self.lang)))
                if (has_code or has_card_kw) and (has_ects or found_sections >= 1):
                    start_pages.append(p_idx)
            if len(start_pages) < 2: return []
            courses = []
            for i in range(len(start_pages)):
                s_page = start_pages[i]
                e_page = start_pages[i + 1] - 1 if i + 1 < len(start_pages) else self.doc.page_count - 1
                courses.append(self.card_from_pages(s_page, e_page))
            return courses
        except Exception:
            return []

    def extract_by_markdown_split(self):
        try:
            full_text = "\n\n".join(p.get_text() for p in self.doc)
            split_patterns = [
                r"(?m)(?=^#{1,2}\s+(?:Course|Subject|Module|Karta|Sylabus|Fiche|Asignatura)\b)",
                r"(?m)(?=(?:^|\n)\s*(?:CODE|Course Code|Kod przedmiotu)\s*[:\-]\s*[A-Za-z0-9\-_]+)",
                r"(?m)(?=(?:^|\n)\s*##\s*\*\*IDENTIFICATION\*\*)",
            ]
            chunks = []
            for pat in split_patterns:
                parts = [p.strip() for p in re.split(pat, full_text) if len(p.strip()) > 100]
                if len(parts) >= 2: chunks = parts; break
            if len(chunks) < 2: return []
            courses = []
            for chunk in chunks:
                dummy_doc = pymupdf.open()
                p = dummy_doc.new_page()
                p.insert_text((50, 50), chunk)
                courses.append(SubjectCard(SubPDF(dummy_doc), dummy_doc, self.anchors, lang=self.lang, description=chunk))
            return courses if len(courses) >= 2 else []
        except Exception:
            return []
