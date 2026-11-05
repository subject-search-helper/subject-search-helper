'''Shared, input-agnostic core (no pymupdf / pdfplumber) used by PDFChecker and PageChecker.'''

import re
import json
import logging
from collections import Counter
from pathlib import Path

from lingua import Language, LanguageDetectorBuilder
from .utils import strip_diacritics, get_anchors_for_lang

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
    Language.LITHUANIAN: "lt",
    Language.TURKISH: "tr",
    Language.DANISH: "da",
    Language.FINNISH: "fi",
    Language.ESTONIAN: "et",
    Language.LATVIAN: "lv",
    Language.SLOVENE: "sl",
    Language.ICELANDIC: "is",
    Language.BOKMAL: "no",
    Language.NYNORSK: "no",
    Language.IRISH: "ga",
    Language.ALBANIAN: "sq",
    Language.BOSNIAN: "bs",
    Language.SERBIAN: "sr",
    Language.MACEDONIAN: "mk",
    Language.UKRAINIAN: "uk",
    Language.RUSSIAN: "ru",
    Language.BELARUSIAN: "be",
    Language.CATALAN: "ca",
    Language.BASQUE: "eu",
    Language.GEORGIAN: "ka",
    Language.ARMENIAN: "hy",
    Language.AZERBAIJANI: "az",
}
DETECTOR = LanguageDetectorBuilder.from_languages(*LANG_MAP.keys()).build()


def detect_lang(text: str, default: str = "en") -> str:
    '''Detects language code of a text using lingua (first 2500 chars).'''
    sample = text[:2500]
    if not sample.strip():
        return default
    return LANG_MAP.get(DETECTOR.detect_language_of(sample), default)


class TextClassifier:
    '''Anchor-based text heuristics shared by all checkers.'''
    SECTIONS = ["learning_outcomes", "content_description",
                "assessment_method", "prerequisites"]

    def __init__(self, anchors_path: str | Path | None = None):
        path = Path(anchors_path) if anchors_path else Path(__file__).parent / "pdf_anchors.json"
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.anchors = json.load(f)
        except FileNotFoundError:
            logger.error(f"Classifier initialization failed: {path} not found")
            raise
        self._normalize_anchors()

    @staticmethod
    def _norm(o):
        '''Recursively lowercases and strips diacritics from all strings in an anchor structure.'''
        if isinstance(o, str):
            return strip_diacritics(o.lower())
        if isinstance(o, list):
            return [TextClassifier._norm(x) for x in o]
        if isinstance(o, dict):
            return {k: TextClassifier._norm(v) for k, v in o.items()}
        return o

    def _normalize_anchors(self):
        '''Normalizes text anchors once (regexes are left untouched), so anchors match
        the diacritic-stripped text even if written with diacritics in the JSON.'''
        for key in ("doc_type_anchors", "field_presence_anchors"):
            if key in self.anchors:
                self.anchors[key] = self._norm(self.anchors[key])
        ws = self.anchors.get("web_signals", {})
        for key in ("url_detail_segments", "url_listing_segments",
                    "url_irrelevant_segments", "url_front_controllers",
                    "url_route_params", "url_id_params", "tab_name_anchors"):
            if key in ws:
                ws[key] = self._norm(ws[key])

    LABEL_SLACK = 35
    LINE_PREFIX = re.compile(r'^[\s\d.,;)(\[\]\-–—•*▪·|/\\#]+')
    ENUMERATOR = re.compile(r'^(?:[ivx]{1,4}|[a-zа-я])[.)]\s+')

    @classmethod
    def label_lines(cls, text_clean: str) -> list[str]:
        '''Lines of the text without leading numbering / bullets (e.g. "1.", "a)", "•").'''
        lines = []
        for line in text_clean.splitlines():
            line = cls.ENUMERATOR.sub('', cls.LINE_PREFIX.sub('', line)).strip()
            if line:
                lines.append(re.sub(r'\s+', ' ', line))
        return lines

    @classmethod
    def is_label_line(cls, line: str, kw: str) -> bool:
        i = line.find(kw)
        if i < 0:
            return False
        if len(line) <= len(kw) + cls.LABEL_SLACK:
            return True
        if i == 0 and line[len(kw):len(kw) + 1] in ('', ' ', ':', '*', '|', '('):
            return True
        return i <= 25 and line[i + len(kw):].lstrip()[:1] == ':'

    def present_fields(self, text_clean: str, lang: str) -> list[str]:
        fa = self.anchors["field_presence_anchors"]
        lines = self.label_lines(text_clean)
        return [f for f, langs in fa.items()
                if any(self.is_label_line(l, kw) for kw in get_anchors_for_lang(langs, lang) for l in lines)]

    def found_sections(self, text_clean: str, lang: str) -> list[str]:
        present = set(self.present_fields(text_clean, lang))
        return [s for s in self.SECTIONS if s in present]

    def repetition_counts(self, text_clean: str, lang: str) -> dict:
        rep = self.anchors["repetition_signals"]
        rx = rep["semester_header_regex"]
        patterns = [rx[l] for l in {lang, "en"} if l in rx]
        semesters = sum(len(re.findall(p, text_clean)) for p in patterns)
        codes = Counter(re.findall(rep["course_code_regex"], text_clean, re.IGNORECASE))
        ects = Counter(re.findall(rep["ects_value_regex"], text_clean))
        logger.info(f"Semester_num: {semesters}, Code_num: {len(codes)}, Ects_num: {len(ects)}")
        return {"semesters": semesters, "codes": len(codes), "ects": len(ects)}

    @staticmethod
    def is_repetitive(c: dict) -> bool:
        return c["semesters"] > 3 or c["codes"] > 2 or c["ects"] > 2

    def rerank_fallback(self, text_sample: str) -> float | None:
        '''Fallback scoring using CrossEncoder reranker on uncertain cases.
        Reranker.predict() returns raw logits (Identity); converts logit to probability 1/(1+exp(-logit))
        so RERANK_FALLBACK_THRESHOLD = 0.08 corresponds to logit >= -2.44.'''
        import math
        try:
            from app.embeddings.reranker import get_reranker
            from .utils import clean_pdf_text
            query = ("Course syllabus and subject description: course title, ECTS credits, "
                     "intended learning outcomes, course contents, syllabus topics, lectures, "
                     "prerequisites, and examination methods.")
            raw = get_reranker().predict(query, [clean_pdf_text(text_sample)])[0]
            if raw is None or math.isnan(float(raw)):
                return None
            return float(1.0 / (1.0 + math.exp(-float(raw))))
        except Exception as e:
            logger.warning(f"Reranker fallback failed: {e}")
            return None
