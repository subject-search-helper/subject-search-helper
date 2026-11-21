"""Text Classifier used by PDFChecker and PageChecker."""

import re
import json
import logging
from collections import Counter
from functools import lru_cache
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

TOKEN = re.compile(r"\w+")
LOOSE_STOP = frozenset("of the a an and for in on to de la le les del des du di da do der die das und "
                       "i w z na o e y en el los las".split())

SECTIONS = ["learning_outcomes", "content_description", "assessment_method", "prerequisites"]
LABEL_SLACK = 35
LINE_PREFIX = re.compile(r'^[\s\d.,;)(\[\]\-–—•*▪·|/\\#]+')
ENUMERATOR = re.compile(r'^(?:[ivx]{1,4}|[a-zа-я])[.)]\s+')
LOOSE_MAX_LINE = 100
LOOSE_HEAD_TOKENS = 8
LABEL_PREFIX_MAX = 80
PARENS = re.compile(r'\s*\([^()]*\)')


def detect_lang(text, default="en"):
    """Detects language code of a text using lingua."""
    sample = text[:2500]
    if not sample.strip():
        return default
    return LANG_MAP.get(DETECTOR.detect_language_of(sample), default)


class TextClassifier:
    def __init__(self, anchors_path=None):
        path = Path(anchors_path) if anchors_path else Path(__file__).parent / "pdf_anchors.json"
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.anchors = json.load(f)
        except FileNotFoundError:
            logger.error(f"Classifier initialization failed: {path} not found")
            raise
        self.normalize_anchors()

    @staticmethod
    def norm(o):
        if isinstance(o, str):
            return strip_diacritics(o.lower())
        if isinstance(o, list):
            return [TextClassifier.norm(x) for x in o]
        if isinstance(o, dict):
            return {k: TextClassifier.norm(v) for k, v in o.items()}
        return o

    def normalize_anchors(self):
        for key in ("doc_type_anchors", "field_presence_anchors"):
            if key in self.anchors:
                self.anchors[key] = self.norm(self.anchors[key])
        ws = self.anchors.get("web_signals", {})
        for key in ("url_detail_segments", "url_listing_segments",
                    "url_irrelevant_segments", "url_front_controllers",
                    "url_route_params", "url_id_params", "tab_name_anchors"):
            if key in ws:
                ws[key] = self.norm(ws[key])

    @classmethod
    def label_lines(cls, text_clean):
        lines = []
        for line in text_clean.splitlines():
            line = ENUMERATOR.sub('', LINE_PREFIX.sub('', line)).strip()
            if line:
                lines.append(re.sub(r'\s+', ' ', line))
        return lines

    @classmethod
    def is_label_line(cls, line, kw):
        i = line.find(kw)
        if i < 0:
            return cls.is_loose_label_line(line, kw)
        if len(line) <= len(kw) + LABEL_SLACK:
            return True
        if i == 0 and line[len(kw):len(kw) + 1] in ('', ' ', ':', '*', '|', '('):
            return True
        return i <= 25 and line[i + len(kw):].lstrip()[:1] == ':'

    @staticmethod
    @lru_cache(maxsize=None)
    def anchor_tokens(kw):
        return tuple(t for t in TOKEN.findall(kw) if t not in LOOSE_STOP)

    @classmethod
    def label_part(cls, line):
        i = line.find(':')
        label = line[:i] if 0 < i <= LABEL_PREFIX_MAX else line
        return PARENS.sub('', label).strip(' *:')

    @classmethod
    def is_loose_label_line(cls, line, kw):
        need = cls.anchor_tokens(kw)
        if len(need) < 2:
            return False
        colon = line.find(':')
        if not 0 < colon <= LABEL_PREFIX_MAX and len(line) > LOOSE_MAX_LINE:
            return False
        label = cls.label_part(line)
        if ',' in label or label.endswith('.'):
            return False          
        head = TOKEN.findall(label)[:LOOSE_HEAD_TOKENS]

        def hit(t):
            if len(t) <= 4:
                return t in head
            stem = t[:max(4, len(t) - 2)]
            return any(w.startswith(stem) for w in head)

        return all(hit(t) for t in need)

    @classmethod
    def is_repeat_label_line(cls, line, kw):
        i = line.find(kw)
        if i < 0:
            return cls.is_loose_label_line(line, kw)
        if i == 0 and line[len(kw):len(kw) + 1] in ('', ' ', ':', '*', '|', '('):
            return True
        if len(kw.split()) >= 2 and len(line) <= len(kw) + LABEL_SLACK:
            return True
        return i <= 25 and line[i + len(kw):].lstrip()[:1] == ':'

    def repeated_label_count(self, text_clean, lang, fields=("content_description", "prerequisites")):
        best = 0
        for field in fields:
            kws = get_anchors_for_lang(self.anchors["field_presence_anchors"][field], lang)
            labels = Counter(self.label_part(l) for l in self.label_lines(text_clean)
                            if any(self.is_repeat_label_line(l, kw) for kw in kws))
            best = max(best, max(labels.values(), default=0))
        return best


    def present_fields(self, text_clean, lang):
        fa = self.anchors["field_presence_anchors"]
        lines = self.label_lines(text_clean)
        return [f for f, langs in fa.items()
                if any(self.is_label_line(l, kw) for kw in get_anchors_for_lang(langs, lang) for l in lines)]

    def found_sections(self, text_clean, lang):
        present = set(self.present_fields(text_clean, lang))
        return [s for s in SECTIONS if s in present]

    def repetition_counts(self, text_clean, lang, text_raw=None):
        rep = self.anchors["repetition_signals"]
        rx = rep["semester_header_regex"]
        patterns = [rx[l] for l in {lang, "en"} if l in rx]
        semesters = sum(len(re.findall(p, text_clean)) for p in patterns)
        if text_raw is not None:
            codes = Counter(re.findall(rep["course_code_regex"], text_raw))
        else:
            codes = Counter(re.findall(rep["course_code_regex"], text_clean, re.IGNORECASE))
        ects = Counter(re.findall(rep["ects_value_regex"], text_clean))
        logger.debug(f"Semester_num: {semesters}, Code_num: {len(codes)}, Ects_num: {len(ects)}")
        return {"semesters": semesters, "codes": len(codes), "ects": len(ects)}

    @staticmethod
    def is_repetitive(c):
        return c["semesters"] > 3 or c["codes"] > 2 or c["ects"] > 2

    def uncertain_fallback(self, text, url=None, title=None, rerank_if_down=False, rerank_threshold=0.08):
            try:
                from .llm_fallback import llm_label
                label = llm_label(text, url=url, title=title)
            except Exception as e:
                logger.warning(f"Fallback failed: {e}")
                label = None
            if label is not None:
                logger.debug(f"Fallback llm label={label}")
                return label
            if rerank_if_down:
                score = self.rerank_fallback(text[:1500])
                logger.debug(f"Fallback rerank score={score} threshold={rerank_threshold}")
                if score is not None and score >= rerank_threshold:
                    logger.debug("Fallback rerank label=card")
                    return "card"
            logger.debug("Fallback default label=other")
            return "other"

    def rerank_fallback(self, text_sample):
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
