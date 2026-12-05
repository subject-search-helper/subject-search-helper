"""Text Classifier used by PDFChecker and PageChecker."""

import re
import json
import logging
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from lingua import Language, LanguageDetectorBuilder
from .utils import strip_diacritics, get_anchors_for_lang, clean_pdf_text
from app.embeddings.reranker import get_reranker
from app.embeddings.run_embeddings import get_comparison_text
from .llm_fallback import llm_label
from app.paths import PDF_ANCHORS_FILE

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
    '''Detects language of the text

    Args:
        text (str): text
        default (str, optional): language returned if detection fails. Defaults to "en".

    Returns:
        str: language of the text
    '''    
    sample = text[:2500]
    if not sample.strip():
        return default
    return LANG_MAP.get(DETECTOR.detect_language_of(sample), default)


class TextClassifier:
    def __init__(self, anchors_path=None):
        '''Loads anchors from the file and normalizes them

        Args:
            anchors_path (str, optional): path to the anchors file. Defaults to None.
        '''       

        path = Path(anchors_path) if anchors_path else PDF_ANCHORS_FILE
        try:
            with open(path, "r", encoding="utf-8") as file:
                self.anchors = json.load(file)
        except FileNotFoundError:
            logger.error(f"Classifier initialization failed: {path} not found")
            raise
        self.normalize_anchors()

    @staticmethod
    def norm(value):
        '''Changes text to lowercase without diacritics

        Args:
            value (str or list or dict): data to normalize

        Returns:
            str or list or dict: normalized data
        '''     
        if isinstance(value, str):
            return strip_diacritics(value.lower())
        if isinstance(value, list):
            return [TextClassifier.norm(item) for item in value]
        if isinstance(value, dict):
            return {key: TextClassifier.norm(item) for key, item in value.items()}
        return value

    def normalize_anchors(self):
        '''Normalizes anchors and url words
        '''        
        for key in ("doc_type_anchors", "field_presence_anchors"):
            if key in self.anchors:
                self.anchors[key] = self.norm(self.anchors[key])
        web_signals = self.anchors.get("web_signals", {})
        for key in ("url_detail_segments", "url_listing_segments",
                    "url_irrelevant_segments", "url_front_controllers",
                    "url_route_params", "url_id_params", "tab_name_anchors"):
            if key in web_signals:
                web_signals[key] = self.norm(web_signals[key])

    @classmethod
    def label_lines(cls, text_clean):
        '''Splits text into lines and removes numbering and signs from their beginning

        Args:
            text_clean (str): text without diacritics in lowercase

        Returns:
            list: cleaned non-empty lines
        '''       
        lines = []
        for line in text_clean.splitlines():
            line = ENUMERATOR.sub('', LINE_PREFIX.sub('', line)).strip()
            if line:
                lines.append(re.sub(r'\s+', ' ', line))
        return lines

    @staticmethod
    def starts_with_keyword(line, keyword):
        '''Checks if line starts with anchor 

        Args:
            line (str): cleaned line
            keyword (str): anchor

        Returns:
            bool: True if line starts with anchor
        '''        
        return line.startswith(keyword) and line[len(keyword):len(keyword) + 1] in ('', ' ', ':', '*', '|', '(')

    @staticmethod
    def has_colon_after(line, keyword, position):
        '''Checks if after anchor there is a colon

        Args:
            line (str): cleaned line
            keyword (str): anchor
            position (int): position of anchor in line

        Returns:
            bool: True if there is a colon after anchor
        '''        
        return position <= 25 and line[position + len(keyword):].lstrip()[:1] == ':'

    @classmethod
    def is_label_line(cls, line, keyword):
        '''Checks if the line is a label with the anchor

        Args:
            line (str): cleaned line
            keyword (str): anchor

        Returns:
            bool: True if the line is a label
        '''        
        position = line.find(keyword)
        if position < 0:
            return cls.is_loose_label_line(line, keyword)
        if len(line) <= len(keyword) + LABEL_SLACK:
            return True
        return cls.starts_with_keyword(line, keyword) or cls.has_colon_after(line, keyword, position)

    @staticmethod
    @lru_cache(maxsize=None)
    def anchor_tokens(keyword):
        '''Splits anchor into words

        Args:
            keyword (str): anchor

        Returns:
            tuple: important words of the anchor
        '''        
        return tuple(token for token in TOKEN.findall(keyword) if token not in LOOSE_STOP)

    @classmethod
    def label_part(cls, line):
        '''Takes the label from the line

        Args:
            line (str): cleaned line

        Returns:
            str: label
        '''         
        position = line.find(':')
        label = line[:position] if 0 < position <= LABEL_PREFIX_MAX else line
        return PARENS.sub('', label).strip(' *:')

    @staticmethod
    def token_in_words(token, words):
        '''Checks if a word from anchor is in the label

        Args:
            token (str): word from anchor
            words (list): first words of the label

        Returns:
            bool: True if word is found
        '''        
        if len(token) <= 4:
            return token in words
        stem = token[:max(4, len(token) - 2)]
        return any(word.startswith(stem) for word in words)

    @classmethod
    def is_loose_label_line(cls, line, keyword):
        '''Checks if all words of the anchor are in the label

        Args:
            line (str): cleaned line
            keyword (str): anchor with at least two words

        Returns:
            bool: True if the line matches the anchor
        '''        
        needed_tokens = cls.anchor_tokens(keyword)
        if len(needed_tokens) < 2:
            return False
        colon = line.find(':')
        if not 0 < colon <= LABEL_PREFIX_MAX and len(line) > LOOSE_MAX_LINE:
            return False
        label = cls.label_part(line)
        if ',' in label or label.endswith('.'):
            return False          
        head_words = TOKEN.findall(label)[:LOOSE_HEAD_TOKENS]

        return all(cls.token_in_words(token, head_words) for token in needed_tokens)

    @classmethod
    def is_repeat_label_line(cls, line, keyword):
        '''Checks if the line is a label, used to count repeated labels

        Args:
            line (str): cleaned line
            keyword (str): anchor

        Returns:
            bool: True if the line is a label
        '''        
        position = line.find(keyword)
        if position < 0:
            return cls.is_loose_label_line(line, keyword)
        if cls.starts_with_keyword(line, keyword):
            return True
        if len(keyword.split()) >= 2 and len(line) <= len(keyword) + LABEL_SLACK:
            return True
        return cls.has_colon_after(line, keyword, position)

    def repeated_label_count(self, text_clean, lang, fields=("content_description", "prerequisites")):
        '''Counts how many times label repeats

        Args:
            text_clean (str): text without diacritics in lowercase
            lang (str): language of the text
            fields (tuple, optional): fields to check. Defaults to ("content_description", "prerequisites").

        Returns:
            int: highest number of repetitions
        '''        
        lines = self.label_lines(text_clean)
        max_count = 0
        for field in fields:
            keywords = get_anchors_for_lang(self.anchors["field_presence_anchors"][field], lang)
            labels = Counter(self.label_part(line) for line in lines
                            if any(self.is_repeat_label_line(line, keyword) for keyword in keywords))
            max_count = max(max_count, max(labels.values(), default=0))
        return max_count


    def present_fields(self, text_clean, lang):
        '''Finds fields of a subject card in the text

        Args:
            text_clean (str): text without diacritics in lowercase
            lang (str): language of the text

        Returns:
            list: names of found fields
        '''     
        field_anchors = self.anchors["field_presence_anchors"]
        lines = self.label_lines(text_clean)
        return [field for field, langs in field_anchors.items()
                if any(self.is_label_line(line, keyword) for keyword in get_anchors_for_lang(langs, lang) for line in lines)]

    def found_sections(self, text_clean, lang):
        '''Finds description sections like learning outcomes, content

        Args:
            text_clean (str): text without diacritics in lowercase
            lang (str): language of the text

        Returns:
            list: names of found sections
        '''        
        present = set(self.present_fields(text_clean, lang))
        return [section for section in SECTIONS if section in present]

    def repetition_counts(self, text_clean, lang, text_raw=None):
        '''Counts signals that the text is about many subjects

        Args:
            text_clean (str): text without diacritics in lowercase
            lang (str): language of the text
            text_raw (str, optional): raw text used to find course codes. Defaults to None.

        Returns:
            dict: number of semester words, different course codes and different ECTS values
        '''        
        signals = self.anchors["repetition_signals"]
        semester_regex = signals["semester_header_regex"]
        patterns = [semester_regex[code] for code in {lang, "en"} if code in semester_regex]
        semesters = sum(len(re.findall(pattern, text_clean)) for pattern in patterns)
        if text_raw is not None:
            codes = Counter(re.findall(signals["course_code_regex"], text_raw))
        else:
            codes = Counter(re.findall(signals["course_code_regex"], text_clean, re.IGNORECASE))
        ects = Counter(re.findall(signals["ects_value_regex"], text_clean))
        logger.debug(f"Semester_num: {semesters}, Code_num: {len(codes)}, Ects_num: {len(ects)}")
        return {"semesters": semesters, "codes": len(codes), "ects": len(ects)}

    @staticmethod
    def is_repetitive(counts):
        '''Checks if the counts are high enough for many subjects

        Args:
            counts (dict): result of repetition_counts

        Returns:
            bool: True if the text is about many subjects
        '''        
        return counts["semesters"] > 3 or counts["codes"] > 2 or counts["ects"] > 2

    def uncertain_fallback(self, text, url=None, title=None, rerank_if_down=False, rerank_threshold=0.08):
        '''Fallback for uncertain files

        Args:
            text (str): text of the document
            url (str, optional): url of the document. Defaults to None.
            title (str, optional): title of the document. Defaults to None.
            rerank_if_down (bool, optional): use reranker if the LLM does not answer. Defaults to False.
            rerank_threshold (float, optional): minimum score to accept a card. Defaults to 0.08.

        Returns:
            tuple (str, str): label (card, programme or other) and source (llm, reranker or default)
        '''
        try:
            label = llm_label(text, url=url, title=title)
        except Exception as error:
            logger.warning(f"Fallback failed: {error}")
            label = None
        if label is not None:
            logger.debug(f"Fallback llm label={label}")
            return label, "llm"
        if rerank_if_down:
            score = self.rerank_fallback(text[:1500])
            logger.debug(f"Fallback rerank score={score} threshold={rerank_threshold}")
            if score is not None:
                if score >= rerank_threshold:
                    logger.debug("Fallback rerank label=card")
                    return "card", "reranker"
                return "other", "reranker"
        logger.debug("Fallback default label=other")
        return "other", "default"

    def rerank_fallback(self, text_sample):
        '''Scores with the reranker how similar the text is to a subject card

        Args:
            text_sample (str): part of the text

        Returns:
            float or None: score from 0 to 1, None if there is an error
        '''       
        try:
            query = get_comparison_text("en")
            raw = get_reranker().predict(query, [clean_pdf_text(text_sample)])[0]
            if raw is None or math.isnan(float(raw)):
                return None
            return float(1.0 / (1.0 + math.exp(-float(raw))))
        except Exception as error:
            logger.warning(f"Reranker fallback failed: {error}")
            return None
