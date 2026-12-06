"""Heuristic classifier deciding whether a web page is a course description card."""

import logging
import re
from collections import Counter
from urllib.parse import parse_qsl, unquote, urlsplit

from .llm_fallback import llm_is_card
from .page_content import PageContent
from .text_classifier import SECTIONS, TextClassifier, detect_lang
from .utils import (
    BOLD_LINE_REGEX,
    HEADING_REGEX,
    check_language_from_url,
    get_anchors_for_lang,
    strip_diacritics,
)

logger = logging.getLogger(__name__)

MD_LINK = re.compile(r"\[([^\]]*)\]\(\s*(https?://[^)\s]+)")
ECTS_MAX = 20
MIN_TEMPLATE_VOTES = 2
NUMBER_REGEX = r'(\d{1,3}(?:[.,]\d{1,2})?)(?![\d.,]*\d)'
DEFINITION_LABEL = re.compile(r'[^\W\d_][^|#*:\n]{0,40}')

class PageChecker(TextClassifier):
    def __init__(self, anchors_path=None):
        '''Loads anchors 

        Args:
            anchors_path (str, optional): path to the anchors file. Defaults to None.
        '''
        super().__init__(anchors_path)
        web_signals = self.anchors["web_signals"]
        self.url_detail_words = set(web_signals["url_detail_segments"])
        self.url_listing_words = set(web_signals["url_listing_segments"])
        self.url_irrelevant_words = set(web_signals["url_irrelevant_segments"])
        self.listing_query_regex = web_signals["url_query_listing_regex"]
        self.front_controllers = set(web_signals["url_front_controllers"])
        self.route_params = set(web_signals["url_route_params"])
        self.id_params = set(web_signals["url_id_params"])
        self.irrelevant_hosts = set(web_signals.get("url_irrelevant_host_labels", []))
        self.tab_anchors = web_signals.get("tab_name_anchors", {})
        self.labels_cache: dict[tuple[str, str], frozenset[str]] = {}
        self.template_verdicts: dict[str, list[bool]] = {}
        self.hour_anchors = web_signals.get("workload_hours_anchors", {})

    @staticmethod
    def clean_label(text):  
        '''Cleans label

        Args:
            text (str): label to clean

        Returns:
            str: cleaned label in lowercase
        '''
        text = re.sub(r'^[\s#*_>\-•|]+', '', text or "")
        text = re.sub(r'[\s*_:|]+$', '', text)
        text = re.sub(r'(?:\s*\([^()]*\))+\s*$', '', text)
        return re.sub(r'\s+', ' ', strip_diacritics(text.lower()))

    def field_labels(self, field, lang):
        '''Takes anchors of the field in the language and in English

        Args:
            field (str): name of the field
            lang (str): language of the page

        Returns:
            frozenset: cleaned labels of the field
        '''
        key = (field, lang)
        if key not in self.labels_cache:
            keywords = list(get_anchors_for_lang(
                self.anchors["field_presence_anchors"].get(field, {}), lang))
            keywords += get_anchors_for_lang(self.tab_anchors.get(field, {}), lang)
            self.labels_cache[key] = frozenset(self.clean_label(keyword) for keyword in keywords)
        return self.labels_cache[key]

    @staticmethod
    def is_label(candidate, labels, slack=15, need_value=False):
        '''Checks if the text is one of the labels

        Args:
            candidate (str): text to check
            labels (frozenset): labels to compare with
            slack (int, optional): how many characters longer than the label the text can be. Defaults to 15.
            need_value (bool, optional): text has to have something after the label. Defaults to False.

        Returns:
            bool: True if the text matches a label
        '''
        for anchor in labels:
            if candidate == anchor and not need_value:
                return True
            if need_value and not candidate.startswith(anchor + " "):
                continue
            if len(anchor) >= 4 and candidate.startswith(anchor) and len(candidate) <= len(anchor) + slack:
                return True
        return False

    def heading_candidates(self, page):
        '''Takes possible labels from headings

        Args:
            page (PageContent): page with url, text, headings and tables

        Returns:
            list: pairs of (kind, label)
        '''
        return [("heading", self.clean_label(heading)) for heading in page.headings]

    def table_candidates(self, page):
        '''Takes possible labels from the first row, first column and bold text of tables

        Args:
            page (PageContent): page with url, text, headings and tables

        Returns:
            list: pairs of (kind, label)
        '''
        candidates = []
        for table in page.tables:
            if not table:
                continue
            for cell in table[0]:
                candidates.append(("th", self.clean_label(cell)))
            for row in table:
                if row and len(row) > 1:
                    candidates.append(("kv", self.clean_label(row[0])))
                    bold = re.match(r'\s*\*\*([^*|]{3,80})\*\*', row[0])
                    if bold:
                        candidates.append(("bold", self.clean_label(bold.group(1))))
                elif len(row) == 1 and row[0].strip().endswith(":"):
                    candidates.append(("kv", self.clean_label(row[0])))
        return candidates

    def line_candidates(self, page):
        '''Takes possible labels from lines with a colon, bold lines and short lines

        Args:
            page (PageContent): page with url, text, headings and tables

        Returns:
            list: pairs of (kind, label)
        '''
        candidates = []
        for line in page.text.splitlines():
            match = re.match(r'^\s*(?:[-*•]\s*)?(?:\*\*|__)?([^:|\n]{2,60}?)(?:\*\*|__)?\s*:(?:\*\*|__)?(?:\s|$)', line)
            if match:
                candidates.append(("kv", self.clean_label(match.group(1))))
            elif BOLD_LINE_REGEX.fullmatch(line):
                candidates.append(("bold", self.clean_label(line)))
            elif (re.fullmatch(r'[^\W\d_][^|#*:\n]{1,58}[^\s.,;!?)]', line.strip())
                  and 2 <= len(line.split()) <= 8):
                candidates.append(("line", self.clean_label(line)))
        return candidates

    def definition_candidates(self, page):
        '''Takes short lines followed by other text, like terms in a definition list

        Args:
            page (PageContent): page with url, text, headings and tables

        Returns:
            list: pairs of (kind, label)
        '''
        candidates = []
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        for line, next_line in zip(lines, lines[1:]):
            if not (DEFINITION_LABEL.fullmatch(line) and 1 <= len(line.split()) <= 4
                    and not line.startswith(('#', '*', '-', '|'))):
                continue
            if not next_line.startswith('|'):
                candidates.append(("dl", self.clean_label(line)))
        return candidates

    def label_candidates(self, page):
        '''Joins possible labels from all parts of the page

        Args:
            page (PageContent): page with url, text, headings and tables

        Returns:
            list: pairs of (kind, label) without empty labels
        '''
        candidates = (self.heading_candidates(page) + self.table_candidates(page)
                      + self.line_candidates(page) + self.definition_candidates(page))
        return [(kind, label) for kind, label in candidates if label]

    def label_hits(self, candidates, lang):
        '''Checks which fields of a subject card are on the page

        Args:
            candidates (list): pairs of (kind, label) found on the page
            lang (str): language of the page

        Returns:
            dict: field name and True if it was found
        '''
        fields = set(self.anchors["field_presence_anchors"]) | set(self.tab_anchors)
        return {field: any(self.is_label(label, self.field_labels(field, lang), need_value=(kind == "line")) for kind, label in candidates)
                for field in fields}

    def section_labels(self, page, candidates):
        '''Takes section titles in the order they appear on the page

        Args:
            page (PageContent): page with url, text, headings and tables
            candidates (list): pairs of (kind, label) found on the page

        Returns:
            list: section titles, or headings and bold labels if there are none
        '''
        labels, prev_label, text_between = [], None, ""
        for line in page.text.splitlines():
            heading_match = HEADING_REGEX.match(line)
            bold_match = BOLD_LINE_REGEX.fullmatch(line)
            pipe_match = re.fullmatch(r'\s*\|\s*([^|*#\n]{2,60}?)\s*', line)
            if heading_match or bold_match or pipe_match:
                label = self.clean_label(heading_match.group(1) if heading_match else (pipe_match.group(1) if pipe_match else line))
                if label and not (label == prev_label and not text_between.strip()):
                    labels.append(label)
                prev_label, text_between = label, ""
            else:
                text_between += line
        if not labels:  
            labels = [label for kind, label in candidates if kind in ("heading", "bold")]
        return labels

    def repeated_sections(self, page, candidates, lang):
        '''Measures how often sections repeat

        Args:
            page (PageContent): page with url, text, headings and tables
            candidates (list): pairs of (kind, label) found on the page
            lang (str): language of the page

        Returns:
            int: 2 or more if at least two sections repeat, otherwise 1 or 0
        '''
        counts = Counter()
        for label in self.section_labels(page, candidates):
            for field in SECTIONS:
                if self.is_label(label, self.field_labels(field, lang)):
                    counts[(field, label)] += 1
        per_field = Counter()
        for (field, _), count in counts.items():
            per_field[field] = max(per_field[field], count)
        repeat_counts = sorted(per_field.values(), reverse=True)
        if not repeat_counts:
            return 0
        return repeat_counts[1] if len(repeat_counts) >= 2 and repeat_counts[1] >= 2 else min(repeat_counts[0], 1)

    def ects_anchors(self):
        '''Prepares ECTS words and regexes

        Returns:
            frozenset: ECTS words
        '''
        if not hasattr(self, "ects_words"):
            ects_fields = self.anchors["field_presence_anchors"].get("ects", {})
            self.ects_words = frozenset(self.clean_label(anchor) for anchor_list in ects_fields.values() for anchor in anchor_list if self.clean_label(anchor))
            alternatives = "|".join(re.escape(anchor) for anchor in sorted(self.ects_words, key=len, reverse=True))
            self.number_before_ects = re.compile(r'(?<![\w.,])' + NUMBER_REGEX + r'[\s*_(]{0,4}(?:' + alternatives + r')(?!\w)')
            self.number_after_ects = re.compile(r'(?<!\w)(?:' + alternatives + r')(?!\w)[\s:|*_\-–()]{0,20}' + NUMBER_REGEX)
        return self.ects_words

    def ects_values(self, page):
        '''Finds numbers next to ECTS words in text and tables

        Args:
            page (PageContent): page with url, text, headings and tables

        Returns:
            list: sorted unique numbers
        '''
        ects_words = self.ects_anchors()
        text = strip_diacritics(page.text.lower())
        values = self.number_before_ects.findall(text) + self.number_after_ects.findall(text)
        for table in page.tables:
            for row, next_row in zip(table, table[1:] + [None]):
                cells = [self.clean_label(cell) for cell in row]
                for cell_index, cell in enumerate(cells):
                    if cell not in ects_words:
                        continue
                    if cell_index + 1 < len(row):                                    
                        values += re.findall(r'^\s*' + NUMBER_REGEX, str(row[cell_index + 1]))
                    if next_row and cell_index < len(next_row):                               
                        values += re.findall(r'^\s*' + NUMBER_REGEX, str(next_row[cell_index]))
        return sorted({float(value.replace(',', '.')) for value in values})

    def out_of_scope_host(self, url):
        '''Checks if the host of the url is ignored

        Args:
            url (str): url of the page

        Returns:
            bool: True if the host is ignored
        '''
        return bool(url) and bool(self.irrelevant_hosts & set(urlsplit(url).netloc.lower().split('.')))

    def url_signal(self, url):
        '''Scores if the url looks like a page of a single subject

        Args:
            url (str): url of the page

        Returns:
            float: -1.0 for listing or irrelevant, 0.0 for neutral, 1.0 or 1.5 for a detail page
        '''
        if not url:
            return 0.0
        parts = urlsplit(url)
        query_params = {key.lower(): value for key, value in parse_qsl(parts.query)}
        segments = [re.sub(r'\.(?:html?|php|aspx?)$', '', unquote(segment).lower())
                for segment in parts.path.split('/') if segment]
        segments = [segment for segment in segments if segment not in self.front_controllers]

        if self.out_of_scope_host(url):
            return -1.0                                       
        if not segments and not query_params:
            return -1.0                                       
        if parts.query and re.search(self.listing_query_regex, "?" + parts.query.lower()):
            return -1.0                                       
        if any(segment in self.url_irrelevant_words for segment in segments):
            return -1.0

        has_id = bool(self.id_params & query_params.keys()) or any(re.fullmatch(r'\d{3,}', segment) for segment in segments)

        def split_tokens(segment):
            '''Splits a url segment on '-' and '_'

            Args:
                segment (str): part of the url path

            Returns:
                list: whole segment and its parts
            '''
            return [segment] + re.split(r'[-_]', segment)

        earlier_tokens = [token for segment in segments[:-1] for token in split_tokens(segment)]
        last_tokens = split_tokens(segments[-1]) if (segments and has_id) else segments[-1:]
        route_tokens = [token for key in self.route_params & query_params.keys()
                 for token in re.split(r'[/\-_.]', query_params[key].lower())]
        end_tokens = last_tokens + route_tokens

        listing_in_tail = any(token in self.url_listing_words for token in end_tokens)
        detail_in_prefix = any(token in self.url_detail_words for token in earlier_tokens)
        detail_in_tail = any(token in self.url_detail_words for token in end_tokens)
        bonus = 0.5 if (segments and re.search(r'\d', segments[-1])) or (self.id_params & query_params.keys()) else 0.0

        if detail_in_prefix:
            return -1.0 if (listing_in_tail and not has_id) else 1.0 + bonus
        if listing_in_tail and not has_id:
            return -1.0
        if detail_in_tail:
            return 1.0 + bonus if has_id else -1.0            
        return 0.0

    @staticmethod
    def label_text(page):
        '''Takes short lines without links to detect the language of labels

        Args:
            page (PageContent): page with url, text, headings and tables

        Returns:
            str: short lines joined together
        '''
        short_lines = []
        for line in page.text.splitlines():
            stripped = re.sub(r'^[\s#*_>\-•|]+|[\s*_:|]+$', '', line)
            if stripped and '](' not in line and len(stripped.split()) <= 4 and re.search(r'[^\W\d_]{3}', stripped):
                short_lines.append(stripped)
        return "\n".join(short_lines)

    def hit_score(self, hits):
        '''Scores found fields to compare two languages

        Args:
            hits (dict): field name and True if it was found

        Returns:
            tuple (int, int): number of sections and number of fields
        '''
        sections = sum(hits.get(section, False) for section in SECTIONS)
        fields = sum(hits[field] for field in self.anchors["field_presence_anchors"])
        return sections, fields

    def detect_hits(self, page, candidates, lang=None):
        '''Chooses the language and finds fields, taking the language of labels if it finds more

        Args:
            page (PageContent): page with url, text, headings and tables
            candidates (list): pairs of (kind, label) found on the page
            lang (str, optional): language of the page, detected if None. Defaults to None.

        Returns:
            tuple (str, dict): language and found fields
        '''
        if lang:
            return lang, self.label_hits(candidates, lang)
        lang = detect_lang(page.text)
        hits = self.label_hits(candidates, lang)
        for other_lang in (detect_lang(self.label_text(page), default = lang), check_language_from_url(page.url)):
            if not other_lang or other_lang == lang:
                continue
            other_hits = self.label_hits(candidates, other_lang)
            if self.hit_score(other_hits) > self.hit_score(hits):
                lang, hits = other_lang, other_hits
        return lang, hits

    def has_hours(self, candidates, lang):
        '''Checks if there is a label with hours

        Args:
            candidates (list): pairs of (kind, label) found on the page
            lang (str): language of the page

        Returns:
            bool: True if the label was found
        '''
        hour_labels = frozenset(self.clean_label(anchor) for anchor in get_anchors_for_lang(self.hour_anchors, lang))
        return any(self.is_label(label, hour_labels) for kind, label in candidates)

    def features(self, page, lang=None):
        '''Collects all signals of the page

        Args:
            page (PageContent): page with url, text, headings and tables
            lang (str, optional): language of the page, detected if None. Defaults to None.

        Returns:
            dict: lang, sections, coverage, url, repeated_sections, ects, ects_min and hours
        '''
        candidates = self.label_candidates(page)
        lang, hits = self.detect_hits(page, candidates, lang)
        ects_numbers = self.ects_values(page)
        ects_min = min(ects_numbers) if ects_numbers else None
        hours = self.has_hours(candidates, lang)

        return {
            "lang": lang,
            "sections": sum(hits.get(section, False) for section in SECTIONS),
            "coverage": sum(hits[field] for field in self.anchors["field_presence_anchors"]) + (hours and not hits.get("ects", False)),
            "url": self.url_signal(page.url),
            "repeated_sections": self.repeated_sections(page, candidates, lang),
            "ects": hits.get("ects", False) and (ects_min is None or ects_min <= ECTS_MAX),
            "ects_min": ects_min,
            "hours": hours
        }

    def classify(self, page, lang=None):
        '''Chooses the category of the page based on rules

        Args:
            page (PageContent): page with url, text, headings and tables
            lang (str, optional): language of the page, detected if None. Defaults to None.

        Returns:
            dict: category, is_card, links and features
        '''
        features = self.features(page, lang)
        if self.out_of_scope_host(page.url):
            category = "IRRELEVANT"         
        elif features["repeated_sections"] >= 2 and features["sections"] >= 2:
            category = "MULTI_CARD"
        elif features["sections"] >= 2 and features["coverage"] >= 4 and (features["url"] > 0 or (features["url"] == 0 and (features["ects"] or features["hours"]))):
            category = "SINGLE_CARD"
        elif features["url"] >= 1.5 and features["ects"] and features["sections"] <= 1:
            category = "STUB_CARD"
        elif features["sections"] <= 1 and features["url"] < 1:
            category = "IRRELEVANT"
        else:
            category = "UNCERTAIN"
        links = self.pdf_links(page.text) if category == "STUB_CARD" else []
        return {"category": category, "is_card": category in ("SINGLE_CARD", "MULTI_CARD"), "links": links, "features": features}

    @classmethod
    def pdf_links(cls, markdown):
        '''Finds links to pdf files

        Args:
            markdown (str): text of the page

        Returns:
            list: unique pdf links
        '''
        markdown = re.sub(r"-\n\s*", "-", markdown or "")
        markdown = re.sub(r"\(([^()\s]*)\n\s*([^()\s]*)\)", r"(\1\2)", markdown)
        links = []
        for _, url in MD_LINK.findall(markdown):
            if re.search(r"\.pdf(?:$|[?#])", url, re.IGNORECASE) and url not in links:
                links.append(url)
        return links

    def url_template(self, url):
        '''Creates a pattern of the url shared by similar pages

        Args:
            url (str): url of the page

        Returns:
            str or None: pattern, None if there is no url
        '''
        if not url:
            return None
        parts = urlsplit(url)
        segments = [segment for segment in parts.path.lower().split('/') if segment]
        path_parts = [re.sub(r'\d+', '#', segment) for segment in segments[:-1]] + (["*"] if segments else [])
        query_parts = sorted(f"{key}={re.sub(r'[0-9]+', '#', value)}" if key in self.route_params else key
                   for key, value in ((key.lower(), value.lower()) for key, value in parse_qsl(parts.query)))
        return parts.netloc.lower().removeprefix("www.") + "/" + "/".join(path_parts) + ("?" + "&".join(query_parts) if query_parts else "")

    def template_verdict(self, template):
        '''Takes the answer from earlier LLM answers for the same url pattern

        Args:
            template (str): url pattern

        Returns:
            bool or None: answer if there are enough equal ones, otherwise None
        '''
        votes = self.template_verdicts.get(template, []) if template else []
        if len(votes) >= MIN_TEMPLATE_VOTES and len(set(votes)) == 1:
            return votes[0]
        return None

    def llm_verdict(self, page, template):
        '''Asks the LLM and saves the answer for the url pattern

        Args:
            page (PageContent): page with url, text, headings and tables
            template (str): url pattern

        Returns:
            bool or None: True if the page is a card, None if the LLM does not answer
        '''
        title = page.headings[0] if page.headings else None
        try:
            verdict = llm_is_card(page.text, url=page.url, title=title)
        except Exception as error:
            logger.warning(f"LLM call failed ({page.url}): {error}")
            return None
        if verdict is not None and template:
            self.template_verdicts.setdefault(template, []).append(verdict)
        return verdict

    def inspect_page(self, page, lang=None, use_llm=True):
        '''Classifies the page, for uncertain ones uses the url pattern or the LLM

        Args:
            page (PageContent): page with url, text, headings and tables
            lang (str, optional): language of the page, detected if None. Defaults to None.
            use_llm (bool, optional): use the LLM for uncertain pages. Defaults to True.

        Returns:
            dict: category, is_card, links and source of the decision
        '''
        classification = self.classify(page, lang)
        output = {"category": classification["category"], "is_card": classification["is_card"], "links": classification["links"]}
        source = "rule"
        if classification["category"] == "UNCERTAIN":
            source = "llm_off"
            if use_llm:
                template = self.url_template(page.url)
                verdict = self.template_verdict(template)
                source = "template"
                if verdict is None:
                    verdict = self.llm_verdict(page, template)
                    source = "no_llm" if verdict is None else "llm"
                output["is_card"] = bool(verdict)
        output["source"] = source
        logger.debug(f"PAGE {page.url} category={output['category']} is_card={output['is_card']} source={source} features={classification['features']}")
        return output

    def check_page(self, page, lang=None, use_llm=True):
        '''Checks if the page is a subject card or many cards

        Args:
            page (PageContent): page with url, text, headings and tables
            lang (str, optional): language of the page, detected if None. Defaults to None.
            use_llm (bool, optional): use the LLM for uncertain pages. Defaults to True.

        Returns:
            bool: True if the page is a card
        '''
        return self.inspect_page(page, lang, use_llm)["is_card"]

def check_page(markdown, url=None, lang=None):
    '''Creates PageChecker and checks if the markdown is a subject card

    Args:
        markdown (str): text of the page
        url (str, optional): url of the page. Defaults to None.
        lang (str, optional): language of the page, detected if None. Defaults to None.

    Returns:
        bool: True if the page is a card, False for empty text or error
    '''

    if not markdown or not markdown.strip():
        return False
    try:
        checker = PageChecker()
        return checker.check_page(PageContent.from_markdown(markdown, url=url), lang=lang)

    except Exception as error:
        logger.warning(f"Page check failed ({url}): {error}")
        return False


if __name__ == "__main__":

    '''
        Do oceny strony czy jest kartą przedmiotu potrzebne jest:

        page:

        {
            "key": "0a3bf610a7881969",
            "url": "https://www.auth.gr/en/category/job-announcements/",
            "normalized_url": "https://auth.gr/en/category/job-announcements",
            "redirected_url": "https://www.auth.gr/en/category/job-announcements/",
            "description": null,
            "tables": [],
            "forms": { 
                "raw_md": "Αυτός ο ιστότοπος χρησιμοποιεί cookies.\n\nΧρησιμοποιούμε cookies για τη συλλογή πληροφοριών σχετικά με τη χρήση του ιστοτόπου μας από τους\nεπισκέπτες, με στόχο την κάλυψη των αναγκών των περισσοτέρων επισκεπτών και τη βελτίωση του\nπεριεχομένου του ιστοτόπου μας καθώς και τη διευκόλυνση του ιστοτόπου μας. Πληροφορίες\n\nΡυθμίσεις Cookies Δε Συμφωνώ Συμφωνώ\n\nΑυτός ο ιστότοπος χρησιμοποιεί cookies.\n\nΧρησιμοποιούμε cookies για τη συλλογή πληροφοριών σχετικά με τη χρήση του ιστοτόπου μας από τους\nεπισκέπτες, με στόχο την κάλυψη των αναγκών των περισσοτέρων επισκεπτών και τη βελτίωση του\nπεριεχομένου του ιστοτόπου μας καθώς και τη διευκόλυνση του ιστοτόπου μας.\n\nNecessaryAlways Active\n\nNecessary cookies are required to enable the basic features of this site, such as providing secure\nlog-in or adjusting your consent preferences. These cookies do not store any personally identifiable\ndata.\n\nNo cookies to display.\n\nAnalytics\n\nAnalytical cookies are used to understand how visitors interact with the website. These cookies help\nprovide information on metrics such as the number of visitors, bounce rate, traffic source, etc.\n\n  * Cookie\nGoogle Tag Manager\n\n  * Duration\n360000\n\n  * Description\n\nΔε Συμφωνώ  Save My Preferences  Συμφωνώ\n\nΕπικαιρότητα\n\n## Job announcements\n\n## Accessibility\n\nText\n\nBigger text\n\nLine height\n\nText align\n\nReadable font\n\nVisual\n\nContrast\n\nGrayscale\n\nHide images\n\nPause animations\n\nOrientation\n\nHighlight links\n\nReading mask\n\nOutline focus\n\nSitemap\n\nPage structure\n\n",
                "fit_md": "Αυτός ο ιστότοπος χρησιμοποιεί cookies.\n\nΧρησιμοποιούμε cookies για τη συλλογή πληροφοριών σχετικά με τη χρήση του ιστοτόπου μας από τους\nεπισκέπτες, με στόχο την κάλυψη των αναγκών των περισσοτέρων επισκεπτών και τη βελτίωση του\nπεριεχομένου του ιστοτόπου μας καθώς και τη διευκόλυνση του ιστοτόπου μας. Πληροφορίες\n\nΡυθμίσεις Cookies Δε Συμφωνώ Συμφωνώ\n\nΑυτός ο ιστότοπος χρησιμοποιεί cookies.\n\nΧρησιμοποιούμε cookies για τη συλλογή πληροφοριών σχετικά με τη χρήση του ιστοτόπου μας από τους\nεπισκέπτες, με στόχο την κάλυψη των αναγκών των περισσοτέρων επισκεπτών και τη βελτίωση του\nπεριεχομένου του ιστοτόπου μας καθώς και τη διευκόλυνση του ιστοτόπου μας.\n\nNecessaryAlways Active\n\nNecessary cookies are required to enable the basic features of this site, such as providing secure\nlog-in or adjusting your consent preferences. These cookies do not store any personally identifiable\ndata.\n\nNo cookies to display.\n\nAnalytics\n\nAnalytical cookies are used to understand how visitors interact with the website. These cookies help\nprovide information on metrics such as the number of visitors, bounce rate, traffic source, etc.\n\n  * Cookie\nGoogle Tag Manager\n\n  * Duration\n360000\n\n  * Description\n\nΔε Συμφωνώ  Save My Preferences  Συμφωνώ\n\nΕπικαιρότητα\n\n## Job announcements\n\nText\n\nBigger text\n\nLine height\n\nText align\n\nReadable font\n\nVisual\n\nContrast\n\nGrayscale\n\nHide images\n\nPause animations\n\nOrientation\n\nHighlight links\n\nReading mask\n\nOutline focus\n\nSitemap\n\nPage structure\n\n",
            }
        }

    Potrzebny jest url i raw_md. 

        from app.pdf_extractor import PageChecker, PageContent

        self.page_checker = PageChecker()  

        page = PageContent.from_markdown(result.markdown.raw_markdown, url=result.redirected_url or result.url)
        is_card = self.page_checker.check_page(page)
        
    lub na zapisanym pliku z pages:

        is_card = check_page(page["forms"]["raw_md"], url=page.get("redirected_url") or page.get("url"))

    
    '''

