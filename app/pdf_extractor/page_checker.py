'''Heuristic classifier deciding whether a web page is a course description card.'''

import re
from collections import Counter
from urllib.parse import urlsplit, unquote, parse_qsl

from .text_classifier import TextClassifier, detect_lang
from .page_content import PageContent
from .utils import strip_diacritics, get_anchors_for_lang

import logging
logger = logging.getLogger(__name__)

class PageChecker(TextClassifier):
    def __init__(self, anchors_path=None):
        super().__init__(anchors_path)
        ws = self.anchors["web_signals"]
        self._detail = set(ws["url_detail_segments"])
        self._listing = set(ws["url_listing_segments"])
        self._irrelevant = set(ws["url_irrelevant_segments"])
        self._query_listing = ws["url_query_listing_regex"]
        self._front = set(ws["url_front_controllers"])
        self._route_params = set(ws["url_route_params"])
        self._id_params = set(ws["url_id_params"])
        self._tabs = ws.get("tab_name_anchors", {})

    @staticmethod
    def _clean_label(s: str) -> str:
        s = re.sub(r'^[\s#*_>\-•|]+', '', s or "")
        s = re.sub(r'[\s*_:|]+$', '', s)
        return re.sub(r'\s+', ' ', strip_diacritics(s.lower()))

    def _field_labels(self, field: str, lang: str) -> set[str]:
        kws = list(get_anchors_for_lang(
            self.anchors["field_presence_anchors"].get(field, {}), lang))
        kws += get_anchors_for_lang(self._tabs.get(field, {}), lang)
        return {self._clean_label(k) for k in kws}

    @staticmethod
    def _is_label(cand: str, labels: set[str], slack: int = 15) -> bool:
        '''Whole candidate equals an anchor or starts with it plus a short remainder.
        Short anchors (<4 chars, e.g. 'hp') require equality.'''
        for a in labels:
            if cand == a:
                return True
            if len(a) >= 4 and cand.startswith(a) and len(cand) <= len(a) + slack:
                return True
        return False

    def label_candidates(self, page: PageContent) -> list[tuple[str, str]]:
        out = []
        for h in page.headings:
            out.append(("heading", self._clean_label(h)))
        for t in page.tables:
            if not t:
                continue
            for c in t[0]:
                out.append(("th", self._clean_label(c)))
            for row in t:    
                if row and len(row) > 1:
                    out.append(("kv", self._clean_label(row[0])))
        for line in page.text.splitlines():
            m = re.match(r'^\s*(?:[-*•]\s*)?(?:\*\*|__)?([^:|\n]{2,60}?)(?:\*\*|__)?\s*:(?:\*\*|__)?(?:\s|$)', line)
            if m:
                out.append(("kv", self._clean_label(m.group(1))))
            elif re.fullmatch(r'\s*(\*\*|__)[^*_\n]{2,60}(\*\*|__)\s*', line):
                out.append(("bold", self._clean_label(line)))
        return [(k, l) for k, l in out if l]

    def label_hits(self, cands, lang: str) -> dict[str, bool]:
        fields = set(self.anchors["field_presence_anchors"]) | set(self._tabs)
        return {f: any(self._is_label(l, self._field_labels(f, lang)) for _, l in cands)
                for f in fields}

    def repeated_sections(self, cands, lang: str) -> int:
        '''Max number of repeats of a section heading. >=2 suggests several cards on one page.'''
        counts = Counter()
        for kind, l in cands:
            if kind in ("heading", "bold"):
                for f in self.SECTIONS:
                    if self._is_label(l, self._field_labels(f, lang)):
                        counts[f] += 1
        return max(counts.values(), default=0)

    def url_signal(self, url: str | None) -> float:
        '''+1 (+0.5 bonus for a digit in the slug) for detail pages, -1 for listings/other, 0 unknown.

        Besides path segments it reads route parameters (e.g. ?r=course/view) and id parameters
        (e.g. ?id=2548). The last path segment is split into tokens only when an id is present,
        otherwise it may be a title slug and is matched as a whole.'''
        if not url:
            return 0.0
        parts = urlsplit(url)
        q = {k.lower(): v for k, v in parse_qsl(parts.query)}
        segs = [re.sub(r'\.(?:html?|php|aspx?)$', '', unquote(s).lower())
                for s in parts.path.split('/') if s]
        segs = [s for s in segs if s not in self._front]

        if not segs and not q:
            return -1.0                                       # home page
        if parts.query and re.search(self._query_listing, "?" + parts.query.lower()):
            return -1.0                                       # pagination, filters, sorting
        if any(s in self._irrelevant for s in segs):
            return -1.0

        has_id = bool(self._id_params & q.keys()) or any(re.fullmatch(r'\d{3,}', s) for s in segs)

        def toks(s):
            return [s] + re.split(r'[-_]', s)

        prefix = [t for s in segs[:-1] for t in toks(s)]
        last = toks(segs[-1]) if (segs and has_id) else segs[-1:]
        route = [t for k in self._route_params & q.keys()
                 for t in re.split(r'[/\-_.]', q[k].lower())]
        tail = last + route

        listing_in_tail = any(t in self._listing for t in tail)
        detail_in_prefix = any(t in self._detail for t in prefix)
        detail_in_tail = any(t in self._detail for t in tail)
        bonus = 0.5 if segs and re.search(r'\d', segs[-1]) else 0.0

        if detail_in_prefix:
            return -1.0 if (listing_in_tail and not has_id) else 1.0 + bonus
        if listing_in_tail and not has_id:
            return -1.0
        if detail_in_tail:
            return 1.0 + bonus if has_id else -1.0            # anchor without id => listing
        return 0.0

    def features(self, page: PageContent, lang: str | None = None) -> dict:
        lang = lang or detect_lang(page.text)
        cands = self.label_candidates(page)
        hits = self.label_hits(cands, lang)
        return {
            "lang": lang,
            "sections": sum(hits.get(s, False) for s in self.SECTIONS),
            "coverage": sum(hits[f] for f in self.anchors["field_presence_anchors"]),
            "url": self.url_signal(page.url),
            "repeated_sections": self.repeated_sections(cands, lang),
        }

    def classify(self, page: PageContent, lang: str | None = None) -> dict:
        '''Rule-based version, provisional thresholds (to be replaced by a fitted model).'''
        f = self.features(page, lang)
        if f["repeated_sections"] >= 2 and f["sections"] >= 2:
            cat = "MULTI_CARD"
        elif f["sections"] >= 2 and f["coverage"] >= 4 and f["url"] >= 0:
            cat = "SINGLE_CARD"
        elif f["coverage"] <= 1 and f["sections"] == 0:
            cat = "IRRELEVANT"
        else:
            cat = "UNCERTAIN"
        return {"category": cat, "is_card": cat == "SINGLE_CARD", "features": f}

    
    def check_page(self, page: PageContent, lang: str | None = None) -> bool:
        return self.classify(page, lang)["is_card"]


def check_page(markdown: str, url: str | None = None, lang: str | None = None) -> bool:

    if not markdown or not markdown.strip():
        return False
    try:
        checker = PageChecker()
        return checker.check_page(PageContent.from_markdown(markdown, url=url), lang=lang)

    except Exception as e:
        logger.warning(f"Page check failed ({url}): {e}")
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

