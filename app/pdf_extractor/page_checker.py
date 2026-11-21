"""Heuristic classifier deciding whether a web page is a course description card."""

import re
from collections import Counter
from urllib.parse import urlsplit, unquote, parse_qsl

from .text_classifier import TextClassifier, detect_lang, SECTIONS
from .page_content import PageContent
from .utils import strip_diacritics, get_anchors_for_lang

import logging
logger = logging.getLogger(__name__)

MD_LINK = re.compile(r"\[([^\]]*)\]\(\s*(https?://[^)\s]+)")
ECTS_MAX = 20
TEMPLATE_VOTES = 2
NUM = r'(\d{1,3}(?:[.,]\d{1,2})?)(?![\d.,]*\d)'
DL_LABEL = re.compile(r'[^\W\d_][^|#*:\n]{0,40}')
LIST_ITEM = re.compile(r'[*\-•]\s+\S')

class PageChecker(TextClassifier):
    def __init__(self, anchors_path=None):
        super().__init__(anchors_path)
        ws = self.anchors["web_signals"]
        self.detail = set(ws["url_detail_segments"])
        self.listing = set(ws["url_listing_segments"])
        self.irrelevant = set(ws["url_irrelevant_segments"])
        self.query_listing = ws["url_query_listing_regex"]
        self.front = set(ws["url_front_controllers"])
        self.route_params = set(ws["url_route_params"])
        self.id_params = set(ws["url_id_params"])
        self.irrelevant_hosts = set(ws.get("url_irrelevant_host_labels", []))
        self.tabs = ws.get("tab_name_anchors", {})
        self.labels_cache: dict[tuple[str, str], frozenset[str]] = {}
        self.template_verdicts: dict[str, list[bool]] = {}
        self.hours = ws.get("workload_hours_anchors", {})

    @staticmethod
    def clean_label(s):
        s = re.sub(r'^[\s#*_>\-•|]+', '', s or "")
        s = re.sub(r'[\s*_:|]+$', '', s)
        s = re.sub(r'(?:\s*\([^()]*\))+\s*$', '', s)
        return re.sub(r'\s+', ' ', strip_diacritics(s.lower()))

    def field_labels(self, field, lang):
        key = (field, lang)
        if key not in self.labels_cache:
            kws = list(get_anchors_for_lang(
                self.anchors["field_presence_anchors"].get(field, {}), lang))
            kws += get_anchors_for_lang(self.tabs.get(field, {}), lang)
            self.labels_cache[key] = frozenset(self.clean_label(k) for k in kws)
        return self.labels_cache[key]

    @staticmethod
    def is_label(cand, labels, slack=15, need_value=False):
        for a in labels:
            if cand == a and not need_value:
                return True
            if need_value and not cand.startswith(a + " "):
                continue
            if len(a) >= 4 and cand.startswith(a) and len(cand) <= len(a) + slack:
                return True
        return False

    def label_candidates(self, page):
        out = []
        for h in page.headings:
            out.append(("heading", self.clean_label(h)))
        for t in page.tables:
            if not t:
                continue
            for c in t[0]:
                out.append(("th", self.clean_label(c)))
            for row in t:    
                if row and len(row) > 1:
                    out.append(("kv", self.clean_label(row[0])))
                    bold = re.match(r'\s*\*\*([^*|]{3,80})\*\*', row[0])
                    if bold:
                        out.append(("bold", self.clean_label(bold.group(1))))
                elif len(row) == 1 and row[0].strip().endswith(":"):
                    out.append(("kv", self.clean_label(row[0])))
        for line in page.text.splitlines():
            m = re.match(r'^\s*(?:[-*•]\s*)?(?:\*\*|__)?([^:|\n]{2,60}?)(?:\*\*|__)?\s*:(?:\*\*|__)?(?:\s|$)', line)
            if m:
                out.append(("kv", self.clean_label(m.group(1))))
            elif re.fullmatch(r'\s*(\*\*|__)[^*_\n]{2,60}(\*\*|__)\s*', line):
                out.append(("bold", self.clean_label(line)))
            elif (re.fullmatch(r'[^\W\d_][^|#*:\n]{1,58}[^\s.,;!?)]', line.strip())
                  and 2 <= len(line.split()) <= 8):
                out.append(("line", self.clean_label(line)))
        lines = [l.strip() for l in page.text.splitlines() if l.strip()]
        for cur, nxt in zip(lines, lines[1:]):
            if not (DL_LABEL.fullmatch(cur) and 1 <= len(cur.split()) <= 4
                    and not cur.startswith(('#', '*', '-', '|'))):
                continue
            short_value = len(nxt) <= 40 and not nxt.startswith(('#', '*', '-', '|')) and len(nxt.split()) <= 5
            list_value = LIST_ITEM.match(nxt) is not None
            if short_value or list_value:
                out.append(("dl", self.clean_label(cur)))
        return [(k, l) for k, l in out if l]

    def label_hits(self, cands, lang):
        fields = set(self.anchors["field_presence_anchors"]) | set(self.tabs)
        return {f: any(self.is_label(l, self.field_labels(f, lang), need_value=(k == "line")) for k, l in cands)
                for f in fields}

    def section_labels(self, page, cands):
        out, prev, gap = [], None, ""
        for line in page.text.splitlines():
            m = re.match(r'^#{1,4}\s+(.+?)\s*#*\s*$', line)
            b = re.fullmatch(r'\s*(\*\*|__)[^*_\n]{2,60}(\*\*|__)\s*', line)
            c = re.fullmatch(r'\s*\|\s*([^|*#\n]{2,60}?)\s*', line)
            if m or b or c:
                lab = self.clean_label(m.group(1) if m else (c.group(1) if c else line))
                if lab and not (lab == prev and not gap.strip()):
                    out.append(lab)
                prev, gap = lab, ""
            else:
                gap += line
        if not out:  
            out = [l for k, l in cands if k in ("heading", "bold")]
        return out

    def repeated_sections(self, page, cands, lang):
        counts = Counter()
        for l in self.section_labels(page, cands):
            for f in SECTIONS:
                if self.is_label(l, self.field_labels(f, lang)):
                    counts[(f, l)] += 1
        per_field = Counter()
        for (f, _), n in counts.items():
            per_field[f] = max(per_field[f], n)
        top = sorted(per_field.values(), reverse=True)
        if not top:
            return 0
        return top[1] if len(top) >= 2 and top[1] >= 2 else min(top[0], 1)

    def ects_anchors(self):
        if not hasattr(self, "ects_all"):
            fp = self.anchors["field_presence_anchors"].get("ects", {})
            self.ects_all = frozenset(self.clean_label(a) for v in fp.values() for a in v if self.clean_label(a))
            alt = "|".join(re.escape(a) for a in sorted(self.ects_all, key=len, reverse=True))
            self.ects_before = re.compile(r'(?<![\w.,])' + NUM + r'[\s*_(]{0,4}(?:' + alt + r')(?!\w)')
            self.ects_after = re.compile(r'(?<!\w)(?:' + alt + r')(?!\w)[\s:|*_\-–()]{0,20}' + NUM)
        return self.ects_all

    def ects_values(self, page):
        anchors = self.ects_anchors()
        t = strip_diacritics(page.text.lower())
        vals = self.ects_before.findall(t) + self.ects_after.findall(t)
        for tab in page.tables:
            for row, nxt in zip(tab, tab[1:] + [None]):
                cells = [self.clean_label(c) for c in row]
                for j, c in enumerate(cells):
                    if c not in anchors:
                        continue
                    if j + 1 < len(row):                                    
                        vals += re.findall(r'^\s*' + NUM, str(row[j + 1]))
                    if nxt and j < len(nxt):                               
                        vals += re.findall(r'^\s*' + NUM, str(nxt[j]))
        return sorted({float(v.replace(',', '.')) for v in vals})

    def out_of_scope_host(self, url):
        return bool(url) and bool(self.irrelevant_hosts & set(urlsplit(url).netloc.lower().split('.')))

    def url_signal(self, url):
        if not url:
            return 0.0
        parts = urlsplit(url)
        q = {k.lower(): v for k, v in parse_qsl(parts.query)}
        segs = [re.sub(r'\.(?:html?|php|aspx?)$', '', unquote(s).lower())
                for s in parts.path.split('/') if s]
        segs = [s for s in segs if s not in self.front]

        if self.out_of_scope_host(url):
            return -1.0                                       
        if not segs and not q:
            return -1.0                                       
        if parts.query and re.search(self.query_listing, "?" + parts.query.lower()):
            return -1.0                                       
        if any(s in self.irrelevant for s in segs):
            return -1.0

        has_id = bool(self.id_params & q.keys()) or any(re.fullmatch(r'\d{3,}', s) for s in segs)

        def toks(s):
            return [s] + re.split(r'[-_]', s)

        prefix = [t for s in segs[:-1] for t in toks(s)]
        last = toks(segs[-1]) if (segs and has_id) else segs[-1:]
        route = [t for k in self.route_params & q.keys()
                 for t in re.split(r'[/\-_.]', q[k].lower())]
        tail = last + route

        listing_in_tail = any(t in self.listing for t in tail)
        detail_in_prefix = any(t in self.detail for t in prefix)
        detail_in_tail = any(t in self.detail for t in tail)
        bonus = 0.5 if (segs and re.search(r'\d', segs[-1])) or (self.id_params & q.keys()) else 0.0

        if detail_in_prefix:
            return -1.0 if (listing_in_tail and not has_id) else 1.0 + bonus
        if listing_in_tail and not has_id:
            return -1.0
        if detail_in_tail:
            return 1.0 + bonus if has_id else -1.0            
        return 0.0

    @staticmethod
    def label_text(page):
        out = []
        for line in page.text.splitlines():
            s = re.sub(r'^[\s#*_>\-•|]+|[\s*_:|]+$', '', line)
            if s and '](' not in line and len(s.split()) <= 4 and re.search(r'[^\W\d_]{3}', s):
                out.append(s)
        return "\n".join(out)

    def features(self, page, lang=None):
        cands = self.label_candidates(page)
        if lang:
            hits = self.label_hits(cands, lang)
        else:
            lang = detect_lang(page.text)
            hits = self.label_hits(cands, lang)
            label_lang = detect_lang(self.label_text(page), default=lang)
            if label_lang != lang:
                alt = self.label_hits(cands, label_lang)
                score = lambda h: (sum(h.get(s, False) for s in SECTIONS), sum(h[f] for f in self.anchors["field_presence_anchors"]))
                if score(alt) > score(hits):
                    lang, hits = label_lang, alt
        ects_vals = self.ects_values(page)
        ects_min = min(ects_vals) if ects_vals else None
        hour_labels = frozenset(self.clean_label(a) for a in get_anchors_for_lang(self.hours, lang))
        hours = any(self.is_label(l, hour_labels) for k, l in cands)

        return {
            "lang": lang,
            "sections": sum(hits.get(s, False) for s in SECTIONS),
            "coverage": sum(hits[f] for f in self.anchors["field_presence_anchors"]) + (hours and not hits.get("ects", False)),
            "url": self.url_signal(page.url),
            "repeated_sections": self.repeated_sections(page, cands, lang),
            "ects": hits.get("ects", False) and (ects_min is None or ects_min <= ECTS_MAX),
            "ects_min": ects_min,
            "hours": hours
        }

    def classify(self, page, lang=None):
        f = self.features(page, lang)
        if self.out_of_scope_host(page.url):
            cat = "IRRELEVANT"         
        elif f["repeated_sections"] >= 2 and f["sections"] >= 2:
            cat = "MULTI_CARD"
        elif f["sections"] >= 2 and f["coverage"] >= 4 and (f["url"] > 0 or (f["url"] == 0 and (f["ects"] or f["hours"]))):
            cat = "SINGLE_CARD"
        elif f["url"] >= 1.5 and f["ects"] and f["sections"] <= 1:
            cat = "STUB_CARD"
        elif f["sections"] <= 1 and f["url"] < 1:
            cat = "IRRELEVANT"
        else:
            cat = "UNCERTAIN"
        links = self.pdf_links(page.text) if cat == "STUB_CARD" else []
        return {"category": cat, "is_card": cat in ("SINGLE_CARD", "MULTI_CARD"), "links": links, "features": f}

    @classmethod
    def pdf_links(cls, md):
        md = re.sub(r"-\n\s*", "-", md or "")
        md = re.sub(r"\(([^()\s]*)\n\s*([^()\s]*)\)", r"(\1\2)", md)
        out = []
        for _, url in MD_LINK.findall(md):
            if re.search(r"\.pdf(?:$|[?#])", url, re.I) and url not in out:
                out.append(url)
        return out

    def url_template(self, url):
        if not url:
            return None
        parts = urlsplit(url)
        segs = [s for s in parts.path.lower().split('/') if s]
        head = [re.sub(r'\d+', '#', s) for s in segs[:-1]] + (["*"] if segs else [])
        q = sorted(f"{k}={re.sub(r'[0-9]+', '#', v)}" if k in self.route_params else k
                   for k, v in ((k.lower(), v.lower()) for k, v in parse_qsl(parts.query)))
        return parts.netloc.lower().removeprefix("www.") + "/" + "/".join(head) + ("?" + "&".join(q) if q else "")

    def inspect_page(self, page, lang=None, use_llm=True):
        res = self.classify(page, lang)
        out = {"category": res["category"], "is_card": res["is_card"], "links": res["links"]}
        if res["category"] != "UNCERTAIN" or not use_llm:
            logger.debug(f"PAGE {page.url} category={out['category']} is_card={out['is_card']} source=rule features={res['features']}")
            return out
        key = self.url_template(page.url)
        votes = self.template_verdicts.get(key, []) if key else []
        if len(votes) >= TEMPLATE_VOTES and len(set(votes)) == 1:
            out["is_card"] = votes[0]
            logger.debug(f"PAGE {page.url} category={out['category']} is_card={out['is_card']} source=template features={res['features']}")
            return out
        title = page.headings[0] if page.headings else None
        try:
            from .llm_fallback import llm_is_card
            verdict = llm_is_card(page.text, url=page.url, title=title)
        except Exception as e:
            logger.warning(f"LLM call failed ({page.url}): {e}")
            verdict = None
        if verdict is None:
            out["is_card"] = False
            logger.debug(f"PAGE {page.url} category={out['category']} is_card={out['is_card']} source=no_llm features={res['features']}")
            return out
        if key:
            self.template_verdicts.setdefault(key, []).append(verdict)
        out["is_card"] = verdict
        logger.debug(f"PAGE {page.url} category={out['category']} is_card={out['is_card']} source=llm features={res['features']}")
        return out

    def check_page(self, page, lang=None, use_llm=True):
        return self.inspect_page(page, lang, use_llm)["is_card"]

def check_page(markdown, url=None, lang=None):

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

