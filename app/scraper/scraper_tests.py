
from crawl4ai import (AsyncWebCrawler, BrowserConfig,
                      CrawlerRunConfig, CacheMode, DefaultMarkdownGenerator)
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.__version__ import __version__ as CRAWL4AI_VERSION
import os
import gzip
import hashlib
import asyncio
import json
import re
from datetime import datetime, timezone
from urllib.parse import urlparse
from dataclasses import dataclass, asdict, replace
from typing import Optional
from collections import Counter
from itertools import zip_longest
from app.embeddings.run_embeddings import run_embeddings, rerank, COMPARISON_TEXT

SCRAPER_DIR = os.path.dirname(__file__)
LINKS_DIR = os.path.join(SCRAPER_DIR, "links")
CORPUS_DIR = os.path.join(SCRAPER_DIR, "corpus")

FORM_NAMES = ("html", "cleaned_html", "filtered_html", "raw_md", "fit_md", "schema_html")


def host_of(url):
    return urlparse(url).netloc.lower().removeprefix("www.")

def normalize(url):
    p = urlparse(url)
    return p._replace(netloc=host_of(url), path=p.path.rstrip("/") or "/", fragment="").geturl()

def url_key(url):
    """Stable, filesystem-safe id for a page; the normalized url is the identity."""
    return hashlib.sha1(normalize(url).encode("utf-8")).hexdigest()[:16]

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def extract_forms(result):
    """Pulls every representation out of one CrawlResult.

    schema_html (result.fit_html) is kept for completeness but TRUNCATES text nodes
    over 500 chars and drops repeated blocks - it is meant for schema inference, not
    for reading content. Treat it as a size baseline, not as a content variant.
    """
    markdown = result.markdown
    return {
        "html": result.html or "",
        "cleaned_html": result.cleaned_html or "",
        "filtered_html": (markdown.fit_html if markdown else "") or "",
        "raw_md": (markdown.raw_markdown if markdown else "") or "",
        "fit_md": (markdown.fit_markdown if markdown else "") or "",
        "schema_html": result.fit_html or "",
    }


class Corpus:
    """Writes one frozen page set per host: corpus/<host>/pages/<key>.json,
    plus a manifest (one line per page) and run.json with the provenance.

    Plain json by default so the pages can be opened and diffed directly;
    compress=True writes .json.gz instead (~7.5x smaller, read transparently
    by iter_corpus) if disk becomes a problem across many universities."""

    def __init__(self, host, enabled=True, compress=False):
        self.host = host
        self.enabled = enabled
        self.compress = compress
        self.root = os.path.join(CORPUS_DIR, host)
        self.pages_dir = os.path.join(self.root, "pages")
        self.manifest_path = os.path.join(self.root, "manifest.jsonl")
        self.saved = 0
        if self.enabled:
            os.makedirs(self.pages_dir, exist_ok=True)
            open(self.manifest_path, "w", encoding="utf-8").close()  # fresh run

    def page_path(self, key):
        return os.path.join(self.pages_dir, f"{key}.json" + (".gz" if self.compress else ""))

    def save_page(self, result, link):
        """Dumps one fetched page with all its forms; returns the manifest entry."""
        if not self.enabled:
            return None
        url = link['href']
        key = url_key(url)
        forms = extract_forms(result)
        metadata = result.metadata or {}
        record = {
            "key": key,
            "url": url,
            "normalized_url": normalize(url),
            "host": self.host,
            "depth": link['depth'],
            "parent": link.get('parent'),
            "fetched_at": now(),
            "status_code": result.status_code,
            "redirected_url": result.redirected_url,
            "title": metadata.get("title"),
            "description": metadata.get("description"),
            "tables": result.tables or [],   # phase 3 variant for table-heavy pages
            "forms": forms,
        }
        path = self.page_path(key)
        payload = json.dumps(record, ensure_ascii=False, indent=2)
        if self.compress:
            with gzip.open(path, "wt", encoding="utf-8") as f:
                f.write(payload)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write(payload)

        entry = {field: record[field] for field in
                 ("key", "url", "host", "depth", "parent", "status_code", "title", "fetched_at")}
        entry["file"] = os.path.relpath(path, self.root).replace("\\", "/")
        entry["n_tables"] = len(record["tables"])
        entry["chars"] = {name: len(forms[name]) for name in FORM_NAMES}
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.saved += 1
        return entry

    def write_run_metadata(self, **fields):
        if not self.enabled:
            return
        with open(os.path.join(self.root, "run.json"), "w", encoding="utf-8") as f:
            json.dump({"host": self.host, "pages_saved": self.saved,
                       "crawl4ai_version": CRAWL4AI_VERSION,
                       "comparison_text": COMPARISON_TEXT,
                       "forms": list(FORM_NAMES), **fields},
                      f, ensure_ascii=False, indent=2, default=str)


def iter_corpus(host, forms=None):
    """Reads a frozen corpus back. forms=('fit_md',) keeps only what you need in
    memory - the html form alone runs 100-500 kB per page."""
    root = os.path.join(CORPUS_DIR, host)
    with open(os.path.join(root, "manifest.jsonl"), encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
    for entry in entries:
        path = os.path.join(root, entry["file"])
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            record = json.load(f)
        if forms is not None:
            record["forms"] = {name: record["forms"].get(name, "") for name in forms}
        yield record


@dataclass
class Page_candidate:
    url: str
    text: str
    depth: int
    parent: Optional[str] = None
    keyword_score: Optional[float] = 0.0
    cosine_similarity: Optional[float] = None
    rerank_score: Optional[float] = None
    heuristic_score: Optional[float] = None
    key: Optional[str] = None          # links a candidate back to its frozen page


class Link_extract:
    def __init__(self, link, depth=0):
        self.link = link
        self.depth = depth
        self.host = host_of(link)

    def same_host(self, href):
        host = host_of(href)
        return host == self.host or host.endswith("." + self.host)

    async def run(self):
        config = CrawlerRunConfig(
            scraping_strategy=LXMLWebScrapingStrategy(),
            cache_mode=CacheMode.BYPASS,
            exclude_all_images=True,
            verbose=True,
            max_retries=1,
            check_robots_txt=True,
        )
        browser_config = BrowserConfig(headless=True, text_mode=True, light_mode=True)
        async with AsyncWebCrawler(config=browser_config) as crawler:
            result = await crawler.arun(self.link, config=config)
        if not result.success:
            return [], False
        links = {}
        for link in result.links.get("internal", []):
            href = link.get("href")
            if href and href not in links and self.same_host(href):
                links[href] = {"href": href, "title": link.get("title"), "depth": self.depth + 1}
        return list(links.values()), len(links) > 0


class Url_filter:
    def __init__(self, og_link):
        with open(os.path.join(SCRAPER_DIR, "keywords.json"), encoding="utf-8") as f:
            keywords = json.load(f)
        with open(os.path.join(SCRAPER_DIR, "anty_keywords.json"), encoding="utf-8") as f:
            anty_keywords = json.load(f)
        self.language = self.extract_language(og_link, list(keywords.keys()))
        self.keywords = self.for_language(keywords)
        self.anty_keywords = self.for_language(anty_keywords)

    def extract_language(self, og_link, languages):
        labels = urlparse(og_link).netloc.lower().split(".")
        for language in languages:
            if language in labels:
                return language
        return "fallback"

    def for_language(self, table):
        return list(dict.fromkeys(table.get(self.language, []) + table.get("fallback", [])))


class Page_analysis:
    """Scrapes, cleans and grades one batch of links. Holds no per-batch state,
    so a single instance serves every level of the crawl.

    Phase 0 addition: every fetched page goes to the Corpus before any filtering,
    so the frozen forms stay untouched by the batch-dependent stripping below."""
    def __init__(self, keywords, anty_keywords, corpus=None):
        self.keywords = keywords
        self.anty_keywords = anty_keywords
        self.corpus = corpus
        self.config = CrawlerRunConfig(
            excluded_tags=['footer', 'nav', 'style'],
            exclude_all_images=True,
            exclude_social_media_links=True,
            exclude_external_links=True,
            flatten_shadow_dom=True,
            markdown_generator=DefaultMarkdownGenerator(
                options={
                    "body_width": 100,
                    "escape_html":True,
                    "skip_internal_links":True,
                    "ignore_links": True,

                },
                content_filter = PruningContentFilter(
                threshold = 0.5,
                threshold_type= "dynamic"
                )
            ),
        )
        os.makedirs(LINKS_DIR, exist_ok=True)

    def analyse(self, link_list, raw_filename=None):
        raw_candidates = asyncio.run(self.run(link_list))
        if raw_filename:
            self.save(raw_candidates, raw_filename)
        candidates = self.filter(raw_candidates)
        self.grade(candidates)
        return candidates

    async def run(self, link_list):
        async with AsyncWebCrawler() as crawler:
            candidates = []
            for link in link_list:
                link_str = link['href']
                result = await crawler.arun(link_str, config = self.config)
                if result.success:
                    if self.corpus:
                        self.corpus.save_page(result, link)
                    text = result.markdown.fit_markdown or result.markdown.raw_markdown
                    candidates.append(Page_candidate(url = link_str, text = text,
                                                     depth = link['depth'], parent = link.get('parent'),
                                                     key = url_key(link_str)))
            return candidates

    def filter(self, raw_candidates):
        candidates = self.strip_blocks(raw_candidates)
        candidates = self.strip_lines(candidates)
        candidates = self.clean(candidates)
        return [candidate for candidate in candidates if candidate.text]

    def grade(self, candidates):
        run_embeddings(candidates)
        rerank(candidates)
        self.grade_keywords(candidates)
        for candidate in candidates:
            candidate.heuristic_score = candidate.cosine_similarity + candidate.keyword_score
        candidates.sort(key=self.rank_key, reverse=True)

    @staticmethod
    def rank_key(candidate):
        reranked = candidate.rerank_score is not None
        return (reranked, candidate.rerank_score if reranked else candidate.heuristic_score)

    def grade_keywords(self, candidates):
        for candidate in candidates:
            text = candidate.text.lower()
            candidate.keyword_score = float(sum(keyword in text for keyword in self.keywords)) - float(sum(keyword in text for keyword in self.anty_keywords))


    def save(self, candidates, filename='links_clean.jsonl'):
        with open(os.path.join(LINKS_DIR, filename), 'w', encoding="utf-8") as f:
            for candidate in candidates:
                f.write(json.dumps(asdict(candidate), ensure_ascii=False) + "\n")

    def has_letter(self, text):
        return any(char.isalpha() for char in text)

    def find_repeated(self, candidates, separator, threshold):
        freq = Counter()
        for candidate in candidates:
            freq.update({unit.strip() for unit in candidate.text.split(separator) if unit.strip()})
        pages = len(candidates)
        return {unit for unit, count in freq.items() if (count/pages) >= threshold and count >=2}

    def strip_blocks(self, candidates, threshold=0.2):
        repeated = self.find_repeated(candidates, "\n\n", threshold)
        stripped = []
        for candidate in candidates:
            blocks = [block for block in (b.strip() for b in candidate.text.split("\n\n"))
                      if block and block not in repeated and self.has_letter(block)]
            stripped.append(replace(candidate, text="\n\n".join(blocks)))
        return stripped

    def strip_lines(self, candidates, threshold=0.35):
        repeated = self.find_repeated(candidates, "\n", threshold)
        stripped = []
        for candidate in candidates:
            blocks = []
            for block in candidate.text.split("\n\n"):
                lines = [line for line in (l.strip() for l in block.split("\n"))
                         if line and line not in repeated and self.has_letter(line)]
                if lines:
                    blocks.append("\n".join(lines))
            stripped.append(replace(candidate, text="\n\n".join(blocks)))
        return stripped

    def clean(self, candidates):
        cleaned = []
        for candidate in candidates:
            text = re.sub(r'\n', ' ', candidate.text)
            cleaned.append(replace(candidate, text = text))
        return cleaned


class Crawl:
    def __init__(self, og_link, beam=5, max_depth=5, max_pages=500, freeze=True, compress=False):
        self.og_link = og_link
        self.beam = beam
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.host = host_of(og_link)
        self.url_filter = Url_filter(og_link)
        self.corpus = Corpus(self.host, enabled=freeze, compress=compress)
        self.analysis = Page_analysis(self.url_filter.keywords, self.url_filter.anty_keywords,
                                      corpus=self.corpus)
        self.roots = [[og_link]]          # roots used at each level, kept for inspection
        self.visited = {normalize(og_link)}
        self.all_candidates = []
        self.pages_scraped = 0
        self.depth = 0
        self.started_at = now()

    def run(self):
        while True:
            links = self.expand(self.roots[-1])
            if not links:
                reason = "frontier empty"
                break
            links = links[:self.max_pages - self.pages_scraped]
            self.pages_scraped += len(links)

            candidates = self.analysis.analyse(links, raw_filename=f"links_L{self.depth + 1}_raw.jsonl")
            if not candidates:
                reason = "no candidates survived filtering"
                break
            self.depth += 1
            self.all_candidates.extend(candidates)
            self.analysis.save(candidates, f"links_L{self.depth}.jsonl")
            self.roots.append([candidate.url for candidate in candidates[:self.beam]])
            print(f"poziom {self.depth}: {len(links)} linkow -> {len(candidates)} kandydatow, "
                  f"najlepszy: {candidates[0].url}")

            if self.depth >= self.max_depth:
                reason = "max_depth"
                break
            if self.pages_scraped >= self.max_pages:
                reason = "max_pages"
                break

        self.all_candidates.sort(key=Page_analysis.rank_key, reverse=True)
        self.analysis.save(self.all_candidates)
        self.corpus.write_run_metadata(
            og_link=self.og_link, started_at=self.started_at, finished_at=now(),
            beam=self.beam, max_depth=self.max_depth, max_pages=self.max_pages,
            depth_reached=self.depth, pages_scraped=self.pages_scraped,
            stop_reason=reason, language=self.url_filter.language,
            run_config=self.analysis.config.dump(),
        )
        print(f"stop: {reason} (poziomow: {self.depth}, stron: {self.pages_scraped}, "
              f"kandydatow: {len(self.all_candidates)}, zamrozonych: {self.corpus.saved})")
        return self.all_candidates

    def expand(self, roots):
        per_root, seen = [], set()
        for root in roots:
            seeder = Link_extract(root, depth=self.depth)
            found_links, found = asyncio.run(seeder.run())
            if not found:
                continue
            fresh = []
            for link in found_links:
                key = normalize(link["href"])
                if key not in self.visited and key not in seen:
                    seen.add(key)
                    fresh.append({**link, "parent": root})
            per_root.append(fresh)
        links = [link for row in zip_longest(*per_root) for link in row if link is not None]
        self.visited.update(seen)
        return links


UNIVERSITIES = [
    "https://www.pg.edu.pl/",
    # TODO: uzupelnic partnerami z lista_umow_erasmus.pdf
]


if __name__ == '__main__':
    for og_link in UNIVERSITIES:
        print(f"\n=== {og_link} ===")
        Crawl(og_link).run()
