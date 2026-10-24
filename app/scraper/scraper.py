'''First tier of scrapping to safe resources.'''
#uv run python -m app.scraper.scraper
from crawl4ai import (AsyncWebCrawler, BrowserConfig,
                      CrawlerRunConfig, CacheMode, DefaultMarkdownGenerator)
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from crawl4ai.content_filter_strategy import PruningContentFilter
import os
import asyncio
import json
import re
from urllib.parse import urlparse
from dataclasses import dataclass, asdict, replace
from typing import Optional
from collections import Counter
from itertools import zip_longest
from app.embeddings.run_embeddings import run_embeddings, rerank
from app.scraper.helpers import host_of, strip_noise, normalize, url_key

SCRAPER_DIR = os.path.dirname(__file__)
LINKS_DIR = os.path.join(SCRAPER_DIR, "links")
KEYWORDS_DIR = os.path.join(SCRAPER_DIR, "keywords")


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
            if href:
                href = strip_noise(href)
            if href and href not in links and self.same_host(href):
                links[href] = {"href": href, "title": link.get("title"), "depth": self.depth + 1}
        return list(links.values()), len(links) > 0


class Url_filter:
    def __init__(self, og_link):
        with open(os.path.join(KEYWORDS_DIR, "keywords.json"), encoding="utf-8") as f:
            keywords = json.load(f)
        with open(os.path.join(KEYWORDS_DIR, "anty_keywords.json"), encoding="utf-8") as f:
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

    # def exclude_unrelevant(self):
    #     filtered_urls = []
    #     for link in self.link_list:
    #         text = f"{link['href']} {link.get('title') or ''}".lower()
    #         if not any(keyword in text for keyword in self.anty_keywords):
    #             filtered_urls.append(link)
    #     with open(os.path.join(SCRAPER_DIR, "links_metadata.txt"), 'w', encoding="utf-8") as f:
    #         for link in filtered_urls:
    #             f.write(f"{link['href']}\n{link.get('title')}\n")
    #     return filtered_urls, len(filtered_urls) > 0


class Page_analysis:
    """Scrapes, cleans and grades one batch of links. Holds no per-batch state,
    so a single instance serves every level of the crawl.
    corpus (for tests) gets every fetched page before any filtering, so the frozen
    forms stay untouched by the batch-dependent stripping below."""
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

#TODO - zmiana filtra bo zmiana algorytmu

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
        return any(char.isalnum() for char in text)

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

   #todo - add antybot handling
class Crawl:
    def __init__(self, og_link, beam=5, max_depth=5, max_pages=500, corpus=None):
        self.og_link = og_link
        self.beam = beam
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.url_filter = Url_filter(og_link)
        self.analysis = Page_analysis(self.url_filter.keywords, self.url_filter.anty_keywords,
                                      corpus=corpus)
        self.roots = [[og_link]]          # roots used at each level, kept for inspection
        self.visited = {normalize(og_link)}
        self.all_candidates = []
        self.pages_scraped = 0
        self.depth = 0
        self.stop_reason = None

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
            self.roots.append(self.pick_roots(candidates))
            print(f"poziom {self.depth}: {len(links)} linkow -> {len(candidates)} kandydatow, "
                  f"najlepszy: {candidates[0].url}")

            if self.depth >= self.max_depth:
                reason = "max_depth"
                break
            if self.pages_scraped >= self.max_pages:
                reason = "max_pages"
                break

        self.stop_reason = reason
        self.all_candidates.sort(key=Page_analysis.rank_key, reverse=True)
        self.analysis.save(self.all_candidates)
        print(f"stop: {reason} (poziomow: {self.depth}, stron: {self.pages_scraped}, "
              f"kandydatow: {len(self.all_candidates)})")
        return self.all_candidates

    def pick_roots(self, candidates):
        roots, texts = [], set()
        for candidate in candidates:
            if candidate.text not in texts:
                texts.add(candidate.text)
                roots.append(candidate.url)
            if len(roots) == self.beam:
                break
        return roots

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


if __name__ == '__main__':
    crawl = Crawl("https://www.tuwien.at/studium/zulassung?pk_campaign=Aufnahmeverfahren&utm_source=google&utm_campaign={campaign}&utm_adgroup={adgroup}&gad_source=1&gad_campaignid=20039355811&gbraid=0AAAAABVBMKHqcsGzStVvG1SuBD_E9k9fr&gclid=Cj0KCQjwxKfWBhDkARIsAMKwkNa-SLnNfok-5EkFsHSVemjRK8_xCWYxqXpYWB7zsci6UtlbI-0pbXIaAic4EALw_wcB")
    crawl.run()
    
    #DEBUG
    # l = []
    # with open(os.path.join(SCRAPER_DIR, "links", 'links.jsonl'), 'r', encoding='utf-8') as f:
    #     links = [Page_candidate(**json.loads(line)) for line in f if line.strip()]
    # page = Page_analysis(keywords=[])
    # clean = page.filter(links)

    # before = sum(len(c.text) for c in links)
    # after = sum(len(c.text) for c in clean)
    # print(f'stron: {len(links)} -> {len(clean)}, '
    #       f'tekst: {before/1000:.0f}k -> {after/1000:.0f}k znakow ({100*(before-after)/before:.0f}% mniej)')
    # page.save(clean)


