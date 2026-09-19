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
from app.embeddings.run_embeddings import run_embeddings
from operator import attrgetter

SCRAPER_DIR = os.path.dirname(__file__)
LINKS_DIR = os.path.join(SCRAPER_DIR, "links")

class Link_extract:
    def __init__(self, link, depth=0):
        self.link = link
        self.depth = depth  # depth of the page being expanded; its links get depth + 1
        self.host = self.host_of(link)

    @staticmethod
    def host_of(url):
        return urlparse(url).netloc.lower().removeprefix("www.")

    def same_host(self, href):
        host = self.host_of(href)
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
    def __init__(self, og_link, link_list):
        with open(os.path.join(SCRAPER_DIR, "keywords.json"), encoding="utf-8") as f:
            keywords = json.load(f)
        with open(os.path.join(SCRAPER_DIR, "anty_keywords.json"), encoding="utf-8") as f:
            anty_keywords = json.load(f)
        self.language = self.extract_laguage(og_link, list(keywords.keys()))
        # flat lists for the detected language (+ fallback), ready for `in` checks
        self.keywords = self.for_language(keywords)
        self.anty_keywords = self.for_language(anty_keywords)
        self.link_list = link_list

    def extract_laguage(self, og_link, languages):
        # only the host: a path segment like /it/ or /no/ must not be taken for a language
        labels = urlparse(og_link).netloc.lower().split(".")
        for language in languages:
            if language in labels:
                return language
        return "fallback"

    def for_language(self, table):
        # dedupe: a word present in both the language list and fallback must count once
        return list(dict.fromkeys(table.get(self.language, []) + table.get("fallback", [])))

    def exclude_unrelevant(self):
        filtered_urls = []
        for link in self.link_list:
            text = f"{link['href']} {link.get('title') or ''}".lower()
            if not any(keyword in text for keyword in self.anty_keywords):
                filtered_urls.append(link)
        with open(os.path.join(SCRAPER_DIR, "links_metadata.txt"), 'w', encoding="utf-8") as f:
            for link in filtered_urls:
                f.write(f"{link['href']}\n{link.get('title')}\n")
        return filtered_urls, len(filtered_urls) > 0


class Page_analysis:
    def __init__(self, link_list, keywords):
        self.link_list = link_list
        self.keywords = keywords
        self.config = CrawlerRunConfig(
            excluded_tags=['footer', 'nav', 'style'],
            exclude_all_images=True,
            exclude_social_media_links=True,
            only_text=True,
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
        raw_candidates = asyncio.run(self.run())
        self.candidates = asyncio.run(self.filter(raw_candidates))
        self.grade()
        # with open(os.path.join(SCRAPER_DIR, "links", 'links_clean.jsonl'), 'r', encoding='utf-8') as f:
        #     links = [Page_candidate(**json.loads(line)) for line in f if line.strip()]
        # #DEBUG
        # run_embeddings(links)

        # run_embeddings(self.candidates)
        self.save(self.candidates)


    async def run(self):
        async with AsyncWebCrawler() as crawler:
            candidates = []
            with open(os.path.join(LINKS_DIR, 'links.jsonl'), "w", encoding="utf-8") as f:
                for link in self.link_list:
                    link_str = link['href']
                    result = await crawler.arun(link_str, config = self.config)
                    if result.success:
                        # with open(os.path.join(LINKS_DIR, 'links.txt'), "a", encoding="utf-8") as f:
                        #     f.write(f'NAZWA STRONY: {link_str}\n RAW MARKDOWN:\n{result.markdown.raw_markdown}')
                        page_candidate = Page_candidate(url = link_str, text = result.markdown.raw_markdown, depth = link['depth'])
                        candidates.append(page_candidate)
                        # with open(os.path.join(LINKS_DIR, "links.html"), 'a', encoding="utf-8") as f:
                        #             f.write(f'HTML {page_candidate.url}:\n {result.html}\nCLEANED:\n{result.cleaned_html}')

                        f.write(json.dumps(asdict(page_candidate), ensure_ascii=False) + "\n")
            return candidates
        
    async def filter(self, raw_candidates):
        candidates = self.strip_blocks(raw_candidates)
        candidates = self.strip_lines(candidates)
        candidates = self.clean(candidates)
        return [candidate for candidate in candidates if candidate.text]

    def grade(self):
        run_embeddings(self.candidates)
        self.grade_keywords()
        for candidate in self.candidates:
            candidate.heuristic_score = candidate.cosine_similarity + candidate.keyword_score
        self.candidates.sort(key=attrgetter("heuristic_score"))

    def grade_keywords(self):
        for candidate in self.candidates:
            text = candidate.text.lower()
            candidate.keyword_score = float(sum(keyword in text for keyword in self.keywords))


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
        return {unit for unit, count in freq.items() if (count/pages) >= threshold}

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
    def __init__(self, link):
        self.link = link
        seeder = Link_extract(self.link, depth=0)
        urls, found = asyncio.run(seeder.run())
        print(len(urls))
        if found:
            url_filter = Url_filter(self.link, urls)
            #debug
            # print(f"before: {len(urls)}  after: {len(url_filter.filtered_urls)}")
            # with open("courses_raw.txt", "w") as file:
            #     for url in urls:
            #         file.write(f'{url["href"]}\n')
            self.filtered_urls, filtered_found = url_filter.exclude_unrelevant()
            if filtered_found:
                with open("courses.txt", "w", encoding="utf-8") as file:
                    for url in self.filtered_urls:
                        file.write(f'{url["href"]}\n')
                analysis = Page_analysis(self.filtered_urls, url_filter.keywords)



@dataclass
class Page_candidate:
    url: str
    text: str
    depth: int
    keyword_score: Optional[float] = 0.0
    cosine_similarity: Optional[float] = None
    heuristic_score: Optional[float] = None


if __name__ == '__main__':
    crawl = Crawl("https://www.uah.es/es/estudios/")
    
    #DEBUG
    # l = []
    # with open(os.path.join(SCRAPER_DIR, "links", 'links.jsonl'), 'r', encoding='utf-8') as f:
    #     links = [Page_candidate(**json.loads(line)) for line in f if line.strip()]
    # page = Page_analysis(l)
    # clean = asyncio.run(page.filter(links))

    # before = sum(len(c.text) for c in links)
    # after = sum(len(c.text) for c in clean)
    # print(f'stron: {len(links)} -> {len(clean)}, '
    #       f'tekst: {before/1000:.0f}k -> {after/1000:.0f}k znakow ({100*(before-after)/before:.0f}% mniej)')
    # page.save(clean)


