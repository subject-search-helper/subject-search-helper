'''First tier of scrapping to safe resources.'''
#uv run python -m app.scraper.link_extractor
from crawl4ai import (AsyncUrlSeeder, SeedingConfig, AsyncWebCrawler, BrowserConfig,
                      CrawlerRunConfig, CacheMode, DefaultMarkdownGenerator)
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy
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

SCRAPER_DIR = os.path.dirname(__file__)
LINKS_DIR = os.path.join(SCRAPER_DIR, "links")

class Link_extract:
    def __init__(self, link):
        self.link = link

    async def run(self):
        # self.sitemap_links = await self.sitemap_run()
        self.main_subpages_links = await self.subpages_run()
        # self.crt_links = await self.crt_run()
        # self.links = self.crt_links + self.sitemap_links + self.main_subpages_links
        self.links = self.main_subpages_links
        # self.links = self.sitemap_links
        return self.links, len(self.links) > 0

    async def sitemap_run(self, source="sitemap", pattern="*", extract_head=True,
                 concurrency=20, max_urls=-1, filter_nonsense_urls=False,
                 verbose=False):
        self.config = SeedingConfig(
            source=source,
            extract_head=extract_head,
            pattern=pattern,
            concurrency=concurrency,
            max_urls=max_urls,
            filter_nonsense_urls=filter_nonsense_urls,
            verbose=verbose,
        )
        async with AsyncUrlSeeder() as seeder:
            urls = await seeder.urls(self.link, self.config)
        return urls

    async def subpages_run(self, max_pages=1500, concurrency=1):
        config = CrawlerRunConfig(
        deep_crawl_strategy=BFSDeepCrawlStrategy(
            max_depth=5,
            include_external=False,
            max_pages=max_pages,
        ),
        scraping_strategy=LXMLWebScrapingStrategy(),
        stream=True,
        mean_delay = 2.0,
        semaphore_count=concurrency,
        cache_mode=CacheMode.BYPASS,
        exclude_all_images=True,
        verbose=True,
        max_retries=1,
        check_robots_txt=True,
    )
        browser_config = BrowserConfig(headless=True, text_mode=True, light_mode=True)
        async with AsyncWebCrawler(config=browser_config) as crawler:
            links = {}
            async for result in await crawler.arun(self.link, config = config):
                if not result.success:
                    continue
                for link in result.links.get("internal", []):
                    href = link.get("href")
                    if href and href not in links:
                        links[href] = {"href": href, "title": link.get("title")}
        return list(links.values())

    # async def crt_run(self):
    #     return []


class Url_filter:
    def __init__(self, og_link, link_list):
        with open(os.path.join(SCRAPER_DIR, "keywords.json"), encoding="utf-8") as f:
            self.keywords = json.load(f)
        with open(os.path.join(SCRAPER_DIR, "anty_keywords.json"), encoding="utf-8") as f:
            self.anty_keywords = json.load(f)
        languages = list(self.keywords.keys())
        self.language = self.extract_laguage(og_link, languages)
        self.link_list = link_list
        # self.filtered_urls = self.exclude_unrelevant(link_list, anty_keywords, language)

    def extract_laguage(self, og_link, languages):
        labels = re.split(r"[./\-]+", og_link)
        for language in languages:
            if language in labels:
                return language
        return "fallback"
    
    def exclude_unrelevant(self):
        # filtered_urls = [link for link in self.link_list if link["status"] == 'valid' and not any(keyword in link["url"].lower() for keyword in (self.anty_keywords.get(self.language, []) + self.anty_keywords.get("fallback", []))) ]
        filtered_urls = [link for link in self.link_list if not any (keyword in ((link.get("href") or '').lower() or (link.get('title') or '').lower() if link.get("href") else (link["url"].lower() or (link['head_data'].get('title') or '').lower())) for keyword in (self.anty_keywords.get(self.language, []) + self.anty_keywords.get("fallback", []))) ]
        with open(os.path.join(SCRAPER_DIR, "links_metadata.txt"), 'w', encoding="utf-8") as f:
                for link in filtered_urls:
                    if link.get('url'):
                        f.write((f'{link['url']}\n{link['head_data'].get('title')}'))
                    else:
                        f.write(f'{link['href']}\n{link['title']}')
        return filtered_urls, len(filtered_urls) > 0


class Page_analysis:
    def __init__(self, link_list):
        self.link_list = link_list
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
                    link_str = link.get('href', link.get('url'))
                    result = await crawler.arun(link_str, config = self.config)
                    if result.success:
                        # with open(os.path.join(LINKS_DIR, 'links.txt'), "a", encoding="utf-8") as f:
                        #     f.write(f'NAZWA STRONY: {link_str}\n RAW MARKDOWN:\n{result.markdown.raw_markdown}')
                        page_candidate = Page_candidate(url = link_str, text = result.markdown.raw_markdown)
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
    def __init__(self, raw_link):
        self.link = self.strip_link(raw_link)
        seeder = Link_extract(self.link)
        urls, found = asyncio.run(seeder.run())
        print(len(urls))
        if found:
            url_filter = Url_filter(self.link, urls)
            #debug
            # print(f"before: {len(urls)}  after: {len(url_filter.filtered_urls)}")
            # with open("courses_raw.txt", "w") as file:
            #     for url in urls:
            #         file.write(f'{url["url"]}\n')
            self.filtered_urls, filtered_found = url_filter.exclude_unrelevant()
            if filtered_found:
                with open("courses.txt", "w", encoding="utf-8") as file:
                    for url in self.filtered_urls:
                        file.write(f'{url.get("url") or url.get("href")}\n')
                analysis = Page_analysis(self.filtered_urls)



    def strip_link(self, og_link):
        parsed = urlparse(og_link if "//" in og_link else "//" + og_link, scheme="https")
        return f"{parsed.scheme}://{parsed.netloc}"               
    

@dataclass
class Page_candidate:
    url: str
    text: str
    cosine_similarity: Optional[float] = None


if __name__ == '__main__':
    crawl = Crawl("https://pg.edu.pl/rekrutacja/rekrutacja-obywatele-polscy/studia-i-stopnia/wykaz-kierunkow")
    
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


