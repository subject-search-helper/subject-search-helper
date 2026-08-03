'''First tier of scrapping to safe resources.'''
#uv run python -m app.scraper.link_extractor
from crawl4ai import AsyncUrlSeeder, SeedingConfig, AsyncWebCrawler, CrawlerRunConfig, DefaultMarkdownGenerator
from crawl4ai.content_filter_strategy import PruningContentFilter
import os
import asyncio
import json
import re
from urllib.parse import urlparse
from dataclasses import dataclass, asdict, replace
from typing import Optional
from collections import Counter

SCRAPER_DIR = os.path.dirname(__file__)

class Link_extract:
    def __init__(self, link):
        self.link = link

    async def run(self):
        self.sitemap_links = await self.sitemap_run()
        self.main_subpages_links = await self.subpages_run()
        self.crt_links = await self.crt_run()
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

    async def subpages_run(self):
        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(self.link)
            links = [link for link in result.links.get("internal")] 
        return links

    async def crt_run(self):
        return []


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
                        f.write(f'{link['url']}\n{link['head_data'].get('title')}')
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
        raw_candidates = asyncio.run(self.run())
        self.candidates = asyncio.run(self.filter(raw_candidates))
        self.save(self.candidates)


    async def run(self):
        async with AsyncWebCrawler() as crawler:
            candidates = []
            f = open(os.path.join(SCRAPER_DIR, "links", 'links.jsonl'), "w", encoding="utf-8")
            for link in self.link_list:
                link_str = link.get('href', link.get('url'))
                result = await crawler.arun(link_str, config = self.config)
                if result.success:
                    # with open(os.path.join(SCRAPER_DIR, "links", 'links.txt'), "a", encoding="utf-8") as f:
                    #     f.write(f'NAZWA STRONY: {link_str}\n RAW MARKDOWN:\n{result.markdown.raw_markdown}')
                    page_candidate = Page_candidate(url = link_str, text = result.markdown.raw_markdown)                 
                    candidates.append(page_candidate)
                    # with open(os.path.join(SCRAPER_DIR, "links", "links.html"), 'a', encoding="utf-8") as f:
                    #             f.write(f'HTML {page_candidate.url}:\n {result.html}\nCLEANED:\n{result.cleaned_html}')      
                    f.write(json.dumps(asdict(page_candidate), ensure_ascii=False) + "\n")
                    
            return candidates
        
    async def filter(self, raw_candidates):
        repeated_blocks = self.find_repeated_blocks(raw_candidates)
        candidates = [self.strip_repeated(candidate, repeated_blocks) for candidate in raw_candidates]
        return [candidate for candidate in candidates if candidate.text]

    def strip_repeated(self, candidate, repeated_blocks):
        blocks = [block.strip() for block in candidate.text.split("\n\n") if block.strip()]
        return replace(candidate, text="\n\n".join(b for b in blocks if b not in repeated_blocks))

    def save(self, candidates, filename='links_clean.jsonl'):
        with open(os.path.join(SCRAPER_DIR, "links", filename), 'w', encoding="utf-8") as f:
            for candidate in candidates:
                f.write(json.dumps(asdict(candidate), ensure_ascii=False) + "\n")

    def block_document_freq(self, raw_candidates):
        freq = Counter()
        for candidate in raw_candidates:
            freq.update({block.strip() for block in candidate.text.split("\n\n") if block.strip()})
        return freq

    def find_repeated_blocks(self, raw_candidates, threshold=0.2):
        df = self.block_document_freq(raw_candidates)
        pages = len(raw_candidates)
        return {block for block, count in df.items() if (count/pages) >= threshold}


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
                with open("courses.txt", "w") as file:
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
    crawl = Crawl("pg.edu.pl")
    
    #DEBUG
    # l = []
    # with open(os.path.join(SCRAPER_DIR, "links", 'links.jsonl'), 'r', encoding='utf-8') as f:
    #     links = [Page_candidate(**json.loads(line)) for line in f if line.strip()]
    # page = Page_analysis(l)
    # repeated = page.find_repeated_blocks(links)
    # print(f'stron: {len(links)}, powtarzajacych sie blokow: {len(repeated)}')
    # clean = asyncio.run(page.filter(links))
    # before = sum(len(c.text) for c in links)
    # after = sum(len(c.text) for c in clean)
    # print(f'stron przed: {len(before)}, '
    #       f'stron po odsiewie: {len(clean)}')
    # page.save(clean)


