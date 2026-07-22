'''First tier of scrapping to safe resources.'''
#uv run python -m app.scraper.link_extractor
from crawl4ai import AsyncUrlSeeder, SeedingConfig, AsyncWebCrawler
import os
import asyncio
import json
import re
from urllib.parse import urlparse

SCRAPER_DIR = os.path.dirname(__file__)

class Link_extract:
    def __init__(self, link):
        self.link = link

    async def run(self):
        self.sitemap_links = await self.sitemap_run()
        self.main_subpages_links = await self.subpages_run()
        self.crt_links = await self.crt_run()
        self.links = self.crt_links + self.sitemap_links + self.main_subpages_links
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
            links = [{"url": link["href"], "status": "valid"}
                     for link in result.links.get("internal", [])]
        return links

    async def crt_run(self):
        return []

class Url_filter:
    def __init__(self, og_link, link_list):
        with open(os.path.join(SCRAPER_DIR, "keywords.json"), encoding="utf-8") as f:
            keywords = json.load(f)
        with open(os.path.join(SCRAPER_DIR, "anty_keywords.json"), encoding="utf-8") as f:
            anty_keywords = json.load(f)
        languages = list(keywords.keys())
        language = self.extract_laguage(og_link, languages)
        self.filtered_urls = self.exclude_unrelevant(link_list, anty_keywords, language)

    def extract_laguage(self, og_link, languages):
        labels = re.split(r"[./\-]+", og_link)
        for language in languages:
            if language in labels:
                return language
        return "fallback"
    
    def exclude_unrelevant(self, link_list, anty_keywords, language):
        filtered_urls = [link for link in link_list if link["status"] == 'valid' and not any(keyword in link["url"].lower() for keyword in (anty_keywords.get(language, []) + anty_keywords.get("fallback", []))) ]
        return filtered_urls


class Crawl:
    def __init__(self, raw_link):
        self.link = self.strip_link(raw_link)
        seeder = Link_extract(self.link)
        urls, found = asyncio.run(seeder.run())
        print(len(urls))
        if found:
            url_filter = Url_filter(self.link, urls)
            #debug
            print(f"before: {len(urls)}  after: {len(url_filter.filtered_urls)}")
            with open("courses.txt", "w") as file:
                for url in url_filter.filtered_urls:
                    file.write(f'{url["url"]}\n')
            with open("courses_raw.txt", "w") as file:
                for url in url_filter.filtered_urls:
                    file.write(f'{url["url"]}\n')

    def strip_link(self, og_link):
        parsed = urlparse(og_link if "//" in og_link else "//" + og_link, scheme="https")
        return f"{parsed.scheme}://{parsed.netloc}"               
    

if __name__ == '__main__':
    crawl = Crawl("https://www.pg.edu.pl/")