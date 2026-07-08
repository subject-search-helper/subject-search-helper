'''First tier of scrapping if webside has sitemap, to safe resources.'''

#uv run python -m app.scraper.sitemap
from crawl4ai import (
    AsyncUrlSeeder, SeedingConfig,
    DomainMapper, DomainMapperConfig,
    AsyncWebCrawler, CrawlerRunConfig, CacheMode,
)
from crawl4ai.deep_crawling import BestFirstCrawlingStrategy
from crawl4ai.deep_crawling.filters import FilterChain, DomainFilter, URLPatternFilter
from crawl4ai.deep_crawling.scorers import KeywordRelevanceScorer
import asyncio

async def sitemap_search():
    seeder = AsyncUrlSeeder()
    config = SeedingConfig(
        source="sitemap+cc",
        extract_head=True,
        pattern="*",
        concurrency=20
    )

    urls = await seeder.urls("https://www.tuwien.at/", config)
    for url in urls:
        print(url)

if __name__ == '__main__':
    asyncio.run(sitemap_search())