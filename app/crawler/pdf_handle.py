
import logging
from collections import defaultdict
from urllib.parse import urlparse, urljoin
import lxml.html
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from crawl4ai.utils import normalize_url
import os
import httpx
from app.crawler.data_types import Pdf_candidate
from typing import Callable
from app.crawler.helpers import host_of, url_key, now, pdf_filename
from app.paths import PDF_DIR

logger = logging.getLogger(__name__)

class Pdf_download:
    def __init__(self, university_url, directory=PDF_DIR):
        self.university_url = university_url
        self.directory = os.path.join(directory, host_of(university_url))
        os.makedirs(self.directory, exist_ok=True)

    async def run(self, links: list[str], grade_pdf, templates=None) -> list:
        '''
        Commands download of pdfs (in beam search) or a single pdf in gbfs.

        Args:
            links (list[str]): list of pdfs url adresses
            grade_pdf (Callable[Pdf_candiate]): DOKONCZ
            templates (Dom_templates, optional): Dataclass of all clusters. Defaults to None.

        Returns:
            list: 
        '''        
        pdfs = []
        self.skipped = 0
        async with httpx.AsyncClient(follow_redirects=True, timeout=6, verify=False) as client:
            for link in links:
                if templates and not templates.allow_link_download(link.get("dom_paths")):
                    self.skipped += 1
                    logger.debug(f"pdf rejected by templates: {link['href']}")
                    continue
                pdf = await self.download(client, link)
                if pdf:
                    pdfs.append(pdf)
                    goals_done = grade_pdf(pdf)
                    if templates:
                        templates.update_clusters(pdf)
                    if goals_done:
                        logger.info("goals satisfied during pdf download, stopping")
                        break
        if links:
            logger.info(f"pdfs: {len(pdfs)}/{len(links)} downloaded, {self.skipped} rejected by templates")
        return pdfs

    def candidate(self, link, path):
        return Pdf_candidate(url=link['href'], pdf_path=path, depth=link['depth'],
                             parent=link.get('parent'), university_url=self.university_url,
                             key=url_key(link['href']), dom_paths=link.get('dom_paths'), time = now())

    async def download(self, client: httpx.AsyncClient, link:dict) -> Pdf_candidate | None:
        '''
        Performs http get on link that is determined as pdf, to download files content.

        Args:
            client (AsyncClient): _description_
            link (dict): _description_

        Returns:
            _type_: _description_
        '''        
        url = link['href']
        path = os.path.join(self.directory, pdf_filename(url))
        if os.path.exists(path):
            logger.debug(f"pdf already on disk: {url}")
            return self.candidate(link, path)
        try:
            response = await client.get(url)
            response.raise_for_status()
        except Exception as error:
            logger.warning(f"pdf download failed: {url} ({error!r})")
            return None
        if not response.content.startswith(b"%PDF"):
            logger.debug(f"not a pdf (content-type: {response.headers.get('content-type')}): {url}")
            return None
        with open(path, "wb") as f:
            f.write(response.content)
        return self.candidate(link, path)
