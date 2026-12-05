import asyncio
import json
import logging

from crawl4ai.content_filter_strategy import PruningContentFilterLXML
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from typing import Any
from urllib.parse import urlparse
import httpx
import numpy as np
from crawl4ai import (
    AsyncWebCrawler,
    BrowserConfig,
    CrawlerRunConfig,
    DefaultMarkdownGenerator,
    PruningContentFilterLXML,
)
from numpy import ndarray

from app.crawler.handle_js import *
from app.crawler.helpers import *
from app.crawler.utils import *
from app.crawler.data_types import Page_candidate
from app.crawler.clusters import Dom_cluster
from app.crawler.link_extract import Link_extract
from app.embeddings.run_embeddings import rerank, run_embeddings
from app.paths import LINKS_DIR

logger = logging.getLogger(__name__)


class Page_analysis:
    def __init__(self, keywords, anty_keywords, corpus=None, og_link=None, domain_config="all") -> None:
        self.keywords = keywords
        self.anty_keywords = anty_keywords
        self.corpus = corpus
        self.og_link = og_link
        self.domain_config = domain_config
        self.root_html = None
        self.config = CrawlerRunConfig(
            excluded_tags=['footer', 'nav', 'style'],
            excluded_selector= ".cky-modal, .cky-btn-revisit-wrapper",
            remove_consent_popups=True,
            exclude_all_images=True,
            exclude_social_media_links=True,
            exclude_external_links=True,
            flatten_shadow_dom=True,
            page_timeout = 20000,
            wait_for=QUIET_WAIT,
            wait_for_timeout=QUIET_TIMEOUT,
            markdown_generator=DefaultMarkdownGenerator(
                options={
                    "body_width": 100,
                    "escape_html":True,
                    "skip_internal_links":True,
                    "ignore_links": True,

                },            
                content_filter = PruningContentFilterLXML(
                threshold = 0.5,
                threshold_type= "dynamic"
                )
            ),
        )
        os.makedirs(LINKS_DIR, exist_ok=True)


    def analyse(self, url_list: list, grade_site, templates=None, rank = False) -> list:
        '''
        Downloads content of a page (or pages in beam search), and sends their content for grading, 
        if filename is given, 

        Args:
            url_list (list[str]): List of links to be analysed
            grade_site (_type_): _description_
            raw_filename (_type_, optional): _description_. Defaults to None.
            templates (_type_, optional): _description_. Defaults to None.
            rank (bool, optional): _description_. Defaults to False.

        Returns:
            list: _description_
        '''        
        raw_candidates = asyncio.run(self.run(url_list, grade_site, templates))
        candidates = self.filter(raw_candidates)
        #embedding ranking only for beam search
        if rank:
            self.grade(candidates)
        else:
            for candidate in candidates:
                candidate.heuristic_score = 0.0
        return candidates

    async def run(self, link_list, grade_site, templates=None)-> list:
        '''
        _summary_

        Args:
            link_list (_type_): _description_
            grade_site (_type_): _description_
            templates (_type_, optional): _description_. Defaults to None.

        Returns:
            list(Page_candidate): _description_
        '''        
        self.skipped = 0
        async with AsyncWebCrawler(config=BrowserConfig(init_scripts=[INIT_JS])) as crawler:
            candidates = []
            failed = 0
            for link in link_list:
                if templates and not templates.allow_link_download(link.get("dom_paths")):
                    self.skipped += 1
                    logger.debug(f"page rejected by templates: {link['href']}")
                    continue
                link_str = link['href']
                result = await crawler.arun(link_str, config = self.config)
                if not result.success:
                    failed += 1
                    logger.warning(f"page fetch failed: {link_str} "
                                   f"(status: {result.status_code}, error: {result.error_message})")
                if result.success:
                    # text = result.markdown.fit_markdown or result.markdown.raw_markdown
                    text = result.markdown.raw_markdown
                    child_links = Link_extract(link_str, depth=link['depth'], og_link=self.og_link,
                                               domain_config=self.domain_config).links_from_html(
                        result.html, result.redirected_url or link_str)
                    candidate = Page_candidate(url = link_str, text = text, raw_md=result.markdown.raw_markdown,
                                                     depth = link['depth'], parent = link.get('parent'),
                                                     dom_paths = link.get('dom_paths'),
                                                     key = url_key(link_str), child_links = child_links, title = (result.metadata or {}).get("title"), time = now())
                    candidates.append(candidate)
                    goals_done = grade_site(candidate)
                    logger.debug(f"page fetched: {link_str} (depth {link['depth']}, score {candidate.score}, "
                                 f"chars {len(text or '')}, child links {len(child_links)}, title {candidate.title!r})")
                    if self.corpus:
                        self.corpus.save_page(result, link, candidate.score, child_links)
                    if templates:
                        templates.update_clusters(candidate)
                    if goals_done:
                        logger.info("goals satisfied during page download, stopping")
                        break
            logger.info(f"pages: {len(candidates)} fetched, {failed} failed, "
                        f"{self.skipped} rejected by templates (of {len(link_list)} links)")
            return candidates

    async def fetch_links(self, url, depth):# -> list:
        '''
        _summary_

        Args:
            url (_type_): _description_
            depth (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        async with AsyncWebCrawler(config=BrowserConfig(init_scripts=[INIT_JS])) as crawler:
            result = await crawler.arun(url, config=self.config)
        self.root_html = result.html if result.success else None
        if not result.success:
            logger.warning(f"root fetch failed: {url} (status: {result.status_code}, error: {result.error_message})")
            return []
        links = Link_extract(url, depth=depth, og_link=self.og_link,
                             domain_config=self.domain_config).links_from_html(result.html, result.redirected_url or url)
        logger.debug(f"root fetched: {url}, {len(links)} links")
        return links

    def filter(self, raw_candidates):
        '''
        Strips markdown to get closer to plain text. (currenty used only in no finetune embedding)

        Args:
            candidates (_type_): _description_
            threshold (float, optional): _description_. Defaults to 0.35.

        Returns:
            _type_: _description_
        '''  
        candidates = self.strip_blocks(raw_candidates)
        candidates = self.strip_lines(candidates)
        candidates = self.clean(candidates)
        kept = [candidate for candidate in candidates if candidate.text]
        for candidate in candidates:
            if not candidate.text:
                logger.debug(f"no text left after boilerplate removal: {candidate.url}")
        if len(kept) < len(candidates):
            logger.info(f"filter: {len(candidates) - len(kept)}/{len(candidates)} pages empty after cleaning")
        return kept

    def grade(self, candidates):
        '''
        _summary_

        Args:
            candidates (_type_): _description_
        '''        
        run_embeddings(candidates)
        rerank(candidates)
        self.grade_keywords(candidates)
        for candidate in candidates:
            if candidate.cosine_similarity is None:
                candidate.cosine_similarity = 0
            candidate.heuristic_score = candidate.cosine_similarity + candidate.keyword_score
        candidates.sort(key=self.rank_key, reverse=True)
        reranked = sum(candidate.rerank_score is not None for candidate in candidates)
        logger.debug(f"graded {len(candidates)} pages ({reranked} reranked), top: "
                     + ", ".join(f"{c.url} ({self.rank_key(c)[1]:.3f})" for c in candidates[:3]))

    @staticmethod
    def rank_key(candidate):
        '''
        _summary_

        Args:
            candidate (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        reranked = candidate.rerank_score is not None
        return (reranked, candidate.rerank_score if reranked else candidate.heuristic_score)

    def grade_keywords(self, candidates):
        '''
        _summary_

        Args:
            candidates (_type_): _description_
        '''        
        for candidate in candidates:
            text = candidate.text.lower()
            candidate.keyword_score = float(sum(keyword in text for keyword in self.keywords)) - float(sum(keyword in text for keyword in self.anty_keywords))


    def save(self, candidates, filename='links_clean.jsonl', directory=LINKS_DIR):
        '''
        _summary_

        Args:
            candidates (_type_): _description_
            filename (str, optional): _description_. Defaults to 'links_clean.jsonl'.
            directory (_type_, optional): _description_. Defaults to LINKS_DIR.
        '''        
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, filename), 'w', encoding="utf-8") as f:
            for candidate in candidates:
                entry = asdict(candidate)
                if isinstance(entry.get("vector"), ndarray):
                    entry["vector"] = entry["vector"].tolist()
                entry.pop("child_links", None)
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def has_letter(self, text):
        return any(char.isalnum() for char in text)

    def find_repeated(self, candidates, separator, threshold):# -> set:
        '''
        _summary_

        Args:
            candidates (_type_): _description_
            separator (_type_): _description_
            threshold (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        freq = Counter()
        for candidate in candidates:
            freq.update({unit.strip() for unit in candidate.text.split(separator) if unit.strip()})
        pages = len(candidates)
        return {unit for unit, count in freq.items() if (count/pages) >= threshold and count >=2}

    def strip_blocks(self, candidates, threshold=0.2):
        '''
        Strips markdown from repeated lines to exclude boilerplates (menu, footer etd)

        Args:
            candidates (_type_): _description_
            threshold (float, optional): Threshold for repeated blocks within a level. Defaults to 0.2.

        Returns:
            _type_: _description_
        '''        
        repeated = self.find_repeated(candidates, "\n\n", threshold)
        stripped = []
        for candidate in candidates:
            blocks = [block for block in (b.strip() for b in candidate.text.split("\n\n"))
                      if block and block not in repeated and self.has_letter(block)]
            stripped.append(replace(candidate, text="\n\n".join(blocks)))
        return stripped

    def strip_lines(self, candidates, threshold=0.35):
        '''
        Strips markdown lines from structure.

        Args:
            candidates (_type_): _description_
            threshold (float, optional): _description_. Defaults to 0.35.

        Returns:
            _type_: _description_
        '''        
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

    def clean(self, candidates) -> list:
        '''
        _summary_

        Args:
            candidates (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        cleaned = []
        for candidate in candidates:
            text = re.sub(r'\n', ' ', candidate.text)
            cleaned.append(replace(candidate, text = text))
        return cleaned