import asyncio
import json
import logging
import os
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace

from crawl4ai import (
    AsyncWebCrawler,
    BrowserConfig,
    CrawlerRunConfig,
    DefaultMarkdownGenerator,
    PruningContentFilterLXML,
)
from crawl4ai.content_filter_strategy import PruningContentFilterLXML
from numpy import ndarray

from app.crawler.clusters import Dom_templates
from app.crawler.data_types import Fetch_result, Page_candidate, Pdf_candidate
from app.crawler.handle_js import *
from app.crawler.helpers import *
from app.crawler.link_extract import Link_extract
from app.crawler.utils import *
from app.embeddings.run_embeddings import rerank, run_embeddings

logger = logging.getLogger(__name__)


class Page_analysis:
    def __init__(self, keywords: list[str], anty_keywords: list[str], corpus = None,
                 og_link: str | None = None, domain_config: str = "all") -> None:
        self.keywords = keywords
        self.anty_keywords = anty_keywords
        self.corpus = corpus
        self.og_link = og_link
        self.domain_config = domain_config
        self.root_html = None
        self.crawler = None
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
        # os.makedirs(LINKS_DIR, exist_ok=True)


    def analyse(self, url_list: list[dict], grade_site: Callable[[Page_candidate], bool],
                templates: Dom_templates | None = None, rank: bool = False) -> list[Page_candidate]:
        '''
        Downloads content of a page (or pages in beam search), and sends their content for grading

        Args:
            url_list (list[dict]): List of links to be analysed
            grade_site (Callable[[Page_candidate], bool]): Called grade_site function, (passed from crawler because it relies on its attributes)
            templates (Dom_templates, optional): Dataclass containing all information regarding clusters. Defaults to None.
            rank (bool, optional): If True, candidates are ranked by embeddings, reranker and keywords (beam search),
            else their heuristic score is set to 0. Defaults to False.

        Returns:
            list[Page_candidate]: list of html page candidates with filtered text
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


    async def run(self, link_list: list[dict], grade_site: Callable[[Page_candidate], bool],
                  templates: Dom_templates | None = None) -> list[Page_candidate]:
        '''
        Main point of analysis of a html page. Commands download of page, extracts links and 
        updates clusters based on pages grade.  

        Args:
            link_list (list[dict]): list of link dicts with {"href": str, "dom_paths": list[list[str]], "parent": str, "depth": int, "title": str}
            grade_site (Callable[[Page_candidate], bool]): Called grade_site function, (passed from crawler because it relies on its attributes)
            templates (Dom_templates, optional): Dataclass containing all information regarding clusters. Defaults to None.

        Returns:
            list[Page_candidate]: list of HTML page dataclass objects
        '''        
        self.skipped = 0
        try:
            candidates = []
            failed = 0
            for link in link_list:
                if templates and not templates.allow_link_download(link.get("dom_paths")):
                    self.skipped += 1
                    logger.debug(f"page rejected by templates: {link['href']}")
                    continue
                link_str = link['href']
                result, from_store = await self.fetch(link_str)
                if not result.success:
                    failed += 1
                    logger.warning(f"page fetch failed: {link_str} "
                                   f"(status: {result.status_code}, error: {result.error_message})")
                if result.success:
                    # text = result.markdown.fit_markdown or result.markdown.raw_markdown
                    text = result.raw_md
                    child_links = Link_extract(link_str, depth=link['depth'], og_link=self.og_link,
                                               domain_config=self.domain_config).links_from_html(
                        result.html or "", result.redirected_url or link_str)
                    candidate = Page_candidate(url = link_str, text = text, raw_md=result.raw_md,
                                                     depth = link['depth'], parent = link.get('parent'),
                                                     dom_paths = link.get('dom_paths'), score = result.score,
                                                     key = url_key(link_str), child_links = child_links, title = result.title, time = now())
                    candidates.append(candidate)
                    goals_done = grade_site(candidate)
                    logger.debug(f"page fetched: {link_str} (depth {link['depth']}, score {candidate.score}, "
                                 f"chars {len(text or '')}, child links {len(child_links)}, title {candidate.title!r})")
                    if self.corpus:
                        stored = from_store and result.score is not None
                        self.corpus.save_page(candidate, None if stored else result, child_links)
                    if templates:
                        templates.update_clusters(candidate)
                    if goals_done:
                        logger.info("goals satisfied during page download, stopping")
                        break
            logger.info(f"pages: {len(candidates)} fetched, {failed} failed, "
                        f"{self.skipped} rejected by templates (of {len(link_list)} links)")
            return candidates
        finally:
            await self.close()


    async def fetch(self, url: str) -> tuple[Fetch_result, bool]:
        '''
        Single page fetch. Online by default, optionally from offline folder if
        --save_data flag is set

        Args:
            url (str): string of site link

        Returns:
            tuple[Fetch_result, bool]: crawler result, bool is true if page has been retrieved from store
        '''        
        if self.corpus:
            stored = self.corpus.load_page(url)
            if stored is not None:
                logger.info(f"page from store: {url}")
                return from_record(stored), True
        if self.crawler is None:
            self.crawler = AsyncWebCrawler(config=BrowserConfig(init_scripts=[INIT_JS]))
            await self.crawler.start()
        result = from_crawl(await self.crawler.arun(url, config=self.config))
        if self.corpus and not result.success:
            self.corpus.save_failure(url, "html", result.status_code, result.error_message)
        return result, False


    async def close(self) -> None:
        '''
        Close of crawler, used in store fetches.
        '''        
        if self.crawler is not None:
            await self.crawler.close()
            self.crawler = None


    async def fetch_links(self, url: str, depth: int) -> list[dict]:
        '''
        Fetches links from the first input page (given by user, it does not need grading).

        Args:
            url (str): string of site link
            depth (int): depth to be passed onto Link_extract

        Returns:
            list[dict]: Dictionaries containing data needed to save link in the queue.
        '''        
        try:
            result, from_store = await self.fetch(url)
        finally:
            await self.close()
        self.root_html = result.html if result.success else None
        if not result.success:
            logger.warning(f"root fetch failed: {url} (status: {result.status_code}, error: {result.error_message})")
            return []
        links = Link_extract(url, depth=depth, og_link=self.og_link,
                             domain_config=self.domain_config).links_from_html(result.html or "", result.redirected_url or url)
        if self.corpus and not from_store:
            root = Page_candidate(url=url, text=result.raw_md, depth=depth, raw_md=result.raw_md,
                                  key=url_key(url), title=result.title, time=now())
            self.corpus.save_root(root, result)
        logger.debug(f"root fetched: {url}, {len(links)} links")
        return links


    def filter(self, raw_candidates: list[Page_candidate]) -> list[Page_candidate]:
        '''
        Strips markdown to get closer to plain text. (currenty used only in no finetune embedding)

        Args:
            raw_candidates (list[Page_candidate]): list of html page candidates with raw text

        Returns:
            list[Page_candidate]: list of html page candidates with filtered text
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

    def grade(self, candidates: list[Page_candidate]) -> None:
        '''
        Grade function that leads choosing function of next roots in beam search based on embeddings

        Args:
            candidates (list[Page_candidate]): list of html page dataclass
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
    def rank_key(candidate: Page_candidate) -> tuple[bool, float | None]:
        '''
        Key for sorting candidates - reranked candidates go first, ordered by rerank score,
        the rest is ordered by heuristic score.

        Args:
            candidate (Page_candidate): dataclass of html page

        Returns:
            tuple[bool, float | None]: True if candidate was reranked, and its rerank score or heuristic score
        '''        
        reranked = candidate.rerank_score is not None
        return (reranked, candidate.rerank_score if reranked else candidate.heuristic_score)

    def grade_keywords(self, candidates: list[Page_candidate]) -> None:
        '''
        Grades ratio of keyword/antykeyword scores in candidates

        Args:
            candidates (list[Page_candidate]): list of html page dataclass
        '''        
        for candidate in candidates:
            text = candidate.text.lower()
            candidate.keyword_score = float(sum(keyword in text for keyword in self.keywords)) - float(sum(keyword in text for keyword in self.anty_keywords))


    # def save(self, candidates: list[Page_candidate] | list[Pdf_candidate], filename: str = 'links_clean.jsonl',
    #          *, directory: str) -> None:
    #     '''
    #     _summary_

    #     Args:
    #         candidates (list[Page_candidate] | list[Pdf_candidate]): _description_
    #         filename (str, optional): _description_. Defaults to 'links_clean.jsonl'.
    #         directory (str): _description_.
    #     '''        
    #     os.makedirs(directory, exist_ok=True)
    #     with open(os.path.join(directory, filename), 'w', encoding="utf-8") as f:
    #         for candidate in candidates:
    #             entry = asdict(candidate)
    #             if isinstance(entry.get("vector"), ndarray):
    #                 entry["vector"] = entry["vector"].tolist()
    #             entry.pop("child_links", None)
    #             f.write(json.dumps(entry, ensure_ascii=False) + "\n")


    def has_letter(self, text: str) -> bool:
        '''
        Checks if a site has any letters in text

        Args:
            text (str): parsed text from site

        Returns:
            bool: True, if there is any text on site
        '''        
        return any(char.isalnum() for char in text)


    def find_repeated(self, candidates: list[Page_candidate], separator: str, threshold: float) -> set[str]:
        '''
        Finds repeated parts across given candidate parts (blocks or lines)

        Args:
            candidates (list[Page_candidate]): list of dataclasses of html pages
            separator (str): separator of blocks (\n for lines and \n\n for blocks)
            threshold (float): threshold of how many pages in level need the same content for it
            to be deleted.

        Returns:
            set[str]: parts of text that are frequently repeated across pages
        '''        
        freq = Counter()
        for candidate in candidates:
            freq.update({unit.strip() for unit in candidate.text.split(separator) if unit.strip()})
        pages = len(candidates)
        return {unit for unit, count in freq.items() if (count/pages) >= threshold and count >=2}


    def strip_blocks(self, candidates: list[Page_candidate], threshold: float = 0.2) -> list[Page_candidate]:
        '''
        Strips markdown from repeated blocks to exclude boilerplates (menu, footer etd)

        Args:
            candidates (list[Page_candidate]): list of dataclasses of html pages
            threshold (float, optional): Threshold for repeated blocks within a level. Defaults to 0.2.

        Returns:
            list[Page_candidate]: Candidates with updated text field
        '''        
        repeated = self.find_repeated(candidates, "\n\n", threshold)
        stripped = []
        for candidate in candidates:
            blocks = [block for block in (b.strip() for b in candidate.text.split("\n\n"))
                      if block and block not in repeated and self.has_letter(block)]
            stripped.append(replace(candidate, text="\n\n".join(blocks)))
        return stripped


    def strip_lines(self, candidates: list[Page_candidate], threshold: float = 0.35) -> list[Page_candidate]:
        '''
        Strips markdown lines from markdown structure elements.

        Args:
            candidates (list[Page_candidate]): list of dataclasses of html pages
            threshold (float, optional): threshold of how many pages in level need the same content for it
            to be deleted. Defaults to 0.35.

        Returns:
            list[Page_candidate]: Candidates with updated text field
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


    def clean(self, candidates: list[Page_candidate]) -> list[Page_candidate]:
        '''
        Cleans up markdown text from remaining trash space signs

        Args:
            candidates (list[Page_candidate]): list of dataclasses of html pages
        Returns:
            list[Page_candidate]: Candidates with updated text field
        '''        
        cleaned = []
        for candidate in candidates:
            text = re.sub(r'\n', ' ', candidate.text)
            cleaned.append(replace(candidate, text = text))
        return cleaned