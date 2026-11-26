from crawl4ai import (AsyncWebCrawler, BrowserConfig,
                      CrawlerRunConfig, CacheMode, DefaultMarkdownGenerator, PruningContentFilterLXML)
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from crawl4ai.utils import normalize_url
# from crawl4ai.content_filter_strategy import PruningContentFilterLXML
import os
import asyncio
import json
import re
import logging
import httpx
import lxml.html
import lxml.etree
from urllib.parse import urlparse, urljoin
from dataclasses import dataclass, asdict, replace
from typing import Optional
from collections import Counter, defaultdict
from app.embeddings.run_embeddings import run_embeddings, rerank
from app.crawler.helpers import *
from app.pdf_extractor import PDFChecker, PageChecker, PageContent
from app.crawler.handle_js import *
from app.pdf_extractor.utils import pdf_to_markdown
import numpy as np
from numpy import ndarray

logger = logging.getLogger(__name__)

SCRAPER_DIR = os.path.dirname(__file__)
LINKS_DIR = os.path.join(SCRAPER_DIR, "links")
CORPUS_DIR = os.path.join(SCRAPER_DIR, "corpus")
KEYWORDS_DIR = os.path.join(SCRAPER_DIR, "keywords")
PDF_DIR = os.path.join(SCRAPER_DIR, "pdf")
SKIP_HREF = ("javascript:", "mailto:", "tel:", "#")
LANGUAGE_CODES = "bg|cs|da|de|el|en|es|et|fi|fr|ga|hr|hu|is|it|lt|lv|mt|nb|nl|no|pl|pt|ro|ru|sk|sl|sv|tr|uk|zh"
PATH_LANG_REGEX = re.compile(rf"^(/[^/]+)?/({LANGUAGE_CODES})([-_][a-z]{{2}})?(/|$)")
LANG_SIGN_REGEX = re.compile(rf"(lang|locale|language|sprache|hl|idioma)=({LANGUAGE_CODES})")
HTML_LANG_REGEX = re.compile(r"<html[^>]*\slang=[\"']?([a-z]{2})", re.IGNORECASE)

@dataclass
class Page_candidate:
    url: str
    text: str
    depth: int
    parent: Optional[str] = None
    keyword_score: Optional[float] = 0.0
    cosine_similarity: Optional[float] = None
    vector: Optional[ndarray] = None
    rerank_score: Optional[float] = None
    heuristic_score: Optional[float] = None
    raw_md: Optional[str] = None
    score: Optional[float] = None
    dom_paths: Optional[list] = None
    key: Optional[str] = None
    child_links: Optional[list] = None
    title: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.vector, list):
            self.vector = np.asarray(self.vector, dtype=np.float32)

@dataclass
class Pdf_candidate:
    url: str
    pdf_path: str
    depth: int
    parent: Optional[str] = None
    university_url: Optional[str] = None
    score: Optional[float] = None
    key: Optional[str] = None
    dom_paths: Optional[list] = None
    raw_md: Optional[str] = None
    title: Optional[str] = None


def load_candidates(host: str):
    host_dir = os.path.join(CORPUS_DIR, host)
    pdf_candidates = [Pdf_candidate(**entry) for entry in read_jsonl(os.path.join(host_dir, "pdfs.jsonl"))]
    page_candidates = [Page_candidate(**entry) for entry in read_jsonl(os.path.join(host_dir, "links_clean.jsonl"))]
    return page_candidates, pdf_candidates


def dom_token(node):
    classes = (node.get("class") or "").split() #example: <div class="course ui-widget" id="main">
    ident = (node.get("id") or "").strip()
    return node.tag + ("." + " ".join(classes) if classes else "") + ("#" + ident if ident else "")


DOMAIN_CONFIGS = ("all", "same_host", "faculty_only")


def scope_prefix(url):
    '''Path of the url up to its last "/" '''
    path = urlparse(url).path or "/"
    return path[:path.rfind("/") + 1]


class Link_extract:
    def __init__(self, link, depth=0, og_link=None, domain_config="all"):
        if domain_config not in DOMAIN_CONFIGS:
            raise ValueError(f"unknown domain_config {domain_config!r}, expected one of {DOMAIN_CONFIGS}")
        self.link = link
        self.depth = depth
        self.og_link = og_link or link
        self.domain_config = domain_config
        self.host = get_site_domain(self.og_link)
        self.start_host = host_of(self.og_link)
        self.prefix = scope_prefix(self.og_link)

    def same_host(self, href):
        host = host_of(href)
        if self.domain_config == "same_host":
            return host == self.start_host
        if self.domain_config == "faculty_only":
            return host == self.start_host and (urlparse(href).path or "/").startswith(self.prefix)
        return host == self.host or host.endswith("." + self.host)

    async def run(self):
        config = CrawlerRunConfig(
            scraping_strategy=LXMLWebScrapingStrategy(),
            cache_mode=CacheMode.BYPASS,
            exclude_all_images=True,
            verbose=True,
            max_retries=1,
            page_timeout = 15000,
            check_robots_txt=False,
            wait_for=QUIET_WAIT,
            wait_for_timeout=QUIET_TIMEOUT,
        )

        browser_config = BrowserConfig(headless=True, text_mode=True, light_mode=True, init_scripts=[INIT_JS])
        async with AsyncWebCrawler(config=browser_config) as crawler:
            result = await crawler.arun(self.link, config=config)
        if not result.success:
            logger.warning(f"link extraction failed for {self.link} "
                           f"(status: {result.status_code}, error: {result.error_message})")
            return [], False
        links = self.links_from_html(result.html, result.redirected_url or self.link)
        logger.debug(f"{self.link}: {len(links)} same-host links extracted")
        return links, len(links) > 0

    def links_from_html(self, html, base_url):
        links = {}
        paths, abs_links, titles= self.get_dom_path_to_link(html, base_url)
        for link in abs_links.keys():
            href = abs_links[link]
            href = strip_noise(href)
            if href and href not in links and self.same_host(href):
                links[href] = {"href": href, "title": titles[link], "depth": self.depth + 1,
                            "dom_paths": paths[link]}
        return list(links.values())

    def get_dom_path_to_link(self, html, base_url):
        dom_paths = defaultdict(list)
        links = defaultdict(list)
        titles = defaultdict(list)
        # diff_node_links = {}
        if not html:
            logger.debug(f"{base_url}: empty html, no links")
            return dom_paths, links, titles
        try:
            tree = lxml.html.fromstring(html)
        except Exception as error:
            logger.warning(f"{base_url}: html could not be parsed ({error!r}), no links")
            return dom_paths, links, titles
        base_tags = tree.xpath("//head/base[@href]")
        if base_tags:
            base_tag = urljoin(base_url, base_tags[0].get("href").strip())
        else:
            base_tag = None
        for link_tag in tree.xpath("//a | //area | //frame | //iframe | //*[@data-href]"):
            relative_link = (link_tag.get("href") or link_tag.get("src") or "").strip()
            data_node = (link_tag.get("data-href") or "").strip()
            # diff_link_node = False
            if data_node and not (link_tag.get("href") or link_tag.get("src")):
                #handle situation of double nodes, taking only exterior
                parent_node = link_tag.getparent()
                if parent_node and (parent_node.get("data-href") or "").strip() == data_node:
                    continue
                # diff_link_node = True
                relative_link = data_node
            if not relative_link or relative_link.lower().startswith(SKIP_HREF):
                continue
            steps = []
            for node in reversed(list(link_tag.iterancestors())):
                steps.append(dom_token(node))
            steps.append(dom_token(link_tag))
            try:
                if base_tag and base_tag is not None:
                    absolute_url =  normalize_url(relative_link, base_tag)
                else:
                    absolute_url = normalize_url(relative_link, base_url)
                key = url_key(absolute_url)
                links[key]  = absolute_url
                titles[key] = link_tag.get("title")
            except Exception as error:
                logger.debug(f"{base_url}: skipped href {relative_link!r} ({error!r})")
                continue
            # if link_tag.tag in ("area", "frame", "iframe"):
            #     diff_link_node = True
            # if diff_link_node:
            if steps not in dom_paths[key]:
                dom_paths[key].append(steps)
        return dom_paths, links, titles


class Pdf_download:
    def __init__(self, university_url, directory=PDF_DIR):
        self.university_url = university_url
        self.directory = os.path.join(directory, host_of(university_url))
        os.makedirs(self.directory, exist_ok=True)

    async def run(self, links, grade_pdf, templates=None):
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
                             key=url_key(link['href']), dom_paths=link.get('dom_paths'))

    async def download(self, client, link):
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
        logger.debug(f"pdf saved: {url} -> {path} ({len(response.content) // 1024} KB)")
        return self.candidate(link, path)


class Url_filter:
    def __init__(self, og_link):
        with open(os.path.join(KEYWORDS_DIR, "keywords.json"), encoding="utf-8") as f:
            keywords = json.load(f)
        with open(os.path.join(KEYWORDS_DIR, "anty_keywords.json"), encoding="utf-8") as f:
            anty_keywords = json.load(f)
        self.language = self.extract_language(og_link, list(keywords.keys()))
        self.keywords = self.for_language(keywords)
        self.anty_keywords = self.for_language(anty_keywords)
        self.og_link_language = self.check_language(og_link)
        self.site_language = self.og_link_language
        logger.info(f"language: {self.language}, keywords: {len(self.keywords)}, "
                    f"anty keywords: {len(self.anty_keywords)}, og link language: {self.og_link_language}")

    def extract_language(self, og_link, languages):
        labels = urlparse(og_link).netloc.lower().split(".")
        for language in languages:
            if language in labels:
                return language
        return "fallback"

    def for_language(self, table):
        return list(dict.fromkeys(table.get(self.language, []) + table.get("fallback", [])))

    def check_language(self, link):
        p = urlparse(link.lower())
        match = PATH_LANG_REGEX.search(p.path) or LANG_SIGN_REGEX.search(p.query)
        return match.group(2) if match else None

    def set_site_language(self, html):
        if self.site_language:
            return
        match = HTML_LANG_REGEX.search(html or "")
        if match:
            self.site_language = match.group(1).lower()
            source = "html lang"
        # elif self.language != "fallback":
        #     self.site_language = COUNTRY_LANGUAGES.get(self.language, self.language)
        #     source = "country"
        else:
            source = "none"
        logger.info(f"site language: {self.site_language} (from {source})")

    def is_other_language(self, link):
        language = self.check_language(link)
        return bool(self.site_language and language and language != self.site_language)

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
    def __init__(self, keywords, anty_keywords, corpus=None, og_link=None, domain_config="all"):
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
            page_timeout = 15000,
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

#TODO - zmiana filtra bo zmiana algorytmu

    def analyse(self, link_list, grade_site, raw_filename=None, templates=None, rank = False):
        raw_candidates = asyncio.run(self.run(link_list, grade_site, templates))
        if raw_filename:
            self.save(raw_candidates, raw_filename)
        candidates = self.filter(raw_candidates)
        if rank:
            self.grade(candidates)
        else:
            for candidate in candidates:
                candidate.heuristic_score = 0.0
        return candidates

    async def run(self, link_list, grade_site, templates=None):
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
                                                     key = url_key(link_str), child_links = child_links, title = (result.metadata or {}).get("title"))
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

    async def fetch_links(self, url, depth):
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
        reranked = candidate.rerank_score is not None
        return (reranked, candidate.rerank_score if reranked else candidate.heuristic_score)

    def grade_keywords(self, candidates):
        for candidate in candidates:
            text = candidate.text.lower()
            candidate.keyword_score = float(sum(keyword in text for keyword in self.keywords)) - float(sum(keyword in text for keyword in self.anty_keywords))


    def save(self, candidates, filename='links_clean.jsonl', directory=LINKS_DIR):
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
    def __init__(self, og_link, beam=5, max_depth=5, max_pages=500, goals_needed = 20, corpus=None,
                 domain_config="all", switch_language = False):
        if domain_config not in DOMAIN_CONFIGS:
            raise ValueError(f"unknown domain_config {domain_config!r}, expected one of {DOMAIN_CONFIGS}")
        self.og_link = og_link
        self.beam = beam
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.goals_needed = goals_needed
        self.corpus = corpus
        self.domain_config = domain_config
        self.switch_language = switch_language
        self.url_filter = Url_filter(og_link)
        self.analysis = Page_analysis(self.url_filter.keywords, self.url_filter.anty_keywords,
                                      corpus=corpus, og_link=og_link, domain_config=domain_config)
        self.roots = [[og_link]]
        self.visited = {normalize(og_link)}
        self.all_candidates = []
        self.all_pdfs = []
        self.pages_scraped = 0
        self.goals_found = 0
        self.depth = 0
        self.stop_reason = None
        self.pdf_checker= PDFChecker()
        self.page_checker = PageChecker()
        self.goal_pages = []
        self.target_templates = []
        self.level_templates = []
        self.page_cache = {}
        self.child_links = {} 
        self.root_fetches = 0
        self.live_plot = False
        logger.info(f"crawl init: {og_link} (beam {beam}, max depth {max_depth}, max pages {max_pages}, "
                    f"goals needed {goals_needed}, domain config {domain_config}, switch language {switch_language})")

    def run(self):
        logger.info(f"first run start: {self.og_link}")
        self.stop_reason = self.explore()
        return self.finish()

    def explore(self, templates=None):
        from app.crawler.goal_template import dom_templates
        downloader = Pdf_download(self.og_link)
        with httpx.Client(follow_redirects=True, timeout=6, verify=False) as client:
            while True:
                logger.info(f"level {self.depth + 1}: expanding {len(self.roots[-1])} roots")
                links = self.expand(self.roots[-1])
                if not links:
                    logger.info(f"level {self.depth + 1}: frontier empty, stopping")
                    return "frontier empty"
                pdf_links = []
                page_links = []
                dom = templates if isinstance(templates, dom_templates) else None

                for link in links:
                    if self.is_relevant(link):
                        (pdf_links if is_pdf(link['href'], client) else page_links).append(link)
                    else:
                        logger.debug(f"anty keyword rejected: {link['href']}")
                possible = len(page_links) + len(pdf_links)
                logger.info(f"level {self.depth + 1}: {len(links)} new links, {len(links) - possible} anty keyword "
                            f"rejected, {len(page_links)} pages, {len(pdf_links)} pdfs")
                rank = True
                if dom:
                    page_links = [link for link in page_links if dom.allow_link_download(link.get("dom_paths"))]
                    pdf_links = [link for link in pdf_links if dom.allow_link_download(link.get("dom_paths"))]
                    rank = False

                rejected = possible - len(page_links) - len(pdf_links)
                if dom:
                    logger.info(f"level {self.depth + 1}: templates rejected {rejected}/{possible} links before download")
                budget = max(0, self.max_pages - self.pages_scraped)
                if len(page_links) > budget:
                    logger.info(f"level {self.depth + 1}: page budget cuts {len(page_links)} pages to {budget}")
                page_links = page_links[:budget]
                pdfs = asyncio.run(downloader.run(pdf_links, self.grade_pdf, dom))
                # self.grade_pdfs(pdfs)
                self.all_pdfs.extend(pdfs)
                self.analysis.save(pdfs, f"pdfs_L{self.depth + 1}.jsonl")
                if self.is_goal_satified():
                    self.depth = self.depth +1
                    logger.info(f"level {self.depth}: goals satisfied by pdfs ({self.goals_found})")
                    return "goals_satisfied"
                cached_links = [self.page_cache[url_key(link['href'])] for link in page_links if url_key(link['href']) in self.page_cache]
                new_links = [link for link in page_links if url_key(link['href']) not in self.page_cache]
                if self.page_cache:
                    logger.info(f"level {self.depth + 1}: {len(cached_links)} pages from first run cache, "
                                f"{len(new_links)} to fetch")
                if new_links:
                    candidates = self.analysis.analyse(new_links, self.grade_site,
                                                    raw_filename=f"links_L{self.depth + 1}_raw.jsonl", templates=dom, rank= rank)
                else:
                    candidates = []
                # self.grade_sites(candidates)
                self.goal_pages.extend(candidate for candidate in candidates if candidate.score == 2)

                self.pages_scraped += len(candidates) + len(pdfs) + len(cached_links)

                cached  = self.reuse_cached(cached_links, page_links)
                candidates += cached
                for candidate in candidates:
                    if candidate.child_links is not None:
                        self.child_links[url_key(candidate.url)] = candidate.child_links
                parents = {candidate.parent for candidate in candidates + pdfs}
                if dom:
                    for cache in cached:
                        templates.update_clusters(cache)
                    for cluster in templates.clusters:
                        cluster.expanded |= cluster.all_links & parents
                    rejected += downloader.skipped + (self.analysis.skipped if new_links else 0)
                    self.rejected, self.possible = self.rejected + rejected, self.possible + possible
                    logger.info(f"rerun level {self.depth + 1}: rejected {rejected}/{possible} links")
                if not candidates:
                    logger.info(f"level {self.depth + 1}: no candidates survived filtering, stopping")
                    return "no candidates survived filtering"
                candidates.sort(key=Page_analysis.rank_key, reverse=True)
                self.depth += 1
                self.all_candidates.extend(candidates)
                self.analysis.save(candidates, f"links_L{self.depth}.jsonl")
                self.roots.append(self.next_roots(candidates, templates))
                logger.info(f"level {self.depth} done: {len(links)} links, {len(candidates)} candidates, {len(pdfs)} pdfs, "
                            f"next roots {len(self.roots[-1])}, best: {candidates[0].url}, goals: {self.goals_found}, "
                            f"pages scraped: {self.pages_scraped}/{self.max_pages}")

                if self.is_goal_satified():
                    logger.info(f"stop: goals satisfied ({self.goals_found}/{self.goals_needed})")
                    return "goals_satisfied"
                if self.depth >= self.max_depth:
                    logger.info(f"stop: max depth {self.max_depth} reached")
                    return "max_depth"
                if self.pages_scraped >= self.max_pages:
                    logger.info(f"stop: max pages {self.max_pages} reached")
                    return "max_pages"

    def is_goal_satified(self):
        return self.goals_found >= self.goals_needed

    def finish(self):
        reason = self.stop_reason
        self.all_candidates.sort(key=Page_analysis.rank_key, reverse=True)
        self.analysis.save(self.all_candidates, directory= os.path.join(CORPUS_DIR, host_of(self.og_link)))
        self.analysis.save(self.all_pdfs, "pdfs.jsonl", directory= os.path.join(CORPUS_DIR, host_of(self.og_link)))
        logger.info(f"first run stop: {reason} (levels: {self.depth}, pages: {self.pages_scraped}, "
                    f"candidates: {len(self.all_candidates)}, pdfs: {len(self.all_pdfs)}, goals: {self.goals_found}, "
                    f"root fetches: {self.root_fetches})")
        from app.crawler.goal_template import create_templates
        goal_sites = self.evaluate_links(self.all_candidates, self.all_pdfs)
        # pages_by_url = {page.url: page for page in self.all_candidates}
        templates = create_templates(goal_sites, candidates= self.all_candidates + self.all_pdfs, live_plot=self.live_plot)
        return templates

    def rerun(self, templates, max_pages=15000):
        logger.info(f"rerun start: {self.og_link} (max pages {max_pages}, "
                    f"{len(self.all_candidates)} first run pages cached)")
        self.page_cache = {url_key(page.url): page for page in self.all_candidates}
        self.roots = [[self.og_link]]
        self.visited = {normalize(self.og_link)}
        self.all_candidates, self.all_pdfs, self.goal_pages = [], [], []
        self.pages_scraped = self.goals_found = self.depth = self.rejected = self.possible = 0
        self.root_fetches = 0
        self.max_pages = max_pages
        self.goals_needed = float("inf")
        self.stop_reason = self.gbfs(templates)
        # self.stop_reason = self.explore(templates)

        logger.info(f"rerun stop: {self.stop_reason} (levels: {self.depth}, pages: {self.pages_scraped}, "
                    f"goals: {self.goals_found}, root fetches: {self.root_fetches})")
        logger.info(f"rerun rejected {self.rejected}/{self.possible} links "
                    f"({100 * self.rejected / max(1, self.possible):.0f}%)")
        goal_pdfs = [pdf for pdf in self.all_pdfs if pdf.score == 2]
        logger.info(f"rerun goals: {len(self.goal_pages)} pages, {len(goal_pdfs)} pdfs")
        return self.goal_pages, goal_pdfs


    def gbfs(self, templates):

        self.queue_children(templates, self.og_link, self.links_of(self.og_link), 1)

        with httpx.Client(follow_redirects=True, timeout=6, verify=False) as client:
            downloader = Pdf_download(self.og_link)
            while True:
                link = templates.next_download_path()
                if link is None:
                    logger.info(f"frontier empty, stopping")
                    return "frontier empty"
                if not templates.allow_link_download(link.get("dom_paths")): 
                    self.rejected += 1
                    continue
                page = None
                key = url_key(link["href"])
                if key in self.page_cache:
                    #TODO: LISTA, zmienic jak sie pozbede bfs
                    cached = self.reuse_cached([self.page_cache[key]], [link])
                    templates.update_clusters(cached[0])
                    self.pages_scraped += len(cached)
                    logger.info(f"cached page, {self.pages_scraped}/{self.max_pages} pages scraped")
                    page = cached[0]
                elif is_pdf(link["href"], client):
                    #TODO: LISTA, zmienic jak sie pozbede bfs
                    pdfs = asyncio.run(downloader.run([link], self.grade_pdf, templates))
                    self.all_pdfs.extend(pdfs)
                    self.pages_scraped += len(pdfs)
                    logger.info(f"downloaded pdf, {self.pages_scraped}/{self.max_pages} pages scraped")
                    page = pdfs[0] if pdfs else None
                else:
                    #TODO: LISTA, zmienic jak sie pozbede bfs
                    pages = self.analysis.analyse([link], self.grade_site, templates=templates, rank=False)
                    self.goal_pages.extend(p for p in pages if p.score == 2)
                    self.pages_scraped += len(pages)
                    logger.info(f"downloaded html, {self.pages_scraped}/{self.max_pages} pages scraped")
                    page = pages[0] if pages else None

                if page is None:
                    continue

                parent = link.get("parent")
                for cluster in templates.clusters:
                    if parent in cluster.all_links:
                        cluster.expanded.add(parent)

                if not isinstance(page, Pdf_candidate):
                    self.all_candidates.append(page)
                    self.queue_children(templates, page.url, page.child_links, link["depth"] + 1)

                if self.pages_scraped >= self.max_pages:
                    logger.info(f"stop: max pages {self.max_pages} reached")
                    return "max_pages"
            #     page_links = page_links[:self.max_pages - self.pages_scraped]
            #     # self.grade_pdfs(pdfs)
            #     cached_links = [self.page_cache[url_key(link['href'])] for link in page_links if url_key(link['href']) in self.page_cache]
            #     new_link = [link for link in page_links if url_key(link['href']) not in self.page_cache]
            #     if new_links:
            #         candidates = self.analysis.analyse(new_links, self.grade_site,
            #                                         raw_filename=f"links_L{self.depth + 1}_raw.jsonl", templates=templates, rank= False)
            #     else:
            #         candidates = []
            # # self.grade_sites(candidates)
            #     self.goal_pages.append(candidate if candidate.score == 2)
            #     self.pages_scraped += 1

            # cached  = self.reuse_cached(cached_links, page_links)
            # candidates += cached
            # for candidate in candidates:
            #     if candidate.child_links is not None:
            #         self.child_links[url_key(candidate.url)] = candidate.child_links
            # parents = {candidate.parent for candidate in candidates + pdfs}
            # for cache in cached:
            #     templates.update_clusters(cache)
            # for cluster in templates.clusters:
            #     cluster.expanded |= cluster.all_links & parents
            # rejected += downloader.skipped + (self.analysis.skipped if new_links else 0)
            # self.rejected, self.possible = self.rejected + rejected, self.possible + possible
            # logger.info(f"rerun level {self.depth + 1}: rejected {rejected}/{possible} links")
            # candidates.sort(key=Page_analysis.rank_key, reverse=True)
            # self.all_candidates.extend(candidates)
            # self.analysis.save(candidates, f"links_L{self.depth}.jsonl")

            #     if self.is_goal_satified():
            #         logger.info(f"stop: goals satisfied ({self.goals_found}/{self.goals_needed})")
            #         return "goals_satisfied"
            #     if self.depth >= self.max_depth:
            #         logger.info(f"stop: max depth {self.max_depth} reached")
            #         return "max_depth"
            #     if self.pages_scraped >= self.max_pages:
            #         logger.info(f"stop: max pages {self.max_pages} reached")
            #         return "max_pages"
      
    def queue_children(self, templates, parent_url, links, depth):
        if depth > self.max_depth:
            return
        for link in links or []:
            key = normalize(link["href"])
            if key in self.visited:
                continue
            self.visited.add(key)
            self.possible += 1
            if not self.is_relevant(link):
                logger.debug(f"anty keyword rejected: {link['href']}")
                self.rejected += 1
                continue
            templates.queue_link(dict(link, parent=parent_url, depth=depth))

    def is_relevant(self, link):
        if not self.switch_language and self.url_filter.is_other_language(link['href']):
            logger.debug(f"other language rejected: {link['href']}")
            return False
        text = f"{link['href']} {link.get('text') or ''} {link.get('title') or ''}".lower()
        return not any(keyword in text for keyword in self.url_filter.anty_keywords)


    # def grade_pdfs(self, pdfs):
    #     '''Heiristic grading without embeddings'''        
    #     for pdf in pdfs:
    #         if self.grade_pdf(pdf):
    #             pass

    def grade_pdf(self, pdf):
        pdf.score = 2 if self.pdf_checker.check_pdf(pdf.pdf_path) else 0
        if pdf.score == 2:
            self.goals_found += 1
            logger.info(f"goal pdf #{self.goals_found} (depth {pdf.depth}): {pdf.url}")
            pdf.raw_md = pdf_to_markdown(pdf.pdf_path)
        else:
            logger.debug(f"pdf not a goal: {pdf.url}")
        if self.corpus:
            self.corpus.save_pdf(pdf)
        return self.is_goal_satified()


    # def grade_sites(self, sites):
    #     '''Heiristic grading without embeddings'''
    #     for site in sites:
    #         self.grade_site(site)

    def grade_site(self, site):
        page = PageContent.from_markdown(site.raw_md or site.text, url=site.url)
        site.score = 2 if self.page_checker.check_page(page) else 0
        if site.score == 2:
            # self.goal_pages.append(site)
            self.goals_found += 1
            logger.info(f"goal page #{self.goals_found} (depth {site.depth}): {site.url}")
        return self.is_goal_satified()

    def reuse_cached(self, cached, page_links):
        links_by_key = {url_key(link['href']): link for link in page_links}
        reused = []
        for page in cached:
            link = links_by_key[url_key(page.url)]
            site = replace(page, depth=link['depth'], parent=link.get('parent'), dom_paths=link.get('dom_paths'))
            if self.corpus:
                self.corpus.save_visit(site)
            if site.score == 2:
                self.goal_pages.append(site)
                self.goals_found += 1
                logger.debug(f"goal page from cache #{self.goals_found} (depth {site.depth}): {site.url}")
            reused.append(site)
        if reused:
            logger.debug(f"reused {len(reused)} cached pages, "
                         f"{sum(site.score == 2 for site in reused)} of them goals")
        return reused

    def pick_roots(self, candidates):
        roots, texts = [], set()
        for candidate in candidates:
            if candidate.text not in texts:
                texts.add(candidate.text)
                roots.append(candidate.url)
            if len(roots) == self.beam:
                break
        logger.info(f"chosen roots ({len(roots)}/{self.beam}): {roots}")
                #TODO: add handling of page=x for second crawler run
        return roots

    def next_roots(self, candidates, templates):
        from app.crawler.goal_template import dom_templates
        if templates is None:
            return self.pick_roots(candidates) #beam
        if isinstance(templates, dom_templates):
            roots = [candidate.url for candidate in candidates if templates.allow_candidate_expand(candidate)]
            logger.info(f"templates allow expanding {len(roots)}/{len(candidates)} candidates")
            return roots
        roots = [page.url for page in self.match_template(candidates, templates)] #bfs with cutting out irrelevant
        logger.info(f"embedding templates matched {len(roots)}/{len(candidates)} candidates")
        return roots

    def match_template(self, candidates, templates, margin=0.05):
        from app.crawler.goal_template import angle_between
        valid = []
        for candidate in candidates:
            heights = [height for height, template in templates.items()
                       if height > 0 and angle_between(candidate.vector, template.vector) <= template.tolerance + margin]
            if heights and candidate.depth + min(heights) <= self.max_depth:
                valid.append(candidate)
        return valid

    # def match_dom_template(self, candidates, templates):
    #     '''Returns candidates that satisfy criteria for being next roots.'''
    #     return [candidate for candidate in candidates if templates.allow_download(candidate)]

    def links_of(self, root):
        '''Links of a root; only a page never downloaded (og_link) is fetched, once per crawl.'''
        key = url_key(root)
        if key not in self.child_links:
            self.root_fetches += 1
            logger.debug(f"root not downloaded before, fetching: {root}")
            self.child_links[key] = asyncio.run(self.analysis.fetch_links(root, self.depth))
            if root == self.og_link:
                self.url_filter.set_site_language(self.analysis.root_html)
        return [dict(link, depth=self.depth + 1) for link in self.child_links[key]]

    def expand(self, roots):
        per_root, seen = [], set()
        for root in roots:
            found_links = self.links_of(root)
            if not found_links:
                logger.debug(f"root has no links: {root}")
                continue
            fresh = []
            for link in found_links:
                key = normalize(link["href"])
                if key not in self.visited and key not in seen:
                    seen.add(key)
                    link["parent"] = root
                    fresh.append(link)
            logger.debug(f"root {root}: {len(found_links)} links, {len(fresh)} not visited")
            per_root.append(fresh)
        links = []
        longest_links = max((len(row) for row in per_root), default=0)
        for i in range(longest_links):
            for row in per_root:
                if i < len(row):
                    links.append(row[i])
        self.visited.update(seen)
        return links

    def evaluate_links(self, page_candidates, pdf_candidates):
        '''Collects candidates already graded in grade_sites / grade_pdfs (goals_found is counted there).'''
        goal_sites = ([page for page in page_candidates if page.score == 2] +
                      [pdf for pdf in pdf_candidates if pdf.score == 2])
        logger.info(f"goal sites: {len(goal_sites)} ({len(goal_sites) - sum(isinstance(g, Pdf_candidate) for g in goal_sites)} "
                    f"pages, {sum(isinstance(g, Pdf_candidate) for g in goal_sites)} pdfs)")
        for goal_site in goal_sites:
            logger.debug(f"goal: {goal_site.url} (depth {goal_site.depth})")
        return goal_sites


if __name__ == '__main__':
    from app import logging_config
    crawl = Crawl("https://stojantiesiems.ktu.edu/programmes/b/", beam = 10, max_depth= 6, max_pages= 600)
    crawl.run()
    page_candidates, pdf_candidates = load_candidates("stojantiesiems.ktu.edu")
    goal_sites = crawl.evaluate_links( page_candidates, pdf_candidates)
    # def to_json(c):
    #     d = asdict(c)
    #     d["vector"] = c.vector.tolist() if c.vector is not None else None
    #     return d

    # with open(os.path.join(SCRAPER_DIR, "goal_pages.json"), "w", encoding="utf-8") as f:
    #     json.dump([to_json(g) for g in goal_sites], f, ensure_ascii=False, indent=2,
    #               default=lambda o: o.item() if isinstance(o, np.generic) else str(o))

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


