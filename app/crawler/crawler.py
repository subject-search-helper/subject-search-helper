import asyncio
import json
import logging

# from crawl4ai.content_filter_strategy import PruningContentFilterLXML
import os
import re
from dataclasses import replace
from urllib.parse import urlparse

import httpx
from app.crawler.utils import *
from app.crawler.handle_js import *
from app.crawler.helpers import *
from app.crawler.pdf_handle import Pdf_download
from app.pdf_extractor import PageChecker, PageContent, PDFChecker
from app.pdf_extractor.utils import pdf_to_markdown
from app.crawler.data_types import Page_candidate, Pdf_candidate
from app.crawler.page_analysis import Page_analysis
from app.crawler.url_filter import Url_filter
from app.paths import CORPUS_DIR, KEYWORDS_DIR

logger = logging.getLogger(__name__)



def load_candidates(host: str):
    host_dir = os.path.join(CORPUS_DIR, host)
    pdf_candidates = [Pdf_candidate(**entry) for entry in read_jsonl(os.path.join(host_dir, "pdfs.jsonl"))]
    page_candidates = [Page_candidate(**entry) for entry in read_jsonl(os.path.join(host_dir, "links_clean.jsonl"))]
    return page_candidates, pdf_candidates


class Crawl:
    def __init__(self, og_link, beam=5, max_depth=5, max_pages=500, goals_needed = 20, corpus=None,
                 domain_config="all", switch_language = False, threshold = THRESHOLD, margin = MARGIN):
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
        self.threshold = threshold
        self.margin = margin
        logger.info(f"crawl init: {og_link} (beam {beam}, max depth {max_depth}, max pages {max_pages}, "
                    f"goals needed {goals_needed}, domain config {domain_config}, switch language {switch_language})")

    def run(self, heuristic="dom_route"):
        '''
        _summary_

        Args:
            heuristic (str, optional): _description_. Defaults to "dom_route".

        Returns:
            _type_: _description_
        '''
        logger.info(f"first run start: {self.og_link}")
        self.stop_reason = self.explore()
        return self.finish(heuristic)

    def explore(self, templates=None):
        '''
        _summary_

        Args:
            templates (_type_, optional): _description_. Defaults to None.

        Returns:
            _type_: _description_
        '''        
        from app.crawler.clusters import dom_templates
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
                    if self.is_relevant(link) and not link['href'].endswith(DIFF_DATA_TYPES):
                        (pdf_links if is_pdf(link['href'], client) else page_links).append(link)
                    else:
                        logger.debug(f"anty keyword rejected/diff type: {link['href']}")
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
                    candidates = self.analysis.analyse(new_links, self.grade_site, templates=dom, rank= rank)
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
        '''
        _summary_

        Returns:
            _type_: _description_
        '''        
        return self.goals_found >= self.goals_needed

    def finish(self, heuristic="dom_route"):
        '''
        _summary_

        Args:
            heuristic (str, optional): Templates for rerun, "dom_route" or "embedding". Defaults to "dom_route".

        Returns:
            _type_: _description_
        '''        
        reason = self.stop_reason
        self.all_candidates.sort(key=Page_analysis.rank_key, reverse=True)
        self.analysis.save(self.all_candidates, directory= os.path.join(CORPUS_DIR, host_of(self.og_link)))
        self.analysis.save(self.all_pdfs, "pdfs.jsonl", directory= os.path.join(CORPUS_DIR, host_of(self.og_link)))
        logger.info(f"first run stop: {reason} (levels: {self.depth}, pages: {self.pages_scraped}, "
                    f"candidates: {len(self.all_candidates)}, pdfs: {len(self.all_pdfs)}, goals: {self.goals_found}, "
                    f"root fetches: {self.root_fetches})")
        from app.crawler.clusters import create_templates
        goal_sites = self.evaluate_links(self.all_candidates, self.all_pdfs)
        pages_by_url = {page.url: page for page in self.all_candidates}
        templates = create_templates(goal_sites, heuristic=heuristic, candidates= self.all_candidates + self.all_pdfs,
                                     pages_by_url=pages_by_url, threshold = self.threshold, margin = self.margin)
        return templates

    def rerun(self, templates, max_pages=15000):
        '''
        _summary_

        Args:
            templates (_type_): _description_
            max_pages (int, optional): _description_. Defaults to 15000.

        Returns:
            _type_: _description_
        '''        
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
        from app.crawler.clusters import dom_templates
        if isinstance(templates, dom_templates):
            self.stop_reason = self.gbfs(templates)
        else:
            self.stop_reason = self.explore(templates)

        logger.info(f"rerun stop: {self.stop_reason} (levels: {self.depth}, pages: {self.pages_scraped}, "
                    f"goals: {self.goals_found}, root fetches: {self.root_fetches})")
        logger.info(f"rerun rejected {self.rejected}/{self.possible} links "
                    f"({100 * self.rejected / max(1, self.possible):.0f}%)")
        goal_pdfs = [pdf for pdf in self.all_pdfs if pdf.score == 2]
        logger.info(f"rerun goals: {len(self.goal_pages)} pages, {len(goal_pdfs)} pdfs")
        return self.goal_pages, goal_pdfs


    def gbfs(self, templates):
        '''
        _summary_

        Args:
            templates (_type_): _description_

        Returns:
            _type_: _description_
        '''
        self.queue_children(templates, self.og_link, self.links_of(self.og_link), 1)

        with httpx.Client(follow_redirects=True, timeout=6, verify=False) as client:
            downloader = Pdf_download(self.og_link)
            while True:
                link = templates.next_download_path()
                if link is None:
                    logger.info("frontier empty, stopping")
                    return "frontier empty"
                if not templates.allow_link_download(link.get("dom_paths")): 
                    self.rejected += 1
                    continue
                page = None
                key = url_key(link["href"])
                if key in self.page_cache:
                    cached = self.reuse_cached([self.page_cache[key]], [link])
                    templates.update_clusters(cached[0])
                    self.pages_scraped += len(cached)
                    logger.info(f"cached page, {self.pages_scraped}/{self.max_pages} pages scraped")
                    page = cached[0]
                elif is_pdf(link["href"], client):
                    pdfs = asyncio.run(downloader.run([link], self.grade_pdf, templates))
                    self.all_pdfs.extend(pdfs)
                    self.pages_scraped += len(pdfs)
                    logger.info(f"downloaded pdf, {self.pages_scraped}/{self.max_pages} pages scraped")
                    page = pdfs[0] if pdfs else None
                else:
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

      
    def queue_children(self, templates, parent_url, links, depth):
        '''
        _summary_

        Args:
            templates (_type_): _description_
            parent_url (_type_): _description_
            links (_type_): _description_
            depth (_type_): _description_
        '''        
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
        '''
        _summary_

        Args:
            link (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        if not self.switch_language and self.url_filter.is_other_language(link['href']):
            logger.debug(f"other language rejected: {link['href']}")
            return False
        text = f"{link['href']} {link.get('text') or ''} {link.get('title') or ''}".lower()
        return not any(keyword in text for keyword in self.url_filter.anty_keywords)


    def grade_pdf(self, pdf):
        '''
        _summary_

        Args:
            pdf (_type_): _description_

        Returns:
            _type_: _description_
        '''        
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


    def grade_site(self, site):
        '''
        _summary_

        Args:
            site (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        page = PageContent.from_markdown(site.raw_md or site.text, url=site.url)
        site.score = 2 if self.page_checker.check_page(page) else 0
        if site.score == 2:
            # self.goal_pages.append(site)
            self.goals_found += 1
            logger.info(f"goal page #{self.goals_found} (depth {site.depth}): {site.url}")
        return self.is_goal_satified()

    def reuse_cached(self, cached, page_links):
        '''
        _summary_

        Args:
            cached (_type_): _description_
            page_links (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        links_by_key = {url_key(link['href']): link for link in page_links}
        reused = []
        for page in cached:
            link = links_by_key[url_key(page.url)]
            site = replace(page, depth=link['depth'], parent=link.get('parent'), dom_paths=link.get('dom_paths'), time = now())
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
        '''
        _summary_

        Args:
            candidates (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        roots, texts = [], set()
        for candidate in candidates:
            if candidate.text not in texts:
                texts.add(candidate.text)
                roots.append(candidate.url)
            if len(roots) == self.beam:
                break
        logger.info(f"chosen roots ({len(roots)}/{self.beam}): {roots}")
        return roots

    def next_roots(self, candidates, templates):
        '''
        _summary_

        Args:
            candidates (_type_): _description_
            templates (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        from app.crawler.clusters import dom_templates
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
        '''
        _summary_

        Args:
            candidates (_type_): _description_
            templates (_type_): _description_
            margin (float, optional): _description_. Defaults to 0.05.

        Returns:
            _type_: _description_
        '''        
        from app.crawler.clusters import angle_between
        valid = []
        for candidate in candidates:
            heights = [height for height, template in templates.items()
                       if height > 0 and angle_between(candidate.vector, template.vector) <= template.tolerance + margin]
            if heights and candidate.depth + min(heights) <= self.max_depth:
                valid.append(candidate)
        return valid


    def links_of(self, root):
        '''
        _summary_

        Args:
            root (_type_): _description_

        Returns:
            _type_: _description_
        '''        
        key = url_key(root)
        if key not in self.child_links:
            self.root_fetches += 1
            logger.debug(f"root not downloaded before, fetching: {root}")
            self.child_links[key] = asyncio.run(self.analysis.fetch_links(root, self.depth))
            if root == self.og_link:
                self.url_filter.set_site_language(self.analysis.root_html)
        return [dict(link, depth=self.depth + 1) for link in self.child_links[key]]

    def expand(self, roots):
        '''
        _summary_

        Args:
            roots (_type_): _description_

        Returns:
            _type_: _description_
        '''        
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
        '''
        _summary_

        Args:
            page_candidates (_type_): _description_
            pdf_candidates (_type_): _description_

        Returns:
            _type_: _description_
        '''
        goal_sites = ([page for page in page_candidates if page.score == 2] +
                      [pdf for pdf in pdf_candidates if pdf.score == 2])
        logger.info(f"goal sites: {len(goal_sites)} ({len(goal_sites) - sum(isinstance(g, Pdf_candidate) for g in goal_sites)} "
                    f"pages, {sum(isinstance(g, Pdf_candidate) for g in goal_sites)} pdfs)")
        for goal_site in goal_sites:
            logger.debug(f"goal: {goal_site.url} (depth {goal_site.depth})")
        return goal_sites


if __name__ == '__main__':
    crawl = Crawl("https://stojantiesiems.ktu.edu/programmes/b/", beam = 10, max_depth= 6, max_pages= 600)
    crawl.run()
    page_candidates, pdf_candidates = load_candidates("stojantiesiems.ktu.edu")
    goal_sites = crawl.evaluate_links( page_candidates, pdf_candidates)

