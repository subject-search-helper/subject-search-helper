import argparse
import logging
from datetime import datetime

from app.crawler.crawler import Crawl
from app.crawler.data_types import Page_candidate
from app.crawler.helpers import host_of, now
from app.crawler.page_analysis import Page_analysis
from app.crawler.utils import DOMAIN_CONFIGS
from app.offline.build_corpus import build_bfs_corpus

logger = logging.getLogger(__name__)


class Bfs_analysis(Page_analysis):
    '''
    Page_analysis inheritance class, used to ovewrite filtering options and perform 
    raw extraction of all pages.

    Args:
        Page_analysis (class): Page_analysis class
    '''    
    def filter(self, raw_candidates: list[Page_candidate]) -> list[Page_candidate]:
        return raw_candidates

    def grade(self, candidates: list[Page_candidate]) -> None:
        for candidate in candidates:
            candidate.heuristic_score = 0.0


class Bfs_crawl(Crawl):
    '''
    Crawl inheritance class, used to ovewrite crawl options to perform bfs - by 
    performing beam search without beam size limit.

    Args:
        Crawl (class): Crawl class
    '''    
    def __init__(self, og_link: str, max_depth: int = 2, max_pages: int = 10**9, corpus = None,
                 domain_config: str = "all", switch_language: bool = False):
        super().__init__(og_link, max_depth=max_depth, max_pages=max_pages, goals_needed=float("inf"),
                         corpus=corpus, domain_config=domain_config, switch_language=switch_language)
        self.analysis = Bfs_analysis(self.url_filter.keywords, self.url_filter.anty_keywords,
                                     corpus=corpus, og_link=og_link, domain_config=domain_config)

    def is_relevant(self, link: dict) -> bool:
        return self.switch_language or not self.url_filter.is_other_language(link['href'])

    def next_roots(self, candidates: list[Page_candidate], templates = None) -> list[str]:
        return [candidate.url for candidate in candidates]

    def run(self) -> str:
        logger.info(f"bfs start: {self.og_link} (max depth {self.max_depth}, max pages {self.max_pages})")
        self.fetch_root_links()
        self.stop_reason = self.explore()
        logger.info(f"bfs stop: {self.stop_reason} (levels: {self.depth}, pages: {self.pages_scraped}, "
                    f"pdfs: {len(self.all_pdfs)}, goals: {self.goals_found})")
        return self.stop_reason



if __name__ == '__main__':
    from app import logging_config
    parser = argparse.ArgumentParser()
    parser.add_argument("url", type = str)
    parser.add_argument("--max_depth", type = int, default = 2)
    parser.add_argument("--max_pages", type = int, default = 10**9)
    parser.add_argument("--run_id", type = str, default = None)
    parser.add_argument("--domain_config", choices = DOMAIN_CONFIGS, default = "all")
    parser.add_argument("--switch_language", action = "store_true")
    args = parser.parse_args()
    corpus, crawl = build_bfs_corpus(args.url, max_depth = args.max_depth, max_pages = args.max_pages,
                                     run_id = args.run_id, domain_config = args.domain_config,
                                     switch_language = args.switch_language)
    print(corpus.run_id)
