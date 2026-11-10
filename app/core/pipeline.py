'''Startin point of teh web search and grading'''
#uv run python -m app.core.pipeline
import os
import re
import json
import random
import asyncio
import numpy as np
from urllib.parse import urlparse, parse_qsl
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import Counter, defaultdict
from app.crawler.crawler import Crawl, SCRAPER_DIR
from app.crawler.helpers import host_of, normalize, url_key, is_pdf, now
from app.crawler.crawler_tests import build_corpus, export_labels
from app.scraper.generate_schema import link_extract_data
from app.embeddings.run_embeddings import run_embeddings, rerank

def pipeline(domains, save_crawl=True):
    for domain in domains:
        domain_handle(domain, save_crawl)


def domain_handle(og_link, save_crawl=True):
    if save_crawl:
        corpus, templates, crawl = build_corpus(og_link)
        if corpus.saved:
            export_labels(corpus.host, run=corpus.run_id)
        goal_pages = crawl.goal_pages
        pdfs = [pdf for pdf in crawl.all_pdfs if pdf.score == 2]
    else:
        crawl = Crawl(og_link, beam = 2, max_depth= 5, max_pages= 600)
        templates = crawl.run()
        goal_pages, pdfs = crawl.rerun(templates, max_pages=300)
    for page in goal_pages:
        link_extract_data(page)

    def to_json(c):
        d = asdict(c)
        if "vector" in d:
            d["vector"] = c.vector.tolist() if c.vector is not None else None
        return d
    
    goals = goal_pages + pdfs
    with open(os.path.join(SCRAPER_DIR, "goal_pages.json"), "w", encoding="utf-8") as f:
        json.dump([to_json(g) for g in goals], f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if isinstance(o, np.generic) else str(o))


if __name__ == '__main__':
    domain_handle("https://catalogue.hanze.nl/nl/Home/Search", save_crawl = True)