'''Startin point of teh web search and grading'''
#uv run python -m app.core.pipeline
import os
import re
import json
import random
import asyncio
from urllib.parse import urlparse, parse_qsl
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import Counter, defaultdict
from app.scraper.scraper import Crawl, Page_analysis, Page_candidate, Link_extract, Url_filter
from app.scraper.helpers import host_of, normalize, url_key, is_pdf, now
from app.embeddings.run_embeddings import run_embeddings, rerank

def pipeline(domains):
    for domain in domains:
        domain_handle(domain)


def domain_handle(domain):
    crawl = Crawl("https://ects.pg.edu.pl/pl/", beam = 10, max_depth= 5, max_pages= 600)
    # recrawl = recrawl(templates)
    candidates = crawl.run()

    