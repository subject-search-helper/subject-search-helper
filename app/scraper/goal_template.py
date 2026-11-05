import re
import sys
import json
import asyncio
from collections import deque
import numpy as np
from dataclasses import dataclass, field
from typing import Union
from urllib.parse import urlparse, parse_qsl, urljoin
import lxml.html
from crawl4ai import (AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode,
                      JsonCssExtractionStrategy, LLMConfig)
from app.scraper.helpers import host_of, normalize, canonical, strip_noise, is_pdf
from transformers import BertTokenizer, BertModel, AutoTokenizer, AutoModel
from app.scraper.scraper import Page_candidate, Pdf_candidate
from collections import defaultdict
from numpy import ndarray
from typing import Optional

@dataclass
class level_template:
    members: list = field(default_factory=list)
    vector: Optional[ndarray] = None

@dataclass 
class member:
    page: Union[Page_candidate, Pdf_candidate]
    type: str
    vector: ndarray

def create_templates(goal_sites, pages_by_url, heuristic = "embedding", goal_only = False):
    templates = defaultdict(level_template)
    seen = set()
    if heuristic == "embedding":
        if goal_only:
            ref_vector = create_refrence_vector(goal_sites)
        else:
            for goal_site in goal_sites:
                if goal_site.url in seen:
                    continue
                seen.add(goal_site.url)
                templates[goal_site.depth].members.append(goal_site)
                page = goal_site
                for _ in range(goal_site.depth, 1, -1):
                    page = pages_by_url.get(page.parent)
                    if page is None or page.url in seen:
                        break
                    seen.add(page.url)
                    templates[page.depth].members.append(page)

        for template in templates.values():
            template.vector = create_refrence_vector(template.members)
    return templates

def create_refrence_vector(members):
    vectors = np.stack([m.vector for m in members])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)
