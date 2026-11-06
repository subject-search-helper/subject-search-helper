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
    tolerance: Optional[float] = None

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
            templates[0].vector = ref_vector
        else:
            # log_goal_sites(goal_sites)
            for goal_site in goal_sites:
                if (0, goal_site.url) in seen:
                    continue
                seen.add((0, goal_site.url))
                if getattr(goal_site, "vector", None) is not None:
                    templates[0].members.append(goal_site)
                page = goal_site
                for _ in range(goal_site.depth, 1, -1):
                    page = pages_by_url.get(page.parent)
                    height = goal_site.depth - page.depth if page else None
                    if page is None or (height, page.url) in seen:
                        break
                    seen.add((height, page.url))
                    templates[height].members.append(page)

        for depth, template in sorted(templates.items()):
            template.vector, template.tolerance = create_refrence_vector(template.members, depth=depth)
    return templates

def vector_preview(vector, n=5):
    if vector is None:
        return "brak wektora"
    head = ", ".join(f"{x:.4f}" for x in vector[:n])
    return f"[{head}, ...] dim={len(vector)} norm={np.linalg.norm(vector):.4f}"

def log_goal_sites(goal_sites):
    print(f"\n[goal_template] goal_sites: {len(goal_sites)}")
    for goal_site in goal_sites:
        kind = "pdf" if isinstance(goal_site, Pdf_candidate) else "page"
        # print(f"  {kind:<4} depth={goal_site.depth} {goal_site.url}\n"
        #       f"       vector: {vector_preview(getattr(goal_site, 'vector', None))}")

def create_refrence_vector(members, depth=None):
    vectors = np.stack([m.vector for m in members])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    mean = vectors.mean(axis=0)
    ref_vector = mean / np.linalg.norm(mean)
    # print(f"\n[goal_template] level {depth}: members={len(members)}, ref_vector: {vector_preview(ref_vector)}")
    tolerance = 0.1
    for member in members:
        distance = angle_between(member.vector, ref_vector)
        # print(f"  distance={distance:.4f} rad ({np.degrees(distance):.2f} deg) {member.url}")
        if distance > tolerance:
            tolerance = distance
    # print(f"  tolerance={tolerance:.4f} rad ({np.degrees(tolerance):.2f} deg)")
    return ref_vector, tolerance

def angle_between(v1, v2):
    return np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))