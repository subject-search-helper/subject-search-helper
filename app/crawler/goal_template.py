import re
import sys
import json
import asyncio
from collections import Counter
import numpy as np
from dataclasses import dataclass, field
from typing import Union
from urllib.parse import urlparse, parse_qsl, urljoin
import lxml.html
from crawl4ai import (AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode,
                      JsonCssExtractionStrategy, LLMConfig)
from app.crawler.helpers import *
from transformers import BertTokenizer, BertModel, AutoTokenizer, AutoModel
from app.crawler.crawler import Page_candidate, Pdf_candidate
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

@dataclass
class dom_cluster:
    centroid: dict
    weights_sums: int
    all_links: set = field(default_factory=set)
    goal_links: set = field(default_factory=set)
    ancestor_links: set = field(default_factory=set)
    expanded: set = field(default_factory=set)
    goal_url_templates: set = field(default_factory=set)

    @property
    def goal_precision(self):
        return len(self.goal_links) / len(self.all_links) if self.all_links else 0.0

    @property
    def ancestor_precision(self):
        return len(self.ancestor_links) / len(self.expanded) if self.expanded else 0.0

    def goal_evidence(self, margin):
        return wilson_upper_bound(len(self.goal_links), len(self.all_links)) >= margin

    def ancestor_evidence(self, margin):
        return bool(self.expanded) and wilson_upper_bound(len(self.ancestor_links), len(self.expanded)) >= margin

    def keep_cluster(self, margin):
        return self.goal_evidence(margin) or self.ancestor_evidence(margin)



@dataclass
class dom_templates:
    clusters: list
    threshold: float = 0.75
    margin: float = 0.05

    def match_vector(self, dom_path):
        vector = path_vector(dom_path)
        closest_cluseter = max(self.clusters, key=lambda cluster: cosine(vector, cluster.centroid), default=None)
        similarity = cosine(vector, closest_cluseter.centroid) if closest_cluseter else 0.0
        if similarity > self.threshold:
            return closest_cluseter
        return None

    def match_goal_url(self, link):
        link_template = get_url_template(link)
        for cluster in self.clusters:
            if link_template in cluster.goal_url_templates:
                return True
        return False

    def is_parent(self, child_links, min_links=3):
        count = 0
        for child in child_links or []:
            if self.match_goal_url(child["href"]):
                count+=1
            else:
                for path in child.get("dom_paths") or []:
                    cluster = self.match_vector(path)
                    if cluster is not None and ((cluster.goal_links and cluster.goal_evidence(self.margin)) or
                            (cluster.ancestor_links and cluster.ancestor_evidence(self.margin))):
                        count+=1
                        break
        return count >= min_links

    def allow_link(self, link):
        dom_paths = (link.get("dom_paths") if isinstance(link, dict) else link.dom_paths) or []
        child_links = (link.get("child_links") if isinstance(link, dict)
                       else getattr(link, "child_links", None)) or []
        clusters = [cluster for cluster in (self.match_vector(path or []) for path in dom_paths)
                    if cluster is not None]
        if not clusters:
            return True
        if any(cluster.keep_cluster(self.margin) for cluster in clusters):
            return True
        return self.is_parent(child_links)

    def update_clusters(self, candidate):
        url = candidate.url
        goal = {url} if candidate.score == 2 else set()
        child_links = getattr(candidate, "child_links", None)
        expanded = {url} if child_links is not None else set()
        parent = {url} if self.is_parent(child_links) else set()
        create_clusters([candidate], goal, parent, expanded, clusters=self.clusters)



def create_templates(goal_sites, pages_by_url, heuristic = "dom_route", goal_only = False, candidates = None):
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

    elif heuristic == "dom_route":
        goal_links = set()
        ancestors = set()
        expanded = {candidate.url for candidate in candidates if getattr(candidate, "child_links", None) is not None}
        for goal_site in goal_sites:
            if goal_site.url in seen:
                continue
            seen.add(goal_site.url)
            goal_links.add(goal_site.url)
            page = goal_site
            for _ in range(goal_site.depth, 1, -1):
                page = pages_by_url.get(page.parent)
                if page is None or page.url in seen:
                    break
                seen.add(page.url)
                ancestors.add(page.url)
        clusters = create_clusters(candidates, goal_links, ancestors, expanded)
        templates = dom_templates(clusters)
        parents = {candidate.url for candidate in candidates
                   if templates.is_parent(getattr(candidate, "child_links", None))}
        for cluster in templates.clusters:
            cluster.ancestor_links |= cluster.all_links & parents
        return templates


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


def create_bigrams(path):
    tokens = list(path) + ["[END]"]
    bigrams = [tokens[i] + " / " + tokens[i + 1] for i in range(len(tokens) - 1)]
    return bigrams


def cosine(vector_a, vector_b):
    if len(vector_a) > len(vector_b):
        vector_a, vector_b = vector_b, vector_a
    return sum(weight * vector_b.get(bigram, 0.0) for bigram, weight in vector_a.items())

def unit(vector):
    sum_of_squares = 0
    for weight in vector.values():
        sum_of_squares += weight * weight
    length = np.sqrt(sum_of_squares)
    normalized = {}
    for bigram, weight in vector.items():
        normalized[bigram] = weight / length
    return normalized


def path_vector(path):
    return unit(Counter(create_bigrams(path)))


def wilson_upper_bound(goals, n, z = 1.645):
    if n == 0:
        return 1.0
    p = goals/n
    denominator = 1 + z**2/n
    centre_adjusted_probability = p + z*z / (2*n)
    adjusted_standard_deviation = np.sqrt((p*(1 - p) + z*z / (4*n)) / n)
    upper_bound = (centre_adjusted_probability + z*adjusted_standard_deviation) / denominator
    return upper_bound


def create_clusters(candidates, goal_links, ancestor_links, expanded, clusters=None):
    clusters = [] if clusters is None else clusters
    for candidate in sorted(candidates, key=lambda candidate: candidate.url):
        for path in candidate.dom_paths or []:
            vector = path_vector(path)
            closest_cluseter = max(clusters, key=lambda cluster: cosine(vector, cluster.centroid), default=None)
            similarity = cosine(vector, closest_cluseter.centroid) if closest_cluseter else 0.0
            if similarity >= 0.75:
                closest_cluseter.weights_sums.update(vector)
                closest_cluseter.centroid = unit(closest_cluseter.weights_sums)
            else:
                closest_cluseter = dom_cluster(centroid=vector, weights_sums=Counter(vector))
                clusters.append(closest_cluseter)
            closest_cluseter.all_links.add(candidate.url)
            if candidate.url in goal_links:
                closest_cluseter.goal_links.add(candidate.url)
                closest_cluseter.goal_url_templates.add(get_url_template(candidate.url))
            if candidate.url in ancestor_links:
                closest_cluseter.ancestor_links.add(candidate.url)
            if candidate.url in expanded:
                closest_cluseter.expanded.add(candidate.url)
    
    return clusters
