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
import logging

logger = logging.getLogger(__name__)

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
    waiting_paths: list = field(default_factory=list)

    @property
    def goal_precision(self):
        return len(self.goal_links) / len(self.all_links) if self.all_links else 0.0

    @property
    def ancestor_precision(self):
        return len(self.ancestor_links) / len(self.expanded) if self.expanded else 0.0

    @property
    def lower_bound(self):
        goal_bound = wilson_lower_bound(len(self.goal_links), len(self.all_links))
        ancestor_bound = wilson_lower_bound(len(self.ancestor_links), len(self.expanded)) if self.expanded else 0.0
        return max(goal_bound, ancestor_bound)

    def goal_evidence(self, margin):
        '''Checks if cluster has wilson possibility of having goals'''
        return wilson_upper_bound(len(self.goal_links), len(self.all_links)) >= margin

    def ancestor_evidence(self, margin):
        '''Checks if cluster has wilson possibility of having ancestors'''
        return bool(self.expanded) and wilson_upper_bound(len(self.ancestor_links), len(self.expanded)) >= margin

    # def keep_cluster(self, margin):
    #     return self.goal_evidence(margin) or self.ancestor_evidence(margin)



@dataclass
class dom_templates:
    clusters: list
    threshold: float = 0.75
    margin: float = 0.2
    parent_of: dict= field(default_factory=dict)
    analysed_paths: set = field(default_factory=set)
    waiting_paths: list = field(default_factory = list)
    plot: Optional[object] = None

    def next_download_path(self):
        while True:
            best = max((cluster for cluster in self.clusters if cluster.waiting_paths),
                    key=lambda cluster: cluster.lower_bound, default=None)
            if best is None:
                return None
            queue = best.waiting_paths if best.lower_bound > 0.0 else self.waiting_paths
            if not queue:
                return None
            link = queue.pop(0)
            key = url_key(link["href"])
            if key not in self.analysed_paths:
                self.analysed_paths.add(key)
                return link

    def queue_link(self, link):
        self.waiting_paths.append(link)
        for path in link.get("dom_paths") or [[]]:
            cluster = self.match_vector(path or [])
            if cluster is None:
                vector = path_vector(path or [])
                cluster = dom_cluster(centroid=vector, weights_sums=Counter(vector))
                self.clusters.append(cluster)
            if all(link is not other for other in cluster.waiting_paths):
                cluster.waiting_paths.append(link)

    def match_vector(self, dom_path):
        '''Returns vector's cluster or nothing.'''
        vector = path_vector(dom_path)
        closest_cluseter = max(self.clusters, key=lambda cluster: cosine(vector, cluster.centroid), default=None)
        similarity = cosine(vector, closest_cluseter.centroid) if closest_cluseter else 0.0
        if similarity > self.threshold:
            return closest_cluseter
        return None

    def match_goal_url(self, link):
        '''Returns true if link matches template created from goal url strings.'''
        link_template = get_url_template(link)
        for cluster in self.clusters:
            if link_template in cluster.goal_url_templates:
                return True
        return False

    def is_parent(self, child_links, min_links=3):
        '''Checks if at least three of link's children
        match goals/ancestrs either by dom paths or url template.'''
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

    def allow_candidate_expand(self, candidate_page):
        '''Checks if candidate is valid for adding to expanding queue, by its dom path's cluster
        and optionally its children dom/url.'''
        if self.allow_link_download(candidate_page.dom_paths):
            logger.debug(f"expand (dom cluster has evidence): {candidate_page.url}")
            return True
        for cluster in self.clusters:
            if candidate_page.url in cluster.all_links and not bool(cluster.expanded):
                logger.debug(f"expand (cluster never expanded): {candidate_page.url}")
                return True
        if self.is_parent(candidate_page.child_links):
            logger.debug(f"expand (children match goals/ancestors): {candidate_page.url}")
            return True
        logger.debug(f"not dexpanded: {candidate_page.url}")
        return False

    def allow_link_download(self, dom_paths):
        '''Checks if link does not lie in dead-end cluster before downloading its page contents.'''
        clusters = [cluster for cluster in (self.match_vector(path or []) for path in dom_paths or [])
                    if cluster is not None]
        if not clusters:
            return True
        if any((cluster.goal_evidence(self.margin) or cluster.ancestor_evidence(self.margin)) for cluster in clusters):
            return True
        return False

    def update_clusters(self, candidate):
        '''Updates clusters after each page download, to let cralwer learn also in the rerun.'''
        url = candidate.url
        self.parent_of[url] = candidate.parent

        if candidate.score == 2:
            goal = {url}
            self.mark_ancestors(url)     
        else:
            goal = set()

        # child_links = getattr(candidate, "child_links", None)
        # expanded = {url} if child_links is not None else set()
        # parent = {url} if self.is_parent(child_links) else set()
        create_clusters([candidate], goal, set(), clusters=self.clusters, plot=self.plot)


    def mark_ancestors(self, url):
        '''Marks every page of the crawl path above the link as an expanded ancestor.'''
        parent = self.parent_of.get(url)
        chain = []
        while parent is not None:
            chain.append(parent)
            for cluster in self.clusters:
                if parent in cluster.all_links:
                    cluster.ancestor_links.add(parent)
                    cluster.expanded.add(parent)
            parent = self.parent_of.get(parent)
        logger.debug(f"goal {url}: {len(chain)} ancestors marked {chain}")




def create_templates(goal_sites, heuristic = "dom_route", goal_only = False, candidates = None, pages_by_url = None,
                     live_plot = False):
    '''Before crawler rerun templates are created to lead its way - making vectors using either its embedding (like in first run),
    or dom routes of links, marking goals and ancestors'''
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
        logger.info(f"embedding templates: " + ", ".join(
            f"height {height}: {len(template.members)} members, tolerance {template.tolerance:.3f}"
            for height, template in sorted(templates.items())))
        return templates

    elif heuristic == "dom_route":
        expanded = {candidate.parent for candidate in candidates}
        # for goal_site in goal_sites:
        #     # if goal_site.url in seen:
        #     #     continue
        #     # seen.add(goal_site.url)
        #     goal_links.add(goal_site.url)
        #     page = goal_site
        #     for _ in range(goal_site.depth, 1, -1):
        #         page = pages_by_url.get(page.parent)
        #         if page is None:
        #             break
        #         # seen.add(page.url)
        #         ancestors.add(page.url)
        goal_links = {link.url for link in goal_sites}
        from app.crawler.cluster_plot import ClusterPlot
        plot = ClusterPlot(live=live_plot)      # always collects points, so it can be saved even without a window
        clusters = create_clusters(candidates, goal_links, expanded, plot=plot)
        templates = dom_templates(clusters, parent_of={candidate.url: candidate.parent for candidate in candidates},
                                  plot=plot)
        for link in goal_links:
            templates.mark_ancestors(link)
        plot.refresh(clusters, force=True)      # ancestors were marked after the last draw
        return templates


def create_refrence_vector(members, depth=None):
    '''Create vector for embedding branch of rerun from each level of the page graph.'''
    vectors = np.stack([m.vector for m in members])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    mean = vectors.mean(axis=0)
    ref_vector = mean / np.linalg.norm(mean)
    tolerance = 0.1
    for member in members:
        distance = angle_between(member.vector, ref_vector)
        logger.debug(f"level {depth}: distance {distance:.4f} rad ({np.degrees(distance):.2f} deg) {member.url}")
        if distance > tolerance:
            tolerance = distance
    logger.debug(f"level {depth}: {len(members)} members, tolerance {tolerance:.4f} rad ({np.degrees(tolerance):.2f} deg)")
    return ref_vector, tolerance

def angle_between(v1, v2):
    '''Returns arccos of two vectors'''
    return np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))


def create_bigrams(path):
    '''Creates couples of tokens of links tokens created from Xpath, so that information about order of tokens is contained.'''
    tokens = list(path) + ["[END]"]
    bigrams = [tokens[i] + " / " + tokens[i + 1] for i in range(len(tokens) - 1)]
    return bigrams


def cosine(vector_a, vector_b):
    '''Returns cosine similarity of two vectors'''
    if len(vector_a) > len(vector_b):
        vector_a, vector_b = vector_b, vector_a
    return sum(weight * vector_b.get(bigram, 0.0) for bigram, weight in vector_a.items())

def unit(vector):
    '''Returns normalized vector'''
    sum_of_squares = 0
    for weight in vector.values():
        sum_of_squares += weight * weight
    length = np.sqrt(sum_of_squares)
    normalized = {}
    for bigram, weight in vector.items():
        normalized[bigram] = weight / length
    return normalized


def path_vector(path):
    '''Creates normalized path vector of {bigram: weight}'''
    return unit(Counter(create_bigrams(path)))


def wilson_upper_bound(goals, n, z = 1.645):
    '''Counts one sided wilson upper bound to be 95% sure next link in dead-end cluster 
    does not lead to a goal'''
    if n == 0:
        return 1.0
    p = goals/n
    denominator = 1 + z**2/n
    centre_adjusted_probability = p + z*z / (2*n)
    adjusted_standard_deviation = np.sqrt((p*(1 - p) + z*z / (4*n)) / n)
    upper_bound = (centre_adjusted_probability + z*adjusted_standard_deviation) / denominator
    return upper_bound

def wilson_lower_bound(goals, n, z = 1.645):
    '''Counts one sided wilson lower bound to be 95% sure next link in dead-end cluster 
    does not lead to a goal'''
    if n == 0:
        return 0.0
    p = goals/n
    denominator = 1 + z**2/n
    centre_adjusted_probability = p + z*z / (2*n)
    adjusted_standard_deviation = np.sqrt((p*(1 - p) + z*z / (4*n)) / n)
    lower_bound = max(0.0, (centre_adjusted_probability - z*adjusted_standard_deviation) / denominator)
    return lower_bound


def create_clusters(candidates, goal_links, expanded, clusters=None, plot=None):
    '''Creates clusters or adds vector to their cluster based on link's dom paths, keeps
    links, ancestor links and goal_url templates.'''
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
                logger.debug(f"new dom cluster #{len(clusters) - 1} (best similarity {similarity:.3f}) "
                             f"from {candidate.url}")
            closest_cluseter.all_links.add(candidate.url)
            if candidate.url in goal_links:
                closest_cluseter.goal_links.add(candidate.url)
                closest_cluseter.goal_url_templates.add(get_url_template(candidate.url))
            if candidate.url in expanded:
                closest_cluseter.expanded.add(candidate.url)
            if plot is not None:
                plot.add(vector, closest_cluseter, clusters, candidate.url)
    return clusters
