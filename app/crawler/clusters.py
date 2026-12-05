import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from app.crawler.utils import THRESHOLD, MARGIN
import numpy as np
from numpy import ndarray

from app.crawler.helpers import *

logger = logging.getLogger(__name__)


@dataclass
class level_template:
    members: list = field(default_factory=list)
    vector: ndarray | None = None
    tolerance: float | None = None


@dataclass
class Dom_cluster:
    centroid: dict
    weights_sums: int
    all_links: set = field(default_factory=set)
    goal_links: set = field(default_factory=set)
    ancestor_links: set = field(default_factory=set)
    expanded: set = field(default_factory=set)
    goal_url_templates: set = field(default_factory=set)
    waiting_paths: list = field(default_factory=list)

    @property
    def goal_precision(self) -> float:
        '''
        Ratio of goals to all links in cluster (already graded).

        Returns:
            float: goals/all links
        '''        
        return len(self.goal_links) / len(self.all_links) if self.all_links else 0.0

    @property
    def ancestor_precision(self) -> float:
        '''
        Ratio of goals to all links in cluster (expanded, to know wheather it has goal children).

        Returns:
            float: ancestrors/all expanded
        '''        
        return len(self.ancestor_links) / len(self.expanded) if self.expanded else 0.0

    @property
    def lower_bound(self) -> float:
        '''
        Func used to determine order of expanding clusers, used by gbfs in rerun.
        Returns:
            float: Maximum from lower wilson bound of goals and ancestor.
        '''
        goal_bound = wilson_lower_bound(len(self.goal_links), len(self.all_links))
        ancestor_bound = wilson_lower_bound(len(self.ancestor_links), len(self.expanded)) if self.expanded else 0.0
        return max(goal_bound, ancestor_bound)

    def goal_evidence(self, margin) -> bool:
        '''
        Determines wheater cluster is still valid for expanding, regarding goals.
        Args:
            margin (float): Minimum value of Wilson upper bound to keep the cluster valid.

        Returns:
            bool : True, if Wilson upper bound is higher than margin.
        '''        
        return wilson_upper_bound(len(self.goal_links), len(self.all_links)) >= margin


    def ancestor_evidence(self, margin) -> bool:
        '''
        Determines wheater cluster is still valid for expanding, regarding ancestors.

        Args:
            margin (float): Minimum value of Wilson upper bound to keep the cluster valid.

        Returns:
            bool : True, if Wilson upper bound is higher than margin.
        '''
        return bool(self.expanded) and wilson_upper_bound(len(self.ancestor_links), len(self.expanded)) >= margin


@dataclass
class dom_templates:
    clusters: list
    threshold: float
    margin: float
    parent_of: dict= field(default_factory=dict)
    analysed_paths: set = field(default_factory=set)
    waiting_paths: list = field(default_factory = list)
    plot: object | None = None

    def next_download_path(self) -> None | str:
        '''
        Leading function of gbfs algorith, chooses the next node (link) to be expanded.

        Returns:
            None | str: Oldest link in highest ranking cluster, if all clusters rank is 0.0 then oldest link of all.
            None if all links in queue are already expanded
        '''        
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
        """
        Adds all fetched link dom paths to matching clusters, if no cluster is matched creates 
        new cluster. Adds link to global waiting queue.
        Args:
          link (dict): {"href": str, "title": str | None, "depth": int, "dom_paths": list[list[str]], "parent": str}
        """
        self.waiting_paths.append(link)
        for path in link.get("dom_paths") or [[]]:
            cluster = self.match_vector(path or [])
            if cluster is None:
                vector = path_vector(path or [])
                cluster = Dom_cluster(centroid=vector, weights_sums=Counter(vector))
                self.clusters.append(cluster)
            if all(link is not other for other in cluster.waiting_paths):
                cluster.waiting_paths.append(link)

    def match_vector(self, dom_path) -> Dom_cluster | None:
        '''
        Matches vector to its closest cluster, if 

        Args:
            dom_path (_type_): _description_

        Returns:
            Dom_cluster | None: _description_
        '''        '''
        Returns vector's cluster or nothing.

        Args:
            dom_path (list[list[str]]): Dom path of link.

        Returns:
            Dom_cluster | None: Closest cluster when the cosine similarity is greater than the threshold,
            None otherwise.
        '''
        vector = path_vector(dom_path)
        closest_cluseter = max(self.clusters, key=lambda cluster: cosine(vector, cluster.centroid), default=None)
        similarity = cosine(vector, closest_cluseter.centroid) if closest_cluseter else 0.0
        if similarity >= self.threshold:
            return closest_cluseter
        return None


    def allow_candidate_expand(self, candidate_page):
        """Checks if candidate is valid for adding to expanding queue, by its dom path's cluster.

        Args:
          candidate_page: 

        Returns: 

        """
        if self.allow_link_download(candidate_page.dom_paths):
            logger.debug(f"expand (dom cluster has evidence): {candidate_page.url}")
            return True
        for cluster in self.clusters:
            if candidate_page.url in cluster.all_links and not bool(cluster.expanded):
                logger.debug(f"expand (cluster never expanded): {candidate_page.url}")
                return True
        # if self.is_parent(candidate_page.child_links):
        #     logger.debug(f"expand (children match goals/ancestors): {candidate_page.url}")
        #     return True
        logger.debug(f"not dexpanded: {candidate_page.url}")
        return False

    def allow_link_download(self, dom_paths):
        """Checks if link does not lie in dead-end cluster before downloading its page contents.

        Args:
          dom_paths: 

        Returns:

        """
        clusters = [cluster for cluster in (self.match_vector(path or []) for path in dom_paths or [])
                    if cluster is not None]
        if not clusters:
            return True
        if any((cluster.goal_evidence(self.margin) or cluster.ancestor_evidence(self.margin)) for cluster in clusters):
            return True
        return False

    def update_clusters(self, candidate):
        """Updates clusters after each page download, to let cralwer learn also in the rerun.

        Args:
          candidate: 

        Returns:

        """
        url = candidate.url
        self.parent_of[url] = candidate.parent

        if candidate.score == 2:
            goal = {url}
            self.mark_ancestors(url)     
        else:
            goal = set()

        create_clusters([candidate], goal, set(), clusters=self.clusters, plot=self.plot, threshold= self.threshold)


    def mark_ancestors(self, url):
        """Marks every page of the crawl path above the link as an expanded ancestor.

        Args:
          url: 

        Returns:

        """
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


def create_templates(goal_sites, heuristic = "dom_route", candidates = None, pages_by_url = None,
                     threshold = THRESHOLD, margin = MARGIN):
    '''
    Before crawler rerun templates are created to lead its way - making vectors using either its embedding
    (like in first run), or dom routes of links, marking goals and ancestors.

    Args:
        goal_sites (list): Goal pages and pdfs found in the first run.
        heuristic (str, optional): "dom_route" or "embedding". Defaults to "dom_route".
        candidates (list, optional): Dom route only, all pages and pdfs of the first run. Defaults to None.
        pages_by_url (dict, optional): Embedding only, {url: Page_candidate} to walk goal ancestors. Defaults to None.

    Returns:
        dom_templates | defaultdict[int, level_template]: Dom clusters, or embedding template per height above goal.
    '''
    if heuristic == "embedding":
        templates = defaultdict(level_template)
        seen = set()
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
        logger.info("embedding templates: " + ", ".join(
            f"height {height}: {len(template.members)} members, tolerance {template.tolerance:.3f}"
            for height, template in sorted(templates.items())))
        return templates

    if heuristic != "dom_route":
        raise ValueError(f"unknown heuristic {heuristic!r}, expected 'dom_route' or 'embedding'")

    expanded = {candidate.parent for candidate in candidates}
    goal_links = {link.url for link in goal_sites}
    from app.crawler.cluster_plot import Cluster_plot
    plot = Cluster_plot()
    clusters = create_clusters(candidates, goal_links, expanded, plot=plot, threshold= threshold)
    templates = dom_templates(clusters, parent_of={candidate.url: candidate.parent for candidate in candidates},
                                plot=plot, threshold= threshold, margin = margin)
    for link in goal_links:
        templates.mark_ancestors(link)
    return templates


def create_refrence_vector(members, depth=None):
    '''
    Create vector for embedding branch of rerun from each level of the page graph.
    Unused in current solution.
    Args:
        members (list): Pages of one height above goal, each with a unit vector.
        depth (int, optional): Height of the level, only for logging. Defaults to None.

    Returns:
        tuple[ndarray, float]: Normalized mean vector and tolerance (largest member angle to it, at least 0.1 rad).
    '''
    vectors = np.stack([m.vector for m in members])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    mean = vectors.mean(axis=0)
    ref_vector = mean / np.linalg.norm(mean)
    tolerance = 0.1
    for member in members:
        distance = angle_between(member.vector, ref_vector)
        logger.debug(f"level {depth}: distance {distance:.4f} rad ({np.degrees(distance):.2f} deg) {member.url}")
        tolerance = max(tolerance, distance)
    logger.debug(f"level {depth}: {len(members)} members, tolerance {tolerance:.4f} rad ({np.degrees(tolerance):.2f} deg)")
    return ref_vector, tolerance


def angle_between(v1, v2):
    '''
    Returns 

    Args:
        v1 (_type_): _description_
        v2 (_type_): _description_

    Returns:
        _type_: _description_
    '''
    return np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))


def create_bigrams(path):
    '''
    _summary_

    Args:
        path (_type_): _description_

    Returns:
        _type_: _description_
    '''
    tokens = list(path) + ["[END]"]
    bigrams = [tokens[i] + " / " + tokens[i + 1] for i in range(len(tokens) - 1)]
    return bigrams


def cosine(vector_a, vector_b) -> float:
    """Returns cosine similarity of two vectors

    Args:
      vector_a: 
      vector_b: 

    Returns:

    """
    if len(vector_a) > len(vector_b):
        vector_a, vector_b = vector_b, vector_a
    return sum(weight * vector_b.get(bigram, 0.0) for bigram, weight in vector_a.items())

def unit(vector) -> dict:
    """Returns normalized vector

    Args:
      vector: 

    Returns:

    """
    sum_of_squares = 0
    for weight in vector.values():
        sum_of_squares += weight * weight
    length = np.sqrt(sum_of_squares)
    normalized = {}
    for bigram, weight in vector.items():
        normalized[bigram] = weight / length
    return normalized


def path_vector(path):
    """Creates normalized path vector of {bigram: weight}

    Args:
      path: 

    Returns:

    """
    return unit(Counter(create_bigrams(path)))



def create_clusters(candidates, goal_links, expanded, clusters=None, plot=None, threshold = THRESHOLD) -> list[Dom_cluster]:
    """Creates clusters or adds vector to their cluster based on link's dom paths, keeps
    links, ancestor links and goal_url templates.

    Args:
      candidates: 
      goal_links: 
      expanded: 
      clusters: (Default value = None)
      plot: (Default value = None)

    Returns:

    """
    clusters = [] if clusters is None else clusters
    for candidate in sorted(candidates, key=lambda candidate: candidate.url):
        for path in candidate.dom_paths or []:
            vector = path_vector(path)
            closest_cluseter = max(clusters, key=lambda cluster: cosine(vector, cluster.centroid), default=None)
            similarity = cosine(vector, closest_cluseter.centroid) if closest_cluseter else 0.0
            if similarity >= threshold:
                closest_cluseter.weights_sums.update(vector)
                closest_cluseter.centroid = unit(closest_cluseter.weights_sums)
            else:
                closest_cluseter = Dom_cluster(centroid=vector, weights_sums=Counter(vector))
                clusters.append(closest_cluseter)
                logger.debug(f"new dom cluster #{len(clusters) - 1} (best similarity {similarity:.3f}) "
                             f"from {candidate.url}")
            closest_cluseter.all_links.add(candidate.url)
            if candidate.url in goal_links:
                closest_cluseter.goal_links.add(candidate.url)
            if candidate.url in expanded:
                closest_cluseter.expanded.add(candidate.url)
            if plot is not None:
                plot.add(vector, closest_cluseter, candidate.url)
    return clusters
