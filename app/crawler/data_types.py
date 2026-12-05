
from dataclasses import dataclass, field

import numpy as np
from numpy import ndarray

from app.crawler.helpers import wilson_lower_bound


@dataclass
class Page_candidate:
    url: str
    text: str
    depth: int
    parent: str | None = None
    keyword_score: float | None = 0.0
    cosine_similarity: float | None = None
    vector: ndarray | None = None
    rerank_score: float | None = None
    heuristic_score: float | None = None
    raw_md: str | None = None
    score: float | None = None
    dom_paths: list | None = None
    key: str | None = None
    child_links: list | None = None
    title: str | None = None
    time: str | None = None

    def __post_init__(self):
        if isinstance(self.vector, list):
            self.vector = np.asarray(self.vector, dtype=np.float32)

@dataclass
class Pdf_candidate:
    url: str
    pdf_path: str
    depth: int
    parent: str | None = None
    university_url: str | None = None
    score: float | None = None
    key: str | None = None
    dom_paths: list | None = None
    raw_md: str | None = None
    title: str | None = None
    time: str | None = None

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
        '''_summary_

        Returns:
            _type_: _description_
        '''        
        return len(self.goal_links) / len(self.all_links) if self.all_links else 0.0

    @property
    def ancestor_precision(self):
        '''_summary_

        Returns:
            _type_: _description_
        '''        
        return len(self.ancestor_links) / len(self.expanded) if self.expanded else 0.0

    @property
    def lower_bound(self) -> float:
        '''
            
        Returns:
            float: _description_
        '''
        goal_bound = wilson_lower_bound(len(self.goal_links), len(self.all_links))
        ancestor_bound = wilson_lower_bound(len(self.ancestor_links), len(self.expanded)) if self.expanded else 0.0
        return max(goal_bound, ancestor_bound)


