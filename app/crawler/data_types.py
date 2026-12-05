
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from numpy import ndarray
from app.crawler.helpers import wilson_lower_bound, wilson_upper_bound

@dataclass
class Page_candidate:
    url: str
    text: str
    depth: int
    parent: Optional[str] = None
    keyword_score: Optional[float] = 0.0
    cosine_similarity: Optional[float] = None
    vector: Optional[ndarray] = None
    rerank_score: Optional[float] = None
    heuristic_score: Optional[float] = None
    raw_md: Optional[str] = None
    score: Optional[float] = None
    dom_paths: Optional[list] = None
    key: Optional[str] = None
    child_links: Optional[list] = None
    title: Optional[str] = None
    time: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.vector, list):
            self.vector = np.asarray(self.vector, dtype=np.float32)

@dataclass
class Pdf_candidate:
    url: str
    pdf_path: str
    depth: int
    parent: Optional[str] = None
    university_url: Optional[str] = None
    score: Optional[float] = None
    key: Optional[str] = None
    dom_paths: Optional[list] = None
    raw_md: Optional[str] = None
    title: Optional[str] = None
    time: Optional[str] = None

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


