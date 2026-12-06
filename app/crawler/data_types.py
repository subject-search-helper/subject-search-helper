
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
    dom_paths: list[list[str]] | None = None
    key: str | None = None
    child_links: list[dict] | None = None
    title: str | None = None
    time: str | None = None
    # only for embedding rerun
    def __post_init__(self):
        if isinstance(self.vector, list):
            self.vector = np.asarray(self.vector, dtype=np.float32)

@dataclass
class Pdf_candidate:
    url: str
    pdf_path: str | None
    depth: int
    parent: str | None = None
    university_url: str | None = None
    score: float | None = None
    key: str | None = None
    dom_paths: list[list[str]] | None = None
    raw_md: str | None = None
    title: str | None = None
    time: str | None = None

