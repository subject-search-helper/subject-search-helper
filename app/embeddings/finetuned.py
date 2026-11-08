"""Fine-tuned page scorers: BGE FT (cross-encoder) and e5 FT (bi-encoder)."""

import logging
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

logger = logging.getLogger(__name__)

FT_MODELS_DIR = Path(os.getenv("FT_MODELS_DIR") or Path(__file__).parent / "finetuned_models")

FT_MODELS = {
    "bge_ft": {"file": "bge.pt", "kind": "cross"},  
    "e5_ft": {"file": "e5.pt", "kind": "bi"},        
}
COMBINATIONS = {"e5_ft+bge_ft": ("e5_ft", "bge_ft")}
THRESHOLDS = {"bge_ft": 0.12, "e5_ft": 0.563, "e5_ft+bge_ft": 0.438}


class FinetunedScorer:

    def __init__(self, key: str, model_dir: Path | str = FT_MODELS_DIR):
        """
        Loads a fine-tuned model from its delta checkpoint.

        Args:
            key (str): "bge_ft" or "e5_ft".
            model_dir (Path | str): directory with bge.pt / e5.pt.
        """
        if key not in FT_MODELS:
            raise ValueError(f"Unknown fine-tuned model '{key}', available: {list(FT_MODELS)}")
        self.key, self.kind = key, FT_MODELS[key]["kind"]
        path = Path(model_dir) / FT_MODELS[key]["file"]
        if not path.exists():
            raise FileNotFoundError(f"No checkpoint {path} (set FT_MODELS_DIR or copy {FT_MODELS[key]['file']} there)")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.base, self.hp = ckpt["base"], ckpt.get("hp", {})
        self.train_unis = ckpt.get("train_unis", [])
        self.max_length = int(self.hp.get("max_len", 512))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        kw = {"model_kwargs": {"torch_dtype": torch.float16}} if self.device == "cuda" else {}
        logger.info(f"Loading fine-tuned '{key}' (base '{self.base}', {path.name}) on {self.device}")

        if self.kind == "cross":
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.base, max_length=self.max_length, device=self.device, **kw)
            target = self.model.model
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.base, device=self.device, **kw)
            self.model.max_seq_length = self.max_length
            target = self.model
        unknown = set(ckpt["state"]) - {n for n, _ in target.named_parameters()}
        if unknown:
            raise ValueError(f"Checkpoint {path.name} does not match '{self.base}': {sorted(unknown)[:3]}")
        target.load_state_dict(ckpt["state"], strict=False)
        self.model.eval()
        self._query_vec: dict[str, np.ndarray] = {}

    def info(self) -> dict:
        return {"key": self.key, "base": self.base, "max_length": self.max_length, "train_unis": self.train_unis,
                "hp": self.hp}

    @torch.no_grad()
    def score(self, docs: list[str], query: str | None = None, batch_size: int = 16) -> np.ndarray:
        """
        Raw relevance scores (BGE FT: logit, e5 FT: cosine similarity). Higher = more relevant.

        Args:
            docs (list[str]): page texts in the "headings" format (see page_doc).
            query (str | None): query text; default get_comparison_text("en"), as in training.
            batch_size (int): batch size for inference.
        """
        if not docs:
            return np.array([])
        if query is None:
            from .run_embeddings import get_comparison_text
            query = get_comparison_text("en")
        docs = [d or " " for d in docs]
        try:
            return self._score(docs, query, batch_size)
        except torch.cuda.OutOfMemoryError:
            logger.warning(f"CUDA OutOfMemory in '{self.key}', retrying with batch_size=1")
            torch.cuda.empty_cache()
            return self._score(docs, query, 1)

    @torch.no_grad()
    def embed(self, docs: list[str], query: str | None = None, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """e5 FT only: normalized page vectors and their cosine similarity to the query."""
        if self.kind != "bi":
            raise ValueError("embed() is only for bi-encoders (e5_ft)")
        if query is None:
            from .run_embeddings import get_comparison_text
            query = get_comparison_text("en")
        if query not in self._query_vec:
            self._query_vec[query] = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        dv = self.model.encode(["passage: " + (d or " ") for d in docs], batch_size=batch_size,
                               normalize_embeddings=True, show_progress_bar=False)
        dv = np.asarray(dv, dtype=np.float32)
        return dv, dv @ np.asarray(self._query_vec[query], dtype=np.float32)

    def _score(self, docs: list[str], query: str, batch_size: int) -> np.ndarray:
        if self.kind == "cross":
            s = self.model.predict([[query, d] for d in docs], batch_size=batch_size, show_progress_bar=False,
                                   activation_fn=torch.nn.Identity())
            return np.asarray(s, dtype=float)
        if query not in self._query_vec:
            self._query_vec[query] = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        dv = self.model.encode(["passage: " + d for d in docs], batch_size=batch_size, normalize_embeddings=True,
                               show_progress_bar=False)
        return (np.asarray(dv, dtype=float) @ np.asarray(self._query_vec[query], dtype=float)).ravel()


@lru_cache(maxsize=2)
def get_finetuned(key: str) -> FinetunedScorer:
    """Loads a fine-tuned scorer once and reuses it ("bge_ft" or "e5_ft")."""
    return FinetunedScorer(key)


def minmax(x: np.ndarray) -> np.ndarray:
    """Scales scores to 0..1 within the batch (constant batch -> zeros)."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


def score_pages_ft(docs: list[str], model: str = "bge_ft", query: str | None = None) -> np.ndarray:
    """
    Scores pages with a fine-tuned model or a combination.

    Args:
        docs (list[str]): page texts in the "headings" format.
        model (str): "bge_ft", "e5_ft" (raw scores) or "e5_ft+bge_ft" (mean of min-max scores, 0..1).
        query (str | None): query text; default as in training.
    """
    if model in FT_MODELS:
        return get_finetuned(model).score(docs, query)
    if model in COMBINATIONS:
        return np.mean([minmax(get_finetuned(m).score(docs, query)) for m in COMBINATIONS[model]], axis=0)
    raise ValueError(f"Unknown model '{model}', available: {list(FT_MODELS) + list(COMBINATIONS)}")


def decide(docs: list[str], model: str = "bge_ft", threshold: float | None = None,
           query: str | None = None) -> list[bool]:
    """
    Relevant / not relevant for each page: min-max of scores within the batch, then the threshold
    (default THRESHOLDS[model]). Use batches with many pages (e.g. one crawl level), as min-max needs a range.
    """
    s = minmax(score_pages_ft(docs, model, query))
    t = THRESHOLDS[model] if threshold is None else threshold
    return [bool(v >= t) for v in s]


def page_doc(title: str | None, raw_md: str | None, url: str = "") -> str:
    """Page text in the format used in training (build_doc, fmt="headings")."""
    from .run_embeddings import build_doc
    return build_doc({"title": title or ""}, raw_md, url, fmt="headings") or ""
