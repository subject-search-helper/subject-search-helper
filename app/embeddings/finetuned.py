"""Fine-tuned page scorers: BGE FT (cross-encoder) and e5 FT (bi-encoder)."""

import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .encoder import Encoder
from .reranker import Reranker

logger = logging.getLogger(__name__)

FT_MODELS_DIR = Path(os.getenv("FT_MODELS_DIR") or Path(__file__).parent / "finetuned_models")

FT_MODELS = {
    "bge_ft": {"file": "bge.pt", "kind": "cross"},
    "jina_ft": {"file": "jina.pt", "kind": "cross"},
    "e5_ft": {"file": "e5.pt", "kind": "bi", "uses_prefixes": True},
    "labse_ft": {"file": "labse.pt", "kind": "bi", "uses_prefixes": False},
}


class FinetunedScorer:

    def __init__(self, key, model_dir = FT_MODELS_DIR):
        if key not in FT_MODELS:
            raise ValueError(f"Unknown fine-tuned model '{key}', available: {list(FT_MODELS)}")
        self.key, self.kind = key, FT_MODELS[key]["kind"]
        path = Path(model_dir) / FT_MODELS[key]["file"]
        if not path.exists():
            raise FileNotFoundError(f"No checkpoint {path} (set FT_MODELS_DIR or copy {FT_MODELS[key]['file']} there)")
        ckpt = torch.load(path, map_location = "cpu", weights_only = True)
        self.base, self.hp = ckpt["base"], ckpt.get("hp", {})
        self.max_length = int(self.hp.get("max_len", 512))
        logger.info(f"Loading fine-tuned '{key}' (base '{self.base}', {path.name})")

        if self.kind == "cross":
            self.model = Reranker(self.base, max_length = self.max_length)
            target = self.model.model.model
        else:
            self.model = Encoder(self.base, uses_prefixes = FT_MODELS[key]["uses_prefixes"])
            self.model.model.max_seq_length = self.max_length
            target = self.model.model
        unknown = set(ckpt["state"]) - {n for n, _ in target.named_parameters()}
        if unknown:
            raise ValueError(f"Checkpoint {path.name} does not match '{self.base}': {sorted(unknown)[:3]}")
        target.load_state_dict(ckpt["state"], strict = False)
        target.eval()

    def score(self, docs, query = None, batch_size = 16):
        if not docs:
            return np.array([])
        if query is None:
            from .run_embeddings import get_comparison_text
            query = get_comparison_text("en")
        docs = [d or " " for d in docs]
        if self.kind == "cross":
            return np.asarray(self.model.predict(query, docs, batch_size = batch_size), dtype = float)
        return np.asarray(self.embed(docs, query, batch_size)[1], dtype = float)

    def embed(self, docs, query = None, batch_size = 16):
        if self.kind != "bi":
            raise ValueError("embed() is only for bi-encoders (e5_ft, labse_ft)")
        if query is None:
            from .run_embeddings import get_comparison_text
            query = get_comparison_text("en")
        query_vector = np.asarray(self.model.encode(query, is_query = True), dtype = np.float32)
        vectors = np.asarray(self.model.encode([d or " " for d in docs], batch_size = batch_size), dtype = np.float32)
        return vectors, vectors @ query_vector


@lru_cache(maxsize = 4)
def get_finetuned(key):
    """Loads a fine-tuned scorer once and reuses it ("bge_ft", "jina_ft", "e5_ft" or "labse_ft")."""
    return FinetunedScorer(key)


def minmax(x):
    """Scales scores to 0..1 within the batch (constant batch -> zeros)."""
    x = np.asarray(x, dtype = float)
    if x.size == 0:
        return x
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)
