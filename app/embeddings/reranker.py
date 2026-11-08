"""Loads a cross-encoder reranker model and scores query-document pairs for second-stage reranking."""

import logging
from functools import lru_cache
from sentence_transformers import CrossEncoder
import torch
from .config import ACTIVE_RERANKER, RERANKER_MODELS

try:
    from transformers.models.xlm_roberta import modeling_xlm_roberta
    if not hasattr(modeling_xlm_roberta, "create_position_ids_from_input_ids"):
        def create_position_ids_from_input_ids(input_ids, padding_idx, past_key_values_length=0):
            mask = input_ids.ne(padding_idx).int()
            incremental_indices = (torch.cumsum(mask, dim=1).type_as(mask) + past_key_values_length) * mask
            return incremental_indices.long() + padding_idx
        modeling_xlm_roberta.create_position_ids_from_input_ids = create_position_ids_from_input_ids
except (ImportError, AttributeError):
    pass

logger = logging.getLogger(__name__)

NAME_TO_KEY = {v["name"].lower(): k for k, v in RERANKER_MODELS.items()}


def normalize_reranker_key(model_key: str | None = None) -> str:
    """Normalizes model_key ('bge', 'BGE', None, or full HF name 'BAAI/bge-reranker-v2-m3') to a single cache key."""
    if not model_key:
        return ACTIVE_RERANKER
    k = model_key.strip().lower()
    if k in RERANKER_MODELS:
        return k
    if k in NAME_TO_KEY:
        return NAME_TO_KEY[k]
    return model_key.strip()


class Reranker:

    def __init__(self, model_name: str, max_length: int = 1024):
        """
        Initializes the Reranker with raw logit output (torch.nn.Identity).

        Args:
            model_name (str): name of the model to use.
            max_length (int): maximum length of the input text.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.max_length = max_length
        logger.info(f"Initializing Reranker with model '{model_name}'. Device used: {self.device}")

        try:
            model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
            self.model = CrossEncoder(
                model_name,
                max_length=max_length,
                model_kwargs=model_kwargs,
                trust_remote_code=True,
                device=self.device,
            )
        except Exception as e:
            if self.device == "cuda":
                logger.warning(f"Failed to load Reranker '{model_name}' on CUDA ({e}). Retrying on CPU...")
                self.device = "cpu"
                self.model = CrossEncoder(model_name, max_length=max_length, trust_remote_code=True, device="cpu")
            else:
                logger.error(f"Error loading Reranker '{model_name}': {e}", exc_info=True)
                raise
            
        self.model.activation_fn = torch.nn.Identity()

    def predict(self, query: str, documents: list[str], batch_size: int = 32) -> list[float | None]:
        """
        Scores each document against the query using the cross-encoder and returns raw logits.
        Returns [None, ...] on failure instead of masking errors with 0.0.

        Args:
            query (str): the search query string.
            documents (list[str]): list of document texts to score.
            batch_size (int): batch size for inference.

        Returns:
            list[float | None]: raw logit score for each document (or None if prediction failed).
        """
        if not documents:
            return []

        sentence_pairs = [[query, doc] for doc in documents]
        logger.debug(f"Predicting relevance (logits) for {len(documents)} documents")

        identity = torch.nn.Identity()
        try:
            scores = self.model.predict(sentence_pairs, batch_size=batch_size, show_progress_bar=False, activation_fn=identity)
            return [float(s) for s in scores]
        except torch.cuda.OutOfMemoryError as oom:
            logger.warning(f"CUDA OutOfMemory in reranker.predict ({oom}). Falling back to CPU...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.device = "cpu"
            self.model.to("cpu")
            try:
                scores = self.model.predict(sentence_pairs, batch_size=batch_size, show_progress_bar=False, activation_fn=identity)
                return [float(s) for s in scores]
            except Exception as e:
                logger.error(f"Error during CPU fallback reranker predict: {e}", exc_info=True)
                return [None] * len(documents)
        except Exception as e:
            logger.error(f"Error during reranker predict: {e}", exc_info=True)
            return [None] * len(documents)

    def rank(self, query: str, documents: list[str], top_k: int | None = None) -> list[dict]:
        """
        Ranks documents by relevance to the query using the cross-encoder.

        Args:
            query (str): the search query string.
            documents (list[str]): list of document texts to rank.
            top_k (int | None): if set, return only the top-k most relevant documents.

        Returns:
            list[dict]: ranked results, each with keys 'corpus_id', 'score', and 'text'.
        """
        if not documents:
            return []

        if top_k is None:
            top_k = len(documents)

        logger.debug(f"Ranking {len(documents)} documents for query, top_k={top_k}")
        try:
            ranked = self.model.rank(query, documents, top_k=top_k)
            for result in ranked:
                result["text"] = documents[result["corpus_id"]]
            return ranked
        except torch.cuda.OutOfMemoryError as oom:
            logger.warning(f"CUDA OutOfMemory in reranker.rank ({oom}). Falling back to CPU...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.device = "cpu"
            self.model.to("cpu")
            ranked = self.model.rank(query, documents, top_k=top_k)
            for result in ranked:
                result["text"] = documents[result["corpus_id"]]
            return ranked
        except Exception as e:
            logger.error(f"Error during reranker rank: {e}", exc_info=True)
            return []


@lru_cache(maxsize=4)
def _get_reranker_cached(canonical_key: str) -> Reranker:
    model = RERANKER_MODELS.get(canonical_key)
    if not model:
        return Reranker(model_name=canonical_key, max_length=1024)
    logger.info(f"Selected reranker model '{model['name']}' (key='{canonical_key}')")
    return Reranker(model_name=model["name"], max_length=model.get("max_length", 1024))


def get_reranker(model_key: str | None = None) -> Reranker:
    """
    Creates or reuses a Reranker based on normalized model_key or ACTIVE_RERANKER config.
    Normalizes key before cache lookup so 'bge', 'BGE', None, and 'BAAI/bge-reranker-v2-m3'
    all reuse the same instance.
    """
    canonical_key = normalize_reranker_key(model_key)
    logger.debug(f"Getting reranker: '{model_key}' -> '{canonical_key}'")
    try:
        return _get_reranker_cached(canonical_key)
    except Exception as e:
        logger.error(f"Failed to initialize reranker for '{canonical_key}': {e}", exc_info=True)
        raise
