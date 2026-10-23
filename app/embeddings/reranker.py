"""Loads a cross-encoder reranker model and scores query-document pairs for second-stage reranking."""

import logging
from functools import lru_cache
from sentence_transformers import CrossEncoder
import torch
from .config import ACTIVE_RERANKER, RERANKER_MODELS

logger = logging.getLogger(__name__)


class Reranker:

    def __init__(self, model_name: str, max_length: int = 1024):
        """
        Initializes the Reranker.

        Args:
            model_name (str): name of the model to use.
            max_length (int): maximum length of the input text.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Initializing Reranker with model '{model_name}'. Device used: {self.device}")

        try:
            model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
            self.model = CrossEncoder(model_name, max_length=max_length, model_kwargs=model_kwargs, trust_remote_code=True, device=self.device)
        except Exception as e:
            if self.device == "cuda":
                logger.warning(f"Failed to load Reranker '{model_name}' on CUDA ({e}). Retrying on CPU...")
                self.device = "cpu"
                self.model = CrossEncoder(model_name, max_length=max_length, trust_remote_code=True, device="cpu")
            else:
                logger.error(f"Error loading Reranker '{model_name}': {e}", exc_info=True)
                raise

    def predict(self, query: str, documents: list[str], batch_size: int = 32) -> list[float]:
        """
        Scores each document against the query using the cross-encoder.

        Args:
            query (str): the search query string.
            documents (list[str]): list of document texts to score.
            batch_size (int): batch size for inference.

        Returns:
            list[float]: relevance score for each document (higher = more relevant).
        """
        if not documents:
            return []

        sentence_pairs = [[query, doc] for doc in documents]
        logger.debug(f"Predicting relevance for {len(documents)} documents")

        try:
            scores = self.model.predict(sentence_pairs, batch_size=batch_size)
            return [float(s) for s in scores]
        except torch.cuda.OutOfMemoryError as oom:
            logger.warning(f"CUDA OutOfMemory in reranker.predict ({oom}). Falling back to CPU...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.device = "cpu"
            self.model.to("cpu")
            scores = self.model.predict(sentence_pairs, batch_size=batch_size)
            return [float(s) for s in scores]
        except Exception as e:
            logger.error(f"Error during reranker predict: {e}", exc_info=True)
            return [0.0] * len(documents)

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


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    """
    Creates a Reranker based on ACTIVE_RERANKER config.

    Returns:
        Reranker: configured reranker instance.
    """
    model_key = ACTIVE_RERANKER
    logger.debug(f"Getting reranker: {model_key}")
    try:
        model = RERANKER_MODELS[model_key]
        logger.info(f"Selected reranker model '{model['name']}'")
        return Reranker(model_name=model["name"], max_length=model.get("max_length", 1024))
    except Exception as e:
        logger.error(f"Failed to initialize reranker for '{model_key}': {e}", exc_info=True)
        raise
