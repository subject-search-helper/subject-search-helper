"""Loads local embedding model and converts texts to numerical vectors."""

import logging
from functools import lru_cache
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import torch
from .config import ACTIVE_MODELS, MODELS

logger = logging.getLogger(__name__)

load_dotenv()


class Encoder:

    def __init__(self, model_name: str, uses_prefixes: bool):
        """
        Initializes the Encoder.

        Args:
            model_name (str): Name of the model to load.
            uses_prefixes (bool): Whether the model uses prefixes.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.uses_prefixes = uses_prefixes
        logger.info(f"Initializing Encoder with model '{model_name}'. Device used: {self.device}")

        try:
            model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
            self.model = SentenceTransformer(model_name, device=self.device, model_kwargs=model_kwargs)
        except Exception as e:
            if self.device == "cuda":
                logger.warning(f"Failed to load model '{model_name}' on CUDA ({e}). Falling back to CPU...")
                self.device = "cpu"
                self.model = SentenceTransformer(model_name, device="cpu")
            else:
                logger.error(f"Error loading model '{model_name}': {e}", exc_info=True)
                raise

    def encode(self, texts: str | list[str], is_query: bool = False, mode: str = "passage: ", batch_size: int | None = 32, show_progress_bar: bool = False) -> list | None:
        """
        Encodes texts into embeddings.

        Args:
            texts (str | list[str]): Text or list of texts to encode.
            is_query (bool): Whether the text is a query.
            mode (str): Mode to use for encoding.
            batch_size (int | None): Batch size for encoding.
            show_progress_bar (bool): Whether to show progress bar.

        Returns:
            vectors (list | None): List of embeddings or None if input texts is string and empty.
        """
        if batch_size is None:
            batch_size = 32

        is_string = isinstance(texts, str)
        if is_string:
            texts = [texts]

        if not texts:
            return [] if not is_string else None

        if self.uses_prefixes:
            if is_query or mode.strip().startswith("query"):
                prefix = "query: "
            else:
                prefix = "passage: "
            texts = [prefix + text for text in texts]

        try:
            vectors = self.model.encode(texts, batch_size=batch_size, show_progress_bar=show_progress_bar, device=self.device)
        except torch.cuda.OutOfMemoryError as oom:
            logger.warning(f"CUDA OutOfMemory during encode ({oom}). Falling back to CPU...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.device = "cpu"
            self.model.to("cpu")
            vectors = self.model.encode(texts, batch_size=batch_size, show_progress_bar=show_progress_bar, device="cpu")
        except Exception as e:
            logger.error(f"Unexpected error during text encoding: {e}", exc_info=True)
            raise

        if is_string:
            vectors = vectors[0]
        return vectors

    def encode_fragments(self, fragments: list, is_query: bool = False, batch_size: int = 32) -> list:
        """
        Encodes fragments into embeddings.

        Args:
            fragments (list): List of fragments to encode.
            is_query (bool): Whether the text is a query.
            batch_size (int): Batch size for encoding.

        Returns:
            fragments (list): List of fragments with embeddings.
        """
        if not fragments:
            return fragments

        try:
            texts = [getattr(f, "text", "") for f in fragments]
            vectors = self.encode(texts, is_query=is_query, batch_size=batch_size, show_progress_bar=False)
            for page, vec in zip(fragments, vectors):
                page.vector = vec
        except Exception as e:
            logger.error(f"Error in encode_fragments: {e}", exc_info=True)

        return fragments


@lru_cache(maxsize=4)
def _get_encoder_cached(model_key: str) -> Encoder:
    model = MODELS[model_key]
    logger.info(f"Selected model '{model['name']}' (key='{model_key}')")
    return Encoder(
        model_name=model["name"],
        uses_prefixes=model["uses_prefixes"],
    )


def get_encoder(task_type: str) -> Encoder:
    """
    Creates/retrieves cached Encoder for a given task type or model key.
    Resolves the model key before cache lookup so 'matching' and 'e5' share one instance.

    Args:
        task_type (str): name of the task ("matching", "field_recognition") or model key ("e5", "labse").

    Returns:
        Encoder: Encoder instance on GPU/CPU.
    """
    logger.debug(f"Getting encoder for: {task_type}")
    try:
        model_key = ACTIVE_MODELS.get(task_type) or (task_type if task_type in MODELS else None)
        if not model_key:
            raise ValueError(f"Unknown task type or model key: {task_type}")
        return _get_encoder_cached(model_key)
    except Exception as e:
        logger.error(f"Failed to initialize encoder for '{task_type}': {e}", exc_info=True)
        raise