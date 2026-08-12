"""Loads local embedding model and converts texts to numerical vectors."""

from sentence_transformers import SentenceTransformer
import torch
from .config import MODELS, ACTIVE_MODELS
from dotenv import load_dotenv
import logging

logger = logging.getLogger(__name__)

load_dotenv()

class Encoder:

    def __init__(self, model_name: str, uses_prefixes: bool):
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Initializing Encoder with model '{model_name}'. Device used: {self.device}")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.uses_prefixes = uses_prefixes

    def encode(self, texts, is_query, batch_size = None, show_progress_bar=True):

        is_string = isinstance(texts, str)
        if is_string:
            texts = [texts]
        if self.uses_prefixes:
            if is_query:
                mode = "query: "
            else:
                mode = "passage: "
            texts = [mode + text for text in texts]
        vectors = self.model.encode(texts, batch_size=batch_size, show_progress_bar=show_progress_bar, device=self.device)
        if is_string:
            vectors = vectors[0]
        return vectors

    def encode_fragments(self, fragments: list[dict], is_query: bool, batch_size: int) -> list[dict]:

        texts = [f.text for f in fragments]

        vectors = self.encode(texts, is_query, batch_size=batch_size)
        zipped = zip(fragments, vectors)

        for (page, vec) in zipped:
            page.vector = vec

        return fragments    

def get_encoder(task_type: str) -> Encoder:

    """
    Creates an Encoder for a given task type based on ACTIVE_MODELS.
    
    Args:  
        task_type: string with name of the task from config.py.

    Returns:
        Encoder: Encoder for a given task type.
    """

    logger.debug(f"Getting encoder for task type: {task_type}")
    model_key = ACTIVE_MODELS.get(task_type)
    if not model_key:
        logger.error(f"Unknown task type: {task_type}")
        raise ValueError(f"Unknown task type: {task_type}")

    model = MODELS[model_key]
    logger.info(f"Selected model '{model['name']}' for task type '{task_type}'")
    return Encoder(
        model_name=model["name"],
        uses_prefixes=model["uses_prefixes"],
    )