"""Loads local embedding model and converts texts to numerical vectors."""

from sentence_transformers import SentenceTransformer
import torch
from .config import MODELS, ACTIVE_MODELS
from dotenv import load_dotenv

load_dotenv()

class Encoder:

    def __init__(self, model_name: str, uses_prefixes: bool):
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device used: {self.device}")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.uses_prefixes = uses_prefixes

    def encode(self, texts, mode="passage: "):
        is_string = isinstance(texts, str)
        if is_string:
            texts = [texts]
        if self.uses_prefixes:
            texts = [mode + text for text in texts]
        vectors = self.model.encode(texts)
        if is_string:
            vectors = vectors[0]
        return vectors


def get_encoder(task_type: str) -> Encoder:

    """
    Creates an Encoder for a given task type based on ACTIVE_MODELS.
    
    Args:  
        task_type: string with name of the task from config.py.

    Returns:
        Encoder: Encoder for a given task type.
    """

    model_key = ACTIVE_MODELS.get(task_type)
    if not model_key:
        raise ValueError(f"Unknown task type: {task_type}")

    model = MODELS[model_key]
    return Encoder(
        model_name=model["name"],
        uses_prefixes=model["uses_prefixes"],
    )