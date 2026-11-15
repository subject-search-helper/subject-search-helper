"""Compares embedding vectors and calculates the degree of similarity between subjects."""

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import logging

logger = logging.getLogger(__name__)


def get_similarity(vector_a, vector_b):
    """Calculates the cosine similarity between two numpy arrays."""
    if vector_a.ndim == 1:
        vector_a = vector_a.reshape(1, -1)
    
    if vector_b.ndim == 1:
        vector_b = vector_b.reshape(1, -1)

    logger.debug(f"Calculating cosine similarity for arrays of shape {vector_a.shape} and {vector_b.shape}")
    return cosine_similarity(vector_a, vector_b)

