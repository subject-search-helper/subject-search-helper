from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import logging

from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def get_similarity(vector_a, vector_b):
    '''Calculates the cosine similarity between two vectors or matrices

    Args:
        vector_a (ndarray): one vector or matrix
        vector_b (ndarray): one vector or matrix

    Returns:
        ndarray: matrix of similarities, (1, 1) for two vectors
    '''    
    if vector_a.ndim == 1:
        vector_a = vector_a.reshape(1, -1)
    
    if vector_b.ndim == 1:
        vector_b = vector_b.reshape(1, -1)

    logger.debug(f"Calculating cosine similarity for arrays of shape {vector_a.shape} and {vector_b.shape}")
    return cosine_similarity(vector_a, vector_b)

