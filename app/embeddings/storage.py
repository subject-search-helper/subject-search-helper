"""Saves and loads previously calculated embeddings to avoid recalculation."""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

def calculate_hash(anchors_data: dict, model_name: str) -> str:

    """
    Calculates hash based on anchors and name of the model.
    If anchors and model did not change there is the same hash as before.

    Args:
        anchors_data: dict from anchors.json.
        model_name: embedding model name.

    Returns:
        str: hash.
    """

    text = (json.dumps(anchors_data, sort_keys=True) + model_name).encode("utf-8")
    hash = hashlib.md5(text).hexdigest()
    logger.debug(f"Calculated hash for model '{model_name}'")

    return hash



def save_anchor_vectors(vectors: np.ndarray, field_names: list[str], anchors_hash: str, path: Path) -> None:

    """
    Saves matrix of anchor vectors with field names and source hash to a file.

    Args:
        vectors: matrix (number_of_fields x embedding_dimension), one row per field.
        field_names: list of field names in the same order as rows in vectors.
        anchors_hash: hash calculated from current source data (from compute_anchors_hash).
        path: path to the file where the cache is to be saved.
    """
    logger.info(f"Saving anchor vectors to {path}")
    np.savez(path, vectors=vectors, field_names=np.array(field_names), anchors_hash=np.array(anchors_hash))



def load_anchor_vectors(path: Path) -> dict | None:

    """
    Loads matrix of anchor vectors from a file.

    Args:
        path: path to the cache file.

    Returns:
        dict with keys "vectors", "field_names", "anchors_hash", or None,
        if the file doesn't exist yet.
    """
    logger.info(f"Loading anchor vectors from {path}")
    if not path.exists(): 
        logger.warning(f"Cache file {path} not found.")
        return None

    data = np.load(path)
    return {
        "vectors": data["vectors"],
        "field_names": data["field_names"].tolist(),
        "anchors_hash": str(data["anchors_hash"])
    }


def is_cache_fresh(cached_hash: str, current_hash: str) -> bool:

    """
    Checks if the previously saved hash matches the currently calculated hash.

    Args:
        cached_hash: hash read from the cache file.
        current_hash: hash calculated now from the current source data.

    Returns:
        bool: True, if the cache is up to date and can be used safely.
    """
    is_fresh = cached_hash == current_hash
    logger.debug(f"Cache fresh: {is_fresh} (Cached: {cached_hash}, Current: {current_hash})")
    return is_fresh
    