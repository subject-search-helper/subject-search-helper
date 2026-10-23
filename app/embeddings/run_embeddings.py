import logging
import re
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
from .config import RERANKER
from .encoder import get_encoder
from .reranker import get_reranker
from .similarity import get_similarity

logger = logging.getLogger(__name__)

# uv run python -m app.embeddings.run_embeddings


@dataclass
class Candidate:
    text: str
    url: Optional[str] = None
    cosine_similarity: Optional[float] = None
    rerank_score: Optional[float] = None
    vector: Optional[np.ndarray] = None


def split_by_headers(text: str) -> list[str]:
    """
    Splits Markdown text before occurrences of #, ##, or ###.
    Handles double-space separated headers and strips empty chunks.
    
    Args:
        text (str): Text to split.
    Returns:
        list[str]: List of chunks.
    """
    text = re.sub(r'  (?=#)', '\n', text)
    text = "\n".join([line for line in text.split("\n") if line.strip()])
    raw_chunks = re.split(r'(?=^#{1,3}\s)', text, flags=re.MULTILINE)
    chunks = [c.strip() for c in raw_chunks if c.strip()]
    return chunks or [text]


def flatten_to_chunks(candidates: list[Candidate]) -> list[Candidate]:
    """
    Flattens a list of candidate pages into individual header-based chunks.

    Args:
        candidates (list[Candidate]): List of candidates.
    Returns:
        list[Candidate]: List of flattened candidates.
    """
    chunked = []
    for candidate in candidates:
        pieces = split_by_headers(candidate.text)
        for piece in pieces:
            chunked.append(type(candidate)(text=piece, url=candidate.url))
    return chunked


def run_embeddings(candidates: list[Candidate], query: str, batch_size: int = 32) -> list[Candidate]:
    """
    Encodes candidates with the bi-encoder in batches and computes cosine similarity against query.
    Sets candidate.cosine_similarity and candidate.vector on each object.

    Args:
        candidates (list[Candidate]): List of candidates.
        query (str): Query string.
        batch_size (int): Batch size.
    Returns:
        list[Candidate]: List of candidates with cosine similarity.
    """
    if not candidates:
        return candidates

    try:
        logger.info(f"Running embeddings on {len(candidates)} candidates")
        encoder = get_encoder("matching")
        query_vector = encoder.encode(query, is_query=True)

        candidates = encoder.encode_fragments(candidates, is_query=False, batch_size=batch_size)
        vectors = np.array([c.vector for c in candidates if c.vector is not None])
        if len(vectors) == len(candidates):
            similarity = get_similarity(vectors, query_vector).flatten()
            for candidate, sim in zip(candidates, similarity):
                candidate.cosine_similarity = float(sim)
        else:
            logger.warning("Some candidates failed to produce vectors; calculating cosine per candidate")
            for candidate in candidates:
                if candidate.vector is not None:
                    sim = get_similarity(candidate.vector, query_vector).flatten()[0]
                    candidate.cosine_similarity = float(sim)
    except Exception as e:
        logger.error(f"Error in run_embeddings: {e}", exc_info=True)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return candidates


def rerank(candidates: list[Candidate], query: str, top_k: int = RERANKER["top_k"]) -> list[Candidate]:
    """
    Re-scores the top_k candidates by cosine similarity using a cross-encoder reranker.
    Sets candidate.rerank_score on them.

    Args:
        candidates (list[Candidate]): List of candidates.
        query (str): Query string.
        top_k (int): Number of candidates to rerank.
    Returns:
        list[Candidate]: List of candidates with rerank score.
    """
    top = sorted(candidates, key=lambda c: (c.cosine_similarity or 0.0), reverse=True)[:top_k]
    if not top:
        return candidates

    try:
        logger.info(f"Reranking top {len(top)} candidates with cross-encoder")
        reranker = get_reranker()
        scores = reranker.predict(query=query, documents=[c.text for c in top])
        for candidate, score in zip(top, scores):
            candidate.rerank_score = float(score)
    except Exception as e:
        logger.error(f"Error in rerank: {e}", exc_info=True)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return candidates


if __name__ == "__main__":

    comparison_text = (
        "Oferta dydaktyczna uczelni: lista kierunków studiów i przedmiotów "
        "z punktami ECTS, program studiów, sylabusy."
    )

    sample_candidates = [
        Candidate(url="https://pg.edu.pl/rekrutacja", text="# Rekrutacja na studia\nZasady naboru, terminy i opłaty."),
        Candidate(url="https://pg.edu.pl/informatyka", text="# Karta przedmiotu: Algorytmy\nECTS: 6. Semestr: 2. Programowanie w C++."),
        Candidate(text="# Karta przedmiotu: Bazy Danych\nProjektowanie relacyjnych baz danych, SQL, 4 ECTS."),
        Candidate(url="https://pg.edu.pl/parking", text="# Regulamin parkingu\nOpłaty za wjazd i abonamenty dla pracowników."),
    ]

    run_embeddings(sample_candidates, query=comparison_text)
    rerank(sample_candidates, query=comparison_text, top_k=3)
