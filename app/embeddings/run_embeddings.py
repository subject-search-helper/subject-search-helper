from .encoder import get_encoder
from .similarity import get_similarity
from pathlib import Path
import json
import numpy as np
from dataclasses import dataclass
import time
import re
import logging
from app import logging_config

logger = logging.getLogger(__name__)

#uv run python -m app.embeddings.run_embeddings

@dataclass
class Candidate:
    url: str
    text: str
    cosine_similarity: float = None
    vector: np.ndarray = None

def split_by_headers(text: str) -> list[str]:
    ''' Split texts before every occurence of #, ## or ###.
    Also deletes empty lines.

    Args:
        str: text to split

    Returns:
        list[str]: list of chunks
    '''
    text = "\n".join([line for line in text.split("\n") if line.strip()])
    raw_chunks = re.split(r'(?=#{1,3}\s)', text)
    chunks = []
    for chunk in raw_chunks:
        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)
    
    return chunks

def flatten_to_chunks(candidates: list[Candidate]) -> list[Candidate]:
    """Flattens list of candidates to chunks (split by headers)."""
    chunked = []
    for candidate in candidates:
        pieces = split_by_headers(candidate.text)
        for piece in pieces:
            chunked.append(Candidate(url=candidate.url, text=piece))
    return chunked

def run_embeddings(candidates):
    """Runs embeddings on candidates """
    logger.info(f"Running embeddings on {len(candidates)} candidates")
    Text_encoder = get_encoder("matching")
    comparison_text = "Przedmiot akademicki, kierunek studiów wyższych I lub II stopnia."
    comparison_vector = Text_encoder.encode(comparison_text, is_query = True, batch_size=1)
    candidates = Text_encoder.encode_fragments(candidates, is_query = False, batch_size=32)
    vectors = np.array([c.vector for c in candidates])
    similarity = get_similarity(vectors, comparison_vector).flatten()
    for (candidate, sim) in zip(candidates, similarity):
        candidate.cosine_similarity = float(sim)


if __name__ == "__main__":

    path = Path(__file__).parent / "links_clean.jsonl"
    with open(path, 'r', encoding='utf-8') as f:
        dict_list = list(f)
        candidates = [Candidate(**json.loads(item)) for item in dict_list]
        candidates = flatten_to_chunks(candidates)
    
    start_time = time.time()
    run_embeddings(candidates)
    end_time = time.time()
    logger.info(f"Time taken: {end_time - start_time}")
    #print(sorted(candidates, key=lambda x: x.cosine_similarity, reverse=True)[:10])
