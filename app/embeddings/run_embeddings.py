from .encoder import get_encoder
from .similarity import get_similarity
import logging
from app import logging_config

logger = logging.getLogger(__name__)

#uv run python -m app.embeddings.run_embeddings

if __name__ == "__main__":

    text = "Pojecie algorytmu, różnice miedzy algorytmami, wpływ modelu na rozwiązanie, reprezentacja algorytmów, analiza poprawności"
    text2 = " Perspektywa - założenia metody. Perspektywa czołowa, okrąg w perspektywie"

    Text_encoder = get_encoder("field_recognition")
    vector_a = Text_encoder.encode(text)
    vector_b = Text_encoder.encode(text2)

    is_similar = get_similarity(vector_a, vector_b)

    logger.info(f"Similarity score:\n{is_similar}")