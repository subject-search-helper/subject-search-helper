import logging
from functools import lru_cache
from sentence_transformers import SentenceTransformer
import torch
from sentence_transformers import SentenceTransformer

from .config import ACTIVE_MODELS, MODELS

logger = logging.getLogger(__name__)

class Encoder:

    def __init__(self, model_name, uses_prefixes):
        '''Loads SentenceTransformer to use models

        Args:
            model_name (str): name of the model
            uses_prefixes (bool): True if model needs prefixes (e5)
        '''        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.uses_prefixes = uses_prefixes
        logger.info(f"Initializing Encoder with model '{model_name}'. Device used: {self.device}")

        try:
            model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
            self.model = SentenceTransformer(model_name, device = self.device, model_kwargs = model_kwargs)
        except Exception as e:
            if self.device == "cuda":
                logger.warning(f"Failed to load model '{model_name}' on CUDA ({e}). Falling back to CPU...")
                self.device = "cpu"
                self.model = SentenceTransformer(model_name, device = "cpu")
            else:
                logger.error(f"Error loading model '{model_name}': {e}", exc_info = True)
                raise

    def encode(self, texts, is_query = False, batch_size = 32, show_progress_bar = False):
        '''Turns a text or a list of texts into vectors

        Args:
            texts (str or list): one text or list of texts
            is_query (bool, optional): True if there is a need to use prefix "query". Defaults to False.
            batch_size (int, optional): size of the batch. Defaults to 32.
            show_progress_bar (bool, optional): shows progress in terminal. Defaults to False.

        Returns:
            ndarray: for one text one vector, for a list matrix with vectors
        '''
        is_string = isinstance(texts, str)
        if is_string:
            texts = [texts]

        if not texts:
            return [] if not is_string else None

        if self.uses_prefixes:
            if is_query:
                prefix = "query: "
            else:
                prefix = "passage: "
            texts = [prefix + text for text in texts]

        try:
            vectors = self.model.encode(texts, batch_size = batch_size, show_progress_bar = show_progress_bar, device = self.device, normalize_embeddings = True)
        except torch.cuda.OutOfMemoryError as oom:
            logger.warning(f"CUDA OutOfMemory during encode ({oom}). Falling back to CPU...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.device = "cpu"
            self.model.to("cpu")
            vectors = self.model.encode(texts, batch_size = batch_size, show_progress_bar = show_progress_bar, device = "cpu", normalize_embeddings = True)
        except Exception as e:
            logger.error(f"Unexpected error during text encoding: {e}", exc_info = True)
            raise

        if is_string:
            vectors = vectors[0]
        return vectors

    def encode_fragments(self, fragments, is_query = False, batch_size = 32):
        '''Encodes candidates' text and saves vectors in their .vector attribute

        Args:
            fragments (list): list of objects with attribute text
            is_query (bool, optional): True if there is a need to use prefix "query". Defaults to False.
            batch_size (int, optional): size of the batch. Defaults to 32.

        Returns:
            list: list of objects with attribute vector or in case of error fragments
        '''        
        if not fragments:
            return fragments

        try:
            texts = [getattr(f, "text", "") for f in fragments]
            vectors = self.encode(texts, is_query = is_query, batch_size = batch_size, show_progress_bar = False)
            for page, vec in zip(fragments, vectors):
                page.vector = vec
        except Exception as e:
            logger.error(f"Error in encode_fragments: {e}", exc_info = True)

        return fragments


@lru_cache(maxsize = 4)
def get_encoder_cached(model_key):
    '''Loads the Encoder for a model key from MODELS once and reuses it

    Args:
        model_key (str): key to get the model

    Returns:
        Encoder: loaded bi-encoder
    '''    
    model = MODELS[model_key]
    logger.info(f"Selected model '{model['name']}' (key='{model_key}')")
    return Encoder(
        model_name = model["name"],
        uses_prefixes = model["uses_prefixes"],
    )


def get_encoder(task_type):
    '''Returns one shared Encoder for a task type or model key

    Args:
        task_type (str): name of the task or model key

    Raises:
        ValueError: unknown task or model key

    Returns:
        Encoder: shared bi-encoder
    '''    
    logger.debug(f"Getting encoder for: {task_type}")
    try:
        model_key = ACTIVE_MODELS.get(task_type) or (task_type if task_type in MODELS else None)
        if not model_key:
            raise ValueError(f"Unknown task type or model key: {task_type}")
        return get_encoder_cached(model_key)
    except Exception as e:
        logger.error(f"Failed to initialize encoder for '{task_type}': {e}", exc_info = True)
        raise