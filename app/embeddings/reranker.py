import logging
from functools import lru_cache

import torch
from sentence_transformers import CrossEncoder
from app.config import ACTIVE_RERANKER
from .config import RERANKER_MODELS

try:
    from transformers.models.xlm_roberta import modeling_xlm_roberta
    if not hasattr(modeling_xlm_roberta, "create_position_ids_from_input_ids"):
        def create_position_ids_from_input_ids(input_ids, padding_idx, past_key_values_length = 0):
            '''Replaces a function missing in newer transformers versions, returns position ids of tokens

            Args:
                input_ids (tensor): ids of the tokens
                padding_idx (int): id of the padding token
                past_key_values_length (int, optional): shift of the positions. Defaults to 0.

            Returns:
                tensor: position id for each token, padding tokens get padding_idx
            '''           
            mask = input_ids.ne(padding_idx).int()
            incremental_indices = (torch.cumsum(mask, dim = 1).type_as(mask) + past_key_values_length) * mask
            return incremental_indices.long() + padding_idx
        modeling_xlm_roberta.create_position_ids_from_input_ids = create_position_ids_from_input_ids
except (ImportError, AttributeError):
    pass

logger = logging.getLogger(__name__)

NAME_TO_KEY = {v["name"].lower(): k for k, v in RERANKER_MODELS.items()}


def normalize_reranker_key(model_key = None):
    '''Changes name of the model to model key

    Args:
        model_key (str, optional): model key or name of the model. Defaults to None.

    Returns:
        str: model key
    '''    
    if not model_key:
        return ACTIVE_RERANKER
    k = model_key.strip().lower()
    if k in RERANKER_MODELS:
        return k
    if k in NAME_TO_KEY:
        return NAME_TO_KEY[k]
    return model_key.strip()


class Reranker:

    def __init__(self, model_name, max_length = 1024):
        '''Loads CrossEncoder to use models

        Args:
            model_name (str): name of the model
            max_length (int, optional): max number of tokens. Defaults to 1024.
        '''        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Initializing Reranker with model '{model_name}'. Device used: {self.device}")

        try:
            model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
            self.model = CrossEncoder(
                model_name,
                max_length = max_length,
                model_kwargs = model_kwargs,
                trust_remote_code = True,
                device = self.device,
            )
        except Exception as e:
            if self.device == "cuda":
                logger.warning(f"Failed to load Reranker '{model_name}' on CUDA ({e}). Retrying on CPU...")
                self.device = "cpu"
                self.model = CrossEncoder(model_name, max_length = max_length, trust_remote_code = True, device = "cpu")
            else:
                logger.error(f"Error loading Reranker '{model_name}': {e}", exc_info = True)
                raise
            
        self.model.activation_fn = torch.nn.Identity()

    def predict(self, query, documents, batch_size = 32):
        '''Predicts cross-encoder scores for query and document pairs

        Args:
            query (str): query for the model
            documents (list): texts to compare with query
            batch_size (int, optional): size of the batch. Defaults to 32.

        Returns:
            list: list of scores for the pairs
        '''        
        if not documents:
            return []

        sentence_pairs = [[query, doc] for doc in documents]
        logger.debug(f"Predicting relevance (logits) for {len(documents)} documents")
        try:
            scores = self.model.predict(sentence_pairs, batch_size = batch_size, show_progress_bar = False, activation_fn = self.model.activation_fn)
            return [float(s) for s in scores]
        except torch.cuda.OutOfMemoryError as oom:
            logger.warning(f"CUDA OutOfMemory in reranker.predict ({oom}). Falling back to CPU...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.device = "cpu"
            self.model.to("cpu")
            try:
                scores = self.model.predict(sentence_pairs, batch_size = batch_size, show_progress_bar = False, activation_fn = self.model.activation_fn)
                return [float(s) for s in scores]
            except Exception as e:
                logger.error(f"Error during CPU fallback reranker predict: {e}", exc_info = True)
                return [None] * len(documents)
        except Exception as e:
            logger.error(f"Error during reranker predict: {e}", exc_info = True)
            return [None] * len(documents)


@lru_cache(maxsize = 4)
def get_reranker_cached(canonical_key):
    '''Loads the Reranker from RERANKER_MODELS once and reuses it

    Args:
        canonical_key (str): key of the model

    Returns:
        Reranker: loaded cross-encoder
    '''    
    model = RERANKER_MODELS.get(canonical_key)
    if not model:
        return Reranker(model_name = canonical_key, max_length = 1024)
    logger.info(f"Selected reranker model '{model['name']}' (key='{canonical_key}')")
    return Reranker(model_name = model["name"], max_length = model.get("max_length", 1024))


def get_reranker(model_key = None):
    '''Creates or reuses a Reranker based on normalized model_key or ACTIVE_RERANKER config

    Args:
        model_key (str, optional): key of the model. Defaults to None.

    Returns:
        Reranker: shared cross-encoder
    '''    
    canonical_key = normalize_reranker_key(model_key)
    logger.debug(f"Getting reranker: '{model_key}' -> '{canonical_key}'")
    try:
        return get_reranker_cached(canonical_key)
    except Exception as e:
        logger.error(f"Failed to initialize reranker for '{canonical_key}': {e}", exc_info = True)
        raise
