import logging
from functools import lru_cache
import numpy as np
import torch

from app.paths import FT_MODELS_DIR

from .encoder import Encoder
from .reranker import Reranker
from .config import FT_MODELS
from .prompts import get_comparison_text
from app.config import FT_MODELS_DIR

logger = logging.getLogger(__name__)

class FinetunedScorer:

    def __init__(self, key, model_dir = FT_MODELS_DIR):
        '''Loads the base model and the fine-tuned weights from a checkpoint file

        Args:
            key (str): key of the model
            model_dir (Path, optional): path to the checkpoint files. Defaults to FT_MODELS_DIR.

        Raises:
            ValueError: if key is unknown
            FileNotFoundError: if files with checkpoints are not found
            ValueError: if checkpoints do not match models
        '''        
        if key not in FT_MODELS:
            raise ValueError(f"Unknown fine-tuned model '{key}', available: {list(FT_MODELS)}")
        self.key, self.kind = key, FT_MODELS[key]["kind"]
        path = model_dir / FT_MODELS[key]["file"]
        if not path.exists():
            raise FileNotFoundError(f"No checkpoint {path} (set FT_MODELS_DIR or copy {FT_MODELS[key]['file']} there)")
        ckpt = torch.load(path, map_location = "cpu", weights_only = True)
        self.base, self.hp = ckpt["base"], ckpt.get("hp", {})
        self.max_length = int(self.hp.get("max_len", 512))
        logger.info(f"Loading fine-tuned '{key}' (base '{self.base}', {path.name})")

        if self.kind == "cross":
            self.model = Reranker(self.base, max_length = self.max_length)
            target = self.model.model.model
        else:
            self.model = Encoder(self.base, uses_prefixes = FT_MODELS[key]["uses_prefixes"])
            self.model.model.max_seq_length = self.max_length
            target = self.model.model
        unknown = set(ckpt["state"]) - {n for n, _ in target.named_parameters()}
        if unknown:
            raise ValueError(f"Checkpoint {path.name} does not match '{self.base}': {sorted(unknown)[:3]}")
        target.load_state_dict(ckpt["state"], strict = False)
        target.eval()

    def score(self, docs, query = None, batch_size = 16):
        '''Scores documents against the query

        Args:
            docs (list): list of documents
            query (str, optional): query for the model. Defaults to None.
            batch_size (int, optional): size of the batch. Defaults to 16.

        Returns:
            ndarray: one score for each document, empty for no documents
        '''        
        if not docs:
            return np.array([])
        if query is None:
            query = get_comparison_text("en")
        docs = [d or " " for d in docs]
        if self.kind == "cross":
            return np.asarray(self.model.predict(query, docs, batch_size = batch_size), dtype = float)
        return np.asarray(self.embed(docs, query, batch_size)[1], dtype = float)

    def embed(self, docs, query = None, batch_size = 16):
        '''Encodes documents and the query with the bi-encoder, returns vectors and similarity to the query

        Args:
            docs (list): list of documents
            query (str, optional): query for the model. Defaults to None.
            batch_size (int, optional): size of the batch. Defaults to 16.

        Raises:
            ValueError: if the model is not bi-encoder

        Returns:
            tuple: vectors and cosine similarity
        '''        
        if self.kind != "bi":
            raise ValueError("embed() is only for bi-encoders (e5_ft, labse_ft)")
        if query is None:
            query = get_comparison_text("en")
        query_vector = np.asarray(self.model.encode(query, is_query = True), dtype = np.float32)
        vectors = np.asarray(self.model.encode([d or " " for d in docs], batch_size = batch_size), dtype = np.float32)
        return vectors, vectors @ query_vector


@lru_cache(maxsize = 4)
def get_finetuned(key):
    '''Loads a fine-tuned scorer once and reuses it

    Args:
        key (str): key of the model

    Returns:
        FinetunedScorer: finetuned model
    '''    
    return FinetunedScorer(key)


def minmax(x):
    '''Scales scores to 0..1 within the batch

    Args:
        x (list or ndarray): scores

    Returns:
        ndarray: scaled to 0-1
    '''    
    x = np.asarray(x, dtype = float)
    if x.size == 0:
        return x
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)
