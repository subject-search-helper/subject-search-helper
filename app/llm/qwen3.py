import logging
import math
import numpy as np
from transformers import AutoTokenizer
import app.config as config
from app.llm import client
from app.llm.prompts import PROMPTS, embedding_prompt, reranker_prompt

logger = logging.getLogger(__name__)

MAX_QUERY_TOKENS = 512
MISSING_LOGPROB = -30.0


class Truncator:

    def __init__(self, n = MAX_QUERY_TOKENS):
        '''Loads the tokenizer

        Args:
            n (int, optional): maximum tokens in one text. Defaults to MAX_QUERY_TOKENS.
        '''        
        self.tok = AutoTokenizer.from_pretrained(config.TOKENIZER)
        self.n = n

    def __call__(self, texts):
        '''Cuts every text to max tokens if needed

        Args:
            texts (list[str]): texts to shorten

        Returns:
            list[str]: shortened texts
        '''       
        out = []
        for t in texts:
            ids = self.tok(t, add_special_tokens = False)["input_ids"]
            if len(ids) > self.n:
                t = self.tok.decode(ids[:self.n])
            out.append(t)
        return out


class Qwen3Embedding:

    def __init__(self, model = config.EMB_MODEL, url = config.LLM_URL):
        '''
        Args:
            model (str, optional): preset name of the model. Defaults to config.EMB_MODEL.
            url (str, optional): server url. Defaults to config.LLM_URL.
        '''
        self.model = model
        self.url = url

    def encode(self, texts, batch_size = 16):
        '''Embeds texts in batches and normalizes the vectors

        Args:
            texts (list[str]): texts to embed
            batch_size (int, optional): number of texts in one request. Defaults to 16.

        Raises:
            ValueError: if the result is not a 2D matrix
            ValueError: if any embedding has zero length

        Returns:
            np.ndarray: matrix of shape (number of texts, embedding size)
        '''
        vectors = []
        for i in range(0, len(texts), batch_size):
            vectors += client.embed_batch(texts[i:i + batch_size], self.model, url = self.url)
        v = np.asarray(vectors, dtype = np.float32)
        if v.ndim != 2:
            raise ValueError("Expected a 2D embedding matrix")
        norms = np.linalg.norm(v, axis = 1, keepdims = True)
        if np.any(norms == 0):
            raise ValueError("Zero-length embedding encountered")
        return v / norms

    def encode_queries(self, texts, task = PROMPTS["embedding"]):
        '''Embeds student queries

        Args:
            texts (list[str]): student subjects
            task (str, optional): task put before the query. Defaults to PROMPTS["embedding"].

        Returns:
            np.ndarray: normalized embeddings, one row per text
        '''      
        return self.encode([embedding_prompt(t, task) for t in texts])

    def encode_docs(self, texts):
        '''Embeds course texts

        Args:
            texts (list[str]): course texts

        Returns:
            np.ndarray: normalized embeddings, one row per text
        '''     
        logger.debug("EMB %d docs with %s", len(texts), self.model)
        return self.encode(list(texts))


class Qwen3Reranker:

    def __init__(self, model = config.RER_MODEL, url = config.LLM_URL):
        '''
        Args:
            model (str, optional): preset name of the model. Defaults to config.RER_MODEL.
            url (str, optional): server url. Defaults to config.LLM_URL.
        '''     
        self.model = model
        self.url = url

    def score(self, query, doc, task = PROMPTS["rerank"]):
        '''Probability that the document answers the query

        Args:
            query (str): student's subject
            doc (str): course text
            task (str, optional): task for the reranker. Defaults to PROMPTS["rerank"].

        Returns:
            float: score between 0 and 1
        '''    
        prompt = reranker_prompt(query, doc, task)
        logprobs = client.next_token_logprobs(prompt, self.model, url = self.url)
        if "yes" not in logprobs and "no" not in logprobs:
            logger.warning("No yes/no in top tokens of %s: %s", self.model, list(logprobs)[:5])
        yes = logprobs.get("yes", MISSING_LOGPROB)
        no = logprobs.get("no", MISSING_LOGPROB)
        return 1.0 / (1.0 + math.exp(no - yes))

    def scores(self, query, docs, task = PROMPTS["rerank"]):
        '''Scores every document for one query

        Args:
            query (str): student's subject
            docs (list[str]): course texts
            task (str, optional): task for the reranker. Defaults to PROMPTS["rerank"].

        Returns:
            np.ndarray: one score per document
        '''       
        return np.asarray([self.score(query, d, task) for d in docs])

    def rerank(self, query, docs, pool):
        '''Orders the candidates by reranker score

        Args:
            query (str): student's subject
            docs (list[str]): all course texts
            pool (list[int]): indexes in docs of the candidates to rerank

        Returns:
            list[int]: indexes from pool, best candidate first
        '''      
        s = self.scores(query, [docs[j] for j in pool])
        order = np.argsort(-s)
        for r, j in enumerate(order, 1):
            logger.debug("RERANK rank=%d emb_rank=%d score=%.4f doc=%r", r, j + 1, s[j], docs[pool[j]][:80])
        return [pool[j] for j in order]
