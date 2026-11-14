import numpy as np

import app.config as config
from app.llm import client
from app.llm.prompts import PROMPTS, embedding_prompt, reranker_prompt

TOKENIZER = "Qwen/Qwen3-Embedding-0.6B"
MAX_QUERY_TOKENS = 512


class Truncator:

    def __init__(self, n = MAX_QUERY_TOKENS):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(TOKENIZER)
        self.n = n

    def __call__(self, texts):
        out = []
        for t in texts:
            ids = self.tok(t, add_special_tokens = False)["input_ids"]
            if len(ids) > self.n:
                t = self.tok.decode(ids[:self.n])
            out.append(t)
        return out


class Qwen3Embedding:

    def __init__(self, model = config.EMB_MODEL, url = config.LLM_URL):
        self.model = model
        self.url = url

    def encode_queries(self, texts, task = PROMPTS["embedding"]):
        return client.embed([embedding_prompt(t, task) for t in texts], self.model, url = self.url)

    def encode_docs(self, texts):
        return client.embed(list(texts), self.model, url = self.url)


class Qwen3Reranker:

    def __init__(self, model = config.RER_MODEL, url = config.LLM_URL):
        self.model = model
        self.url = url

    def scores(self, query, docs, task = PROMPTS["rerank"]):
        scores = []
        for d in docs:
            scores.append(client.yes_no_score(reranker_prompt(query, d, task), self.model, url = self.url))
        return np.asarray(scores)

    def rerank(self, query, docs, pool):
        s = self.scores(query, [docs[j] for j in pool])
        return [pool[j] for j in np.argsort(-s)]
