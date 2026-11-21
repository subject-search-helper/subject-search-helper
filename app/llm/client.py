import json
import logging
import math

import httpx
import numpy as np

import app.config as config

logger = logging.getLogger(__name__)

http = httpx.Client(timeout = config.LLM_TIMEOUT)

MISSING_LOGPROB = -30.0


def health(model = None, url = config.LLM_URL):
    """Return True when the server answers and has the model on its list."""
    try:
        r = http.get(f"{url}/v1/models", timeout = 2)
        r.raise_for_status()
        models = [m["id"] for m in r.json()["data"]]
    except (httpx.HTTPError, KeyError, ValueError) as e:
        logger.warning("LLM server not available on %s: %s", url, e)
        return False
    return model is None or model in models


def chat(prompt, model, max_tokens = 256, schema = None, url = config.LLM_URL):
    """Send one user message to the model and return its answer."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if schema:
        body["response_format"] = {"type": "json_object", "schema": schema}
    try:
        r = http.post(f"{url}/v1/chat/completions", json = body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""
    except httpx.HTTPError as e:
        raise RuntimeError(f"Chat request to {model} failed") from e
    except (KeyError, IndexError, ValueError) as e:
        raise RuntimeError(f"Unexpected chat response from {model}") from e


def chat_json(prompt, model, max_tokens = 256, schema = None, url = config.LLM_URL):
    """Return the model answer parsed as JSON, or None when it is not JSON."""
    text = chat(prompt, model, max_tokens, schema, url)
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        logger.warning("Json not in response: %r", text[:200])
        return None
    try:
        return json.JSONDecoder().raw_decode(text[min(starts):])[0]
    except json.JSONDecodeError:
        logger.warning("Wrong JSON in response: %r", text[:200])
        return None


def embed(texts, model, batch = 16, url = config.LLM_URL):
    """Return normalized embeddings for a list of texts."""
    vectors = []
    for i in range(0, len(texts), batch):
        try:
            r = http.post(f"{url}/v1/embeddings", json = {"model": model, "input": texts[i:i + batch]})
            r.raise_for_status()
            data = sorted(r.json()["data"], key = lambda d: d["index"])
        except httpx.HTTPError as e:
            raise RuntimeError(f"Embedding request to {model} failed") from e
        except (KeyError, ValueError) as e:
            raise RuntimeError(f"Unexpected embedding response from {model}") from e
        vectors += [d["embedding"] for d in data]
    v = np.asarray(vectors, dtype=np.float32)

    if v.ndim != 2:
        raise ValueError("Expected a 2D embedding matrix")

    norms = np.linalg.norm(v, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Zero-length embedding encountered")

    return v / norms


def yes_no_score(prompt, model, url = config.LLM_URL):
    """Return P(yes) / (P(yes) + P(no)) for the next token after the prompt."""
    try:
        r = http.post(f"{url}/completion", json = {
            "model": model,
            "prompt": prompt,
            "n_predict": 1,
            "n_probs": 20000,
            "temperature": 0,
            "cache_prompt": True,
        })
        r.raise_for_status()
        top = r.json()["completion_probabilities"][0]["top_logprobs"]
    except httpx.HTTPError as e:
        raise RuntimeError(f"Completion request to {model} failed") from e
    except (KeyError, IndexError, ValueError) as e:
        raise RuntimeError(f"Unexpected completion response from {model}") from e
    logprobs = {}
    for t in top:
        logprobs.setdefault(t["token"], t["logprob"])
    if "yes" not in logprobs and "no" not in logprobs:
        tokens = [t["token"] for t in top[:5]]
        logger.warning("No yes/no in top tokens of %s: %s", model, tokens)
    yes = logprobs.get("yes", MISSING_LOGPROB)
    no = logprobs.get("no", MISSING_LOGPROB)
    return 1.0 / (1.0 + math.exp(no - yes))
