import json
import logging
import httpx
import app.config as config

logger = logging.getLogger(__name__)

http = httpx.Client(timeout = config.LLM_TIMEOUT)

def post(path, body, what, model, url):
    '''Sends a POST request to the server and returns the JSON answer

    Args:
        path (str): endpoint
        body (dict): JSON body of the request
        what (str): request used in error messages
        model (str): model used in error messages
        url (str): server url

    Raises:
        RuntimeError: if the request fails (no connection, timeout, HTTP error)
        RuntimeError: if the answer is not JSON

    Returns:
        dict: answer in JSON
    '''  
    try:
        r = http.post(f"{url}{path}", json = body)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        raise RuntimeError(f"{what} request to {model} failed: {type(e).__name__}: {e}") from e
    except ValueError as e:
        raise RuntimeError(f"Unexpected {what.lower()} response from {model}") from e


def chat(prompt, model, max_tokens = 256, schema = None, url = config.LLM_URL):
    '''Sends one user message to the model

    Args:
        prompt (str): text of the prompt
        model (str): name of the model
        max_tokens (int, optional): limit of tokens. Defaults to 256.
        schema (dict, optional): if schema then answers in JSON format. Defaults to None.
        url (str, optional): server url. Defaults to config.LLM_URL.

    Raises:
        RuntimeError: if network does not work
        RuntimeError: if there is a weird answer

    Returns:
        str: model's answer
    '''    
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if schema:
        body["response_format"] = {"type": "json_object", "schema": schema}
    data = post("/v1/chat/completions", body, "Chat", model, url)
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected chat response from {model}") from e


def chat_json(prompt, model, max_tokens = 256, schema = None, url = config.LLM_URL):
    '''Sends one user message and answers as JSON

    Args:
        prompt (str): text of the prompt
        model (str): name of the model
        max_tokens (int, optional): limit of tokens. Defaults to 256.
        schema (dict, optional): JSON schema of the answer. Defaults to None.
        url (str, optional): server url. Defaults to config.LLM_URL.

    Raises:
        RuntimeError: if the request fails or the answer is unexpected

    Returns:
        dict or list or None: JSON, None if the answer has no valid JSON
    '''
    text = chat(prompt, model, max_tokens, schema, url)
    candidates = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not candidates:
        logger.warning("Json not in response: %r", text[:200])
        return None
    try:
        return json.JSONDecoder().raw_decode(text[min(candidates):])[0]
    except json.JSONDecodeError:
        logger.warning("Wrong JSON in response: %r", text[:200])
        return None


def embed_batch(texts, model, url = config.LLM_URL):
    '''Embeds texts

    Args:
        texts (list[str]): texts to embed
        model (str): name of the embedding model
        url (str, optional): server url. Defaults to config.LLM_URL.

    Raises:
        RuntimeError: if a request fails or the answer has no embeddings

    Returns:
        list[list[float]]: one embedding per text, in the order of texts
    '''
    body = {"model": model, "input": texts}
    data = post("/v1/embeddings", body, "Embedding", model, url)
    try:
        items = sorted(data["data"], key = lambda d: d["index"])
        return [d["embedding"] for d in items]
    except (KeyError, TypeError) as e:
        raise RuntimeError(f"Unexpected embedding response from {model}") from e


def next_token_logprobs(prompt, model, url = config.LLM_URL, n_probs = 20000):
    '''Gets log probabilities of the tokens most likely to follow the prompt

    Args:
        prompt (str): text of the prompt
        model (str): name of the model
        url (str, optional): server url. Defaults to config.LLM_URL.
        n_probs (int, optional): number of top tokens to return. Defaults to 20000.

    Raises:
        RuntimeError: if the request fails or the answer has no probabilities

    Returns:
        dict: token -> log probability
    '''   
    body = {
        "model": model,
        "prompt": prompt,
        "n_predict": 1,
        "n_probs": n_probs,
        "temperature": 0,
        "cache_prompt": True,
    }
    data = post("/completion", body, "Completion", model, url)
    try:
        top = data["completion_probabilities"][0]["top_logprobs"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected completion response from {model}") from e
    logprobs = {}
    for t in top:
        logprobs.setdefault(t["token"], t["logprob"])
    return logprobs