import logging
import re
import numpy as np
import torch

from app.paths import PROMPTS_FILE

from .config import ACTIVE_RERANKER, RANKING, RERANKER, USE_FINETUNED
from .encoder import get_encoder
from .finetuned import minmax
from .reranker import get_reranker
from .similarity import get_similarity
from .finetuned import minmax, get_finetuned
from .prompts import get_comparison_text

logger = logging.getLogger(__name__)

def build_doc(page, text, doc_format = "headings"):
    '''Builds a document from page markdown with title, headings and 1000 chars of body

    Args:
        page (object or dict): page with the attribute or key title
        text (str): markdown of the page
        doc_format (str, optional): format of the document, only "headings" is supported. Defaults to "headings".

    Raises:
        ValueError: if there is an unknown document format

    Returns:
        str: page text for the models, None if text is empty
    '''    
    if not text:
        return None
    if doc_format == "headings":
        heads = [l.strip() for l in text.splitlines() if re.match(r"^#{1,4}\s", l)]
        anchors = list(dict.fromkeys(re.findall(r"\[([^\]]{3,80})\]\(", text)))
        body = re.sub(r"\[([^\]]*)\]\(https?://[^)]*\)", r"\1", text)
        body = re.sub(r"\(https?://[^)]*\)", "", body)[:1000]
        if isinstance(page, dict):
            title = page.get("title") or ""
        else:
            title = getattr(page, "title", None) or ""
        parts = [
            f"Title: {title}" if title else "",
            ("Headings:\n" + "\n".join(heads[:30])) if heads else "",
            ("Links: " + "; ".join(anchors[:40])) if anchors else "",
            "Text: " + body,
        ]
        return "\n".join(x for x in parts if x)
    raise ValueError(f"Unknown doc format: {doc_format}")


def run_embeddings(candidates, query = None, lang = "en", batch_size = 32):
    '''Encodes candidates with the bi-encoder in batches and computes cosine similarity against query

    Args:
        candidates (list): list of pages to check
        query (str, optional): query for the model. Defaults to None.
        lang (str, optional): language of the page. Defaults to "en".
        batch_size (int, optional): size of the batch. Defaults to 32.

    Returns:
        list: list of candidates with vectors and cosine similarity
    '''    
    if not candidates:
        return candidates

    if USE_FINETUNED:
        try:
            vectors, sims = get_finetuned("e5_ft").embed([format_rerank_document(c) for c in candidates], query, batch_size = min(batch_size, 16))
            for candidate, vec, sim in zip(candidates, vectors, sims):
                candidate.vector, candidate.cosine_similarity = vec, float(sim)
        except Exception as e:
            logger.error(f"Error in run_embeddings (e5_ft): {e}", exc_info = True)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return candidates

    query_text = query if query is not None else get_comparison_text(lang)

    try:
        logger.info(f"Running embeddings on {len(candidates)} candidates (lang={lang})")
        encoder = get_encoder("matching")
        query_vector = encoder.encode(query_text, is_query = True)

        candidates = encoder.encode_fragments(candidates, is_query = False, batch_size = batch_size)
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
        logger.error(f"Error in run_embeddings: {e}", exc_info = True)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return candidates

def get_text(candidate):
    '''Gets text of the page

    Args:
        candidate (object): page with the attribute raw_md or text

    Returns:
        str: markdown or text of the page
    '''    
    return getattr(candidate, "raw_md", None) or getattr(candidate, "text", "") or ""
    

def format_rerank_document(candidate, doc_format = "headings"):
    '''Builds the document representation for a candidate using build_doc

    Args:
        candidate (object): page to build the document from
        doc_format (str, optional): format of the document. Defaults to "headings".

    Returns:
        str: document, empty string if the page has no text
    '''    
    raw_text = get_text(candidate)
    return build_doc(candidate, raw_text, doc_format) or ""

def select_top(candidates, top_k):
    '''Selects the best candidates for reranker 

    Args:
        candidates (list): pages, the ones with cosine_similarity are sorted by it
        top_k (int): number of candidates to select, None for all

    Returns:
        list: selected candidates
    '''    
    if top_k is None:
        target = list(candidates)
    elif any(getattr(c, "cosine_similarity", None) is not None for c in candidates):
        target = sorted(candidates, key = lambda c: c.cosine_similarity if c.cosine_similarity is not None else float("-inf"), reverse = True)[:top_k]
    else:
        target = list(candidates[:top_k])
    return target

def build_documents(target, min_chars, doc_format):
    '''Builds documents for the reranker and drops the candidates without a proper text

    Args:
        target (list): candidates to rerank
        min_chars (int): minimal length of the page text
        doc_format (str): format of the document

    Returns:
        tuple: candidates with a document and their documents
    '''  
    valid_candidates = []
    documents = []
    for c in target:
        raw_text = get_text(c)
        doc = format_rerank_document(c, doc_format) if len(raw_text.strip()) >= min_chars else None
        if doc and doc.strip():
            valid_candidates.append(c)
            documents.append(doc)
        else:
            c.rerank_score = None
    return valid_candidates, documents

def score_documents(documents, query, lang, batch_size, reranker):
    '''Scores documents with the cross-encoder

    Args:
        documents (list): documents of the candidates
        query (str): query for the model, None for the default prompt
        lang (str): language of the default prompt, English is used with the fine-tuned model
        batch_size (int): size of the batch
        reranker (Reranker): cross-encoder, None for the fine-tuned model

    Returns:
        ndarray or list: score for each document
    '''   
    query_text = query if query is not None else get_comparison_text("en" if USE_FINETUNED else lang)
    if USE_FINETUNED:
        scores = get_finetuned("bge_ft").score(documents, query_text, batch_size = min(batch_size, 16))
    else:
        scores = reranker.predict(query = query_text, documents = documents, batch_size = batch_size)
    return scores

def combine_scores(scores, valid_candidates):
    '''Combines scores of bi-encoder and cross-encoder

    Args:
        scores (ndarray): scores from cross-encoder, one for each candidate
        valid_candidates (list): list of candidates in the same order as scores

    Returns:
        ndarray: combined scores from 0 to 1
    '''    
    if RANKING == "e5_ft+bge_ft":
        cos = [c.cosine_similarity for c in valid_candidates]
        if None in cos:
            logger.warning("Missing cosine similarity, ranking by BGE FT only")
            final_scores = minmax(scores)
        else:
            final_scores = (minmax(cos) + minmax(scores)) / 2
    else:
        final_scores = scores
    return final_scores

def rerank(candidates, query = None, lang = "en", top_k = RERANKER.get("top_k"), reranker_model = None, doc_format = "headings", batch_size = 32, min_chars = 0):
    '''Scores candidates based on minmax scale on cosine similarity and logits

    Args:
        candidates (list): pages with cosine similarity from run_embeddings
        query (str, optional): query for the model. Defaults to None.
        lang (str, optional): language of the default prompt. Defaults to "en".
        top_k (int, optional): number of candidates with the best cosine similarity to rerank. Defaults to RERANKER.get("top_k").
        reranker_model (str, optional): key of the cross-encoder, not used with the fine-tuned model. Defaults to None.
        doc_format (str, optional): format of the document. Defaults to "headings".
        batch_size (int, optional): size of the batch. Defaults to 32.
        min_chars (int, optional): minimal length of the page text. Defaults to 0.

    Returns:
        list: the same candidates with rerank_score
    '''   

    if not candidates:
        return candidates
    target = select_top(candidates, top_k)

    try:
        model_name = "bge_ft" if USE_FINETUNED else (reranker_model or ACTIVE_RERANKER)
        reranker = None if USE_FINETUNED else get_reranker(model_name)
        valid_candidates, documents = build_documents(target, min_chars, doc_format) 

        if documents:
            logger.info(f"Reranking {len(documents)}/{len(target)} candidates with cross-encoder '{model_name}' "f"(doc_format={doc_format})")
            scores = score_documents(documents, query, lang, batch_size, reranker)
            final_scores = combine_scores(scores, valid_candidates)
            for candidate, score in zip(valid_candidates, final_scores):
                if score is not None and not np.isnan(score):
                    candidate.rerank_score = float(score)
                else:
                    candidate.rerank_score = None
    except Exception as e:
        logger.error(f"Error in rerank: {e}", exc_info = True)
        for c in target:
            c.rerank_score = None
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return candidates
