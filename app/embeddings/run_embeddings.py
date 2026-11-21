import json
import logging
from pathlib import Path
import re
from dataclasses import dataclass
from typing import Optional, Any
import numpy as np
import torch
from .config import ACTIVE_RERANKER, RERANKER, USE_FINETUNED, RANKING
from .encoder import get_encoder
from .reranker import get_reranker
from .similarity import get_similarity
from .finetuned import minmax

logger = logging.getLogger(__name__)

TLD_TO_LANG = {
    "at": "de",
    "ch": "de",
    "uk": "en",
    "ie": "en",
    "gr": "el",
    "cy": "el",
    "lu": "fr",
    "cz": "cs",
    "se": "sv",
    "dk": "da",
    "ee": "et",
}

PROMPTS_FILE = Path(__file__).parent / "prompts.json"

def build_doc(page, text, url = "", fmt = "headings"):
    """Builds the page text for the models: title + markdown headings + link anchor texts + first 1000 chars of body."""
    if not text:
        return None
    if fmt == "headings":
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
    raise ValueError(f"Unknown doc format: {fmt}")


def load_prompts():
    """Loads the content prompt for each language from prompts.json, or a few defaults."""
    content_map = {}
    if PROMPTS_FILE.exists():
        try:
            with open(PROMPTS_FILE, "r", encoding = "utf-8") as f:
                data = json.load(f)
            for lang, item in data.items():
                if isinstance(item, dict):
                    content_map[lang] = item.get("content_prompt") or item.get("prompt", "")
                else:
                    content_map[lang] = str(item)
            return content_map
        except Exception as e:
            logger.warning(f"Could not load prompts.json: {e}")
    default_content = {
        "pl": "Karta przedmiotu i sylabus: nazwa przedmiotu, punkty ECTS, efekty uczenia się, treści programowe, wykłady, ćwiczenia, wymagania wstępne i formy zaliczenia.",
        "en": "Course syllabus and subject description: course title, ECTS credits, intended learning outcomes, course contents, syllabus topics, lectures, prerequisites, and examination methods.",
        "es": "Guía docente de la asignatura: programa de estudios, créditos ECTS, temario, competencias, resultados de aprendizaje, evaluación y bibliografía.",
        "de": "Lehrveranstaltung und Modulbeschreibung: Titel der Lehrveranstaltung, ECTS-Punkte, Lernergebnisse, Lehrinhalte, Vorlesungsthemen, Voraussetzungen und Prüfungsmethode.",
    }
    return default_content

PROMPTS_CONTENT = load_prompts()


def get_comparison_text(lang = "en"):
    """Returns syllabus content_prompt text (default English from prompts.json)."""
    if not lang:
        return PROMPTS_CONTENT.get("en", "")
    code = lang.strip().lower()
    code = TLD_TO_LANG.get(code, code[:2])
    return PROMPTS_CONTENT.get(code, PROMPTS_CONTENT.get("en", ""))


def run_embeddings(candidates, query = None, lang = "en", batch_size = 32):
    """Encodes candidates with the bi-encoder in batches and computes cosine similarity against query."""
    if not candidates:
        return candidates

    if USE_FINETUNED:
        try:
            from .finetuned import get_finetuned
            vectors, sims = get_finetuned("e5_ft").embed([format_rerank_document(c) for c in candidates], query,
                                                         batch_size = min(batch_size, 16))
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


def format_rerank_document(candidate, doc_format = "headings"):
    """Builds the document representation for a candidate using build_doc."""
    raw_text = getattr(candidate, "raw_md", None) or getattr(candidate, "text", "") or ""
    url = getattr(candidate, "url", "") or ""
    return build_doc(candidate, raw_text, url, fmt = doc_format) or ""


def rerank(candidates, query = None, lang = "en", top_k = RERANKER.get("top_k"), reranker_model = None, doc_format = "headings", batch_size = 32, min_chars = 0):
    """Scores candidates based on minmax scale on cosine similarity and logits."""

    if not candidates:
        return candidates

    if top_k is None:
        target = list(candidates)
    elif any(getattr(c, "cosine_similarity", None) is not None for c in candidates):
        target = sorted(candidates, key = lambda c: c.cosine_similarity if c.cosine_similarity is not None else float("-inf"), reverse = True)[:top_k]
    else:
        target = list(candidates[:top_k])
    query_text = query if query is not None else get_comparison_text("en" if USE_FINETUNED else lang)

    try:
        model_name = "bge_ft" if USE_FINETUNED else (reranker_model or ACTIVE_RERANKER)
        reranker = None if USE_FINETUNED else get_reranker(model_name)
        valid_cands = []
        documents = []
        for c in target:
            raw_text = getattr(c, "raw_md", None) or getattr(c, "text", "") or ""
            doc = format_rerank_document(c, doc_format = doc_format) if len(raw_text.strip()) >= min_chars else None
            if doc and doc.strip():
                valid_cands.append(c)
                documents.append(doc)
            else:
                c.rerank_score = None

        if documents:
            logger.info(f"Reranking {len(documents)}/{len(target)} candidates with cross-encoder '{model_name}' "f"(doc_format={doc_format})")
            if USE_FINETUNED:
                from .finetuned import get_finetuned
                scores = get_finetuned("bge_ft").score(documents, query_text, batch_size = min(batch_size, 16))
            else:
                scores = reranker.predict(query = query_text, documents = documents, batch_size = batch_size)
            if RANKING == "e5_ft+bge_ft":
                cos = [c.cosine_similarity for c in valid_cands]
                if None in cos:
                    logger.warning("Missing cosine similarity, ranking by BGE FT only")
                    score_minmax = minmax(scores)
                else:
                    score_minmax = (minmax(cos) + minmax(scores)) / 2
            else:
                score_minmax = scores
            for candidate, score in zip(valid_cands, score_minmax):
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
