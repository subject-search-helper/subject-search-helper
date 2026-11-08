import json
import logging
from pathlib import Path
import re
from dataclasses import dataclass
from typing import Optional, Any
import numpy as np
import torch
from .config import ACTIVE_RERANKER, RERANKER, USE_FINETUNED
from .encoder import get_encoder
from .reranker import get_reranker
from .similarity import get_similarity

logger = logging.getLogger(__name__)

PROMPTS_FILE = Path(__file__).parent / "prompts.json"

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

PDF_ANCHORS_FILE = Path(__file__).parent.parent / "pdf_extractor" / "pdf_anchors.json"

PDF_HREF = re.compile(r"\]\((https?://[^)\s]+?\.pdf[^)\s]*)\)|(https?://\S+?\.pdf\b)", re.IGNORECASE)


def build_doc(page: Any, text: str | None, url: str = "", fmt: str = "headings") -> str | None:
    """Builds the document representation passed to the reranker / E5.
      plain     - raw text as-is (forms.<form>)
      prod_like - 'URL: ...' + 'PDF Links: ...' (up to 5 from markdown) + text
      headings  - title + markdown headings + link anchor texts + first 1000 chars of body"""
    if not text:
        return None
    if fmt == "plain":
        return text
    if fmt == "prod_like":
        pdfs = [m.group(1) or m.group(2) for m in PDF_HREF.finditer(text)][:5]
        parts = ([f"URL: {url}"] if url else []) + ([f"PDF Links: {' '.join(pdfs)}"] if pdfs else []) + [text]
        return "\n\n".join(parts)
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
    raise ValueError(f"nieznany --doc-format: {fmt}")


def load_prompts_dicts() -> tuple[dict[str, str], dict[str, str]]:
    content_map: dict[str, str] = {}
    linking_map: dict[str, str] = {}
    if PROMPTS_FILE.exists():
        try:
            with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for lang, item in data.items():
                if isinstance(item, dict):
                    content_map[lang] = item.get("content_prompt") or item.get("prompt", "")
                    linking_map[lang] = item.get("linking_prompt", "")
                else:
                    content_map[lang] = str(item)
                    linking_map[lang] = str(item)
            return content_map, linking_map
        except Exception as e:
            logger.warning(f"Could not load prompts.json: {e}")
    default_content = {
        "pl": "Karta przedmiotu i sylabus: nazwa przedmiotu, punkty ECTS, efekty uczenia się, treści programowe, wykłady, ćwiczenia, wymagania wstępne i formy zaliczenia.",
        "en": "Course syllabus and subject description: course title, ECTS credits, intended learning outcomes, course contents, syllabus topics, lectures, prerequisites, and examination methods.",
        "es": "Guía docente de la asignatura: programa de estudios, créditos ECTS, temario, competencias, resultados de aprendizaje, evaluación y bibliografía.",
        "de": "Lehrveranstaltung und Modulbeschreibung: Titel der Lehrveranstaltung, ECTS-Punkte, Lernergebnisse, Lehrinhalte, Vorlesungsthemen, Voraussetzungen und Prüfungsmethode.",
    }
    default_linking = {
        "pl": "Strona internetowa z wykazem przedmiotów, programem studiów lub siatką zajęć z odnośnikami do kart przedmiotów, sylabusów i plików PDF.",
        "en": "Web page listing university courses, curriculum subjects or study programme modules, with links to downloadable course description documents, syllabi or course card PDFs.",
        "es": "Página web con listado de asignaturas, plan de estudios o catálogo de cursos con enlaces para descargar guías docentes, fichas de asignaturas y documentos PDF.",
        "de": "Webseite mit Liste der Lehrveranstaltungen, Studienplan oder Modulübersicht mit Links zu herunterladbaren Modulbeschreibungen, Lehrveranstaltungskarten und PDFs.",
    }
    return default_content, default_linking


PROMPTS_CONTENT, PROMPTS_LINKING = load_prompts_dicts()
PROMPTS = PROMPTS_CONTENT


def load_course_anchors() -> dict[str, list[str]]:
    if PDF_ANCHORS_FILE.exists():
        try:
            with open(PDF_ANCHORS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("doc_type_anchors", {}).get("positive_single_course", {})
        except Exception as e:
            logger.warning(f"Could not load pdf_anchors.json: {e}")
    return {}


COURSE_ANCHORS = load_course_anchors()


def get_comparison_text(lang: str = "en") -> str:
    """Returns syllabus content_prompt text (default English from prompts.json)."""
    if not lang:
        return PROMPTS_CONTENT.get("en", "")
    code = lang.strip().lower()
    code = TLD_TO_LANG.get(code, code[:2])
    return PROMPTS_CONTENT.get(code, PROMPTS_CONTENT.get("en", ""))


def get_linking_prompt(lang: str = "en") -> str:
    """Returns crawler linking_prompt text."""
    if not lang:
        return PROMPTS_LINKING.get("en", "")
    code = lang.strip().lower()
    code = TLD_TO_LANG.get(code, code[:2])
    return PROMPTS_LINKING.get(code, PROMPTS_LINKING.get("en", ""))


COMPARISON_TEXT = PROMPTS_CONTENT.get("en", "")


@dataclass
class Candidate:
    text: str
    url: Optional[str] = None
    title: Optional[str] = None
    raw_md: Optional[str] = None
    cosine_similarity: Optional[float] = None
    rerank_score: Optional[float] = None
    vector: Optional[np.ndarray] = None
    link_score: Optional[float] = None
    has_pdf_links: bool = False
    combined_score: Optional[float] = None


def evaluate_link_heuristics(text: str, links: Optional[list[dict]] = None, lang: str = "en") -> dict[str, Any]:
    """
    Detects if page has links pointing to course syllabus PDFs or matching course anchors.
    """
    pdf_urls: list[str] = []
    has_pdf = False
    has_course_pdf = False
    is_catalog = False

    code = lang.strip().lower()
    code = TLD_TO_LANG.get(code, code[:2])
    anchors = [a.lower() for a in COURSE_ANCHORS.get(code, [])] + [a.lower() for a in COURSE_ANCHORS.get("en", [])]
    catalog_keywords = ["plan studiów", "studienplan", "curriculum", "plan de estudios", "piano di studi", "study plan", "courses", "asignaturas", "insegnamenti", "modul"]

    COURSE_PDF_PATTERNS = [
        "syllabus", "sylabus", "guia-docente", "guia_docente", "guiadocente", "guia-asignatura",
        "ficha-asignatura", "fichadeasignatura", "karta-przedmiotu", "kartaprzedmiotu",
        "modulhandbuch", "modulbeschreibung", "course-specification", "course-description",
        "course-card", "coursecard", "scheda-insegnamento", "programma-corso", "fisa-disciplinei"
    ]
    CATALOG_URL_PATTERNS = [
        "syllabus", "sylabus", "guia-docente", "detalle-asignatura", "karta-przedmiotu",
        "curriculum", "plan-estudios", "plan-de-estudios", "studiengang", "studienplan", "grados", "corsi-di-laurea"
    ]

    if links:
        for link in links:
            href = (link.get("href") or link.get("url") or "").lower()
            anchor_text = (link.get("title") or link.get("text") or "").lower()
            if ".pdf" in href:
                has_pdf = True
                pdf_urls.append(href)
                if any(w in href for w in COURSE_PDF_PATTERNS) or any(a in anchor_text for a in anchors):
                    has_course_pdf = True
            elif any(a in anchor_text for a in anchors) or any(w in href for w in CATALOG_URL_PATTERNS):
                is_catalog = True

    md_links = re.findall(r'\[([^\]]*)\]\(([^)]+)\)', text, re.IGNORECASE)
    for anchor_text, href in md_links:
        href_l = href.lower()
        anchor_l = anchor_text.lower()
        if ".pdf" in href_l:
            has_pdf = True
            if href not in pdf_urls:
                pdf_urls.append(href)
            if any(w in href_l for w in COURSE_PDF_PATTERNS) or any(a in anchor_l for a in anchors):
                has_course_pdf = True
        elif any(a in anchor_l for a in anchors) or any(w in href_l for w in CATALOG_URL_PATTERNS):
            is_catalog = True

    text_lower = text.lower()
    if any(k in text_lower for k in catalog_keywords):
        is_catalog = True

    if has_course_pdf:
        link_score = 1.0
    elif has_pdf and is_catalog:
        link_score = 0.8
    elif is_catalog:
        link_score = 0.5
    elif has_pdf:
        link_score = 0.2
    else:
        link_score = 0.0

    return {
        "has_course_pdf_links": has_course_pdf,
        "pdf_links": pdf_urls,
        "link_score": link_score,
        "is_catalog": is_catalog,
    }


def extract_contextual_link_chunks(text: str, max_chunks: int = 15) -> list[str]:
    """
    Extracts short contextual fragments: anchor text + surrounding table row / line + nearest header.
    """
    lines = text.split("\n")
    current_header = ""
    snippets: list[str] = []

    target_keywords = ["pdf", "syllabus", "guía", "guia", "karta", "ficha", "ects", "insegnamento", "modul", "créditos", "crediti", "points"]

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            current_header = stripped
            continue

        line_lower = stripped.lower()
        if ("[" in stripped and "](" in stripped) or ("|" in stripped and any(k in line_lower for k in target_keywords)):
            if any(k in line_lower for k in target_keywords):
                snippet = f"{current_header}\n{stripped}".strip() if current_header else stripped
                if snippet not in snippets:
                    snippets.append(snippet)
                    if len(snippets) >= max_chunks:
                        break

    return snippets or [text[:1000]]


def split_by_headers(text: str) -> list[str]:
    text = re.sub(r'  (?=#)', '\n', text)
    text = "\n".join([line for line in text.split("\n") if line.strip()])
    raw_chunks = re.split(r'(?=^#{1,3}\s)', text, flags=re.MULTILINE)
    chunks = [c.strip() for c in raw_chunks if c.strip()]
    return chunks or [text]


def flatten_to_chunks(candidates: list[Candidate]) -> list[Candidate]:
    chunked = []
    for candidate in candidates:
        pieces = split_by_headers(candidate.text)
        for piece in pieces:
            chunked.append(type(candidate)(text=piece, url=candidate.url))
    return chunked


def run_embeddings(candidates: list[Candidate], query: Optional[str] = None, lang: str = "en", batch_size: int = 32) -> list[Candidate]:
    """
    Encodes candidates with the bi-encoder in batches and computes cosine similarity against query.
    Sets candidate.cosine_similarity and candidate.vector on each object.
    """
    if not candidates:
        return candidates

    if USE_FINETUNED:
        try:
            from .finetuned import get_finetuned
            vectors, sims = get_finetuned("e5_ft").embed([format_rerank_document(c) for c in candidates], query,
                                                         batch_size=min(batch_size, 16))
            for candidate, vec, sim in zip(candidates, vectors, sims):
                candidate.vector, candidate.cosine_similarity = vec, float(sim)
        except Exception as e:
            logger.error(f"Error in run_embeddings (e5_ft): {e}", exc_info=True)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return candidates

    query_text = query if query is not None else get_comparison_text(lang)

    try:
        logger.info(f"Running embeddings on {len(candidates)} candidates (lang={lang})")
        encoder = get_encoder("matching")
        query_vector = encoder.encode(query_text, is_query=True)

        candidates = encoder.encode_fragments(candidates, is_query=False, batch_size=batch_size)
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
        logger.error(f"Error in run_embeddings: {e}", exc_info=True)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return candidates


def format_rerank_document(candidate: Any, doc_format: str = "headings") -> str:
    """Builds the document representation for a candidate using build_doc (defaults to 'headings' on raw_md)."""
    raw_text = getattr(candidate, "raw_md", None) or getattr(candidate, "text", "") or ""
    url = getattr(candidate, "url", "") or ""
    return build_doc(candidate, raw_text, url, fmt=doc_format) or ""


def rerank(candidates: list[Any], query: Optional[str] = None, lang: str = "en", top_k: Optional[int] = RERANKER.get("top_k"), reranker_model: Optional[str] = None, doc_format: str = "headings", batch_size: int = 32, min_chars: int = 0) -> list[Any]:
    """
    Scores candidates with the cross-encoder (BGE FT when USE_FINETUNED, else the base reranker) and sets
    candidate.rerank_score (raw logit). With top_k, only the top_k candidates by cosine_similarity are scored.
    Page text: build_doc(fmt=doc_format) on raw_md (falls back to text).
    """

    if not candidates:
        return candidates

    if top_k is None:
        target = list(candidates)
    elif any(getattr(c, "cosine_similarity", None) is not None for c in candidates):
        target = sorted(
            candidates,
            key=lambda c: c.cosine_similarity if c.cosine_similarity is not None else float("-inf"),
            reverse=True,
        )[:top_k]
    else:
        target = list(candidates[:top_k])
    # the fine-tuned models were trained with the English query only
    query_text = query if query is not None else get_comparison_text("en" if USE_FINETUNED else lang)

    try:
        model_name = "bge_ft" if USE_FINETUNED else (reranker_model or ACTIVE_RERANKER)
        reranker = None if USE_FINETUNED else get_reranker(model_name)
        valid_cands = []
        documents = []
        for c in target:
            raw_text = getattr(c, "raw_md", None) or getattr(c, "text", "") or ""
            doc = format_rerank_document(c, doc_format=doc_format) if len(raw_text.strip()) >= min_chars else None
            if doc and doc.strip():
                valid_cands.append(c)
                documents.append(doc)
            else:
                c.rerank_score = None

        if documents:
            logger.info(
                f"Reranking {len(documents)}/{len(target)} candidates with cross-encoder '{model_name}' "
                f"(doc_format={doc_format})"
            )
            if USE_FINETUNED:
                from .finetuned import get_finetuned
                scores = get_finetuned("bge_ft").score(documents, query_text, batch_size=min(batch_size, 16))
            else:
                scores = reranker.predict(query=query_text, documents=documents, batch_size=batch_size)
            for candidate, score in zip(valid_cands, scores):
                candidate.rerank_score = float(score) if score is not None and not np.isnan(score) else None
    except Exception as e:
        logger.error(f"Error in rerank: {e}", exc_info=True)
        for c in target:
            c.rerank_score = None
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return candidates
