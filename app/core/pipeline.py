'''Startin point of teh web search and grading'''
#uv run python -m app.core.pipeline
import gc
import json
import logging
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from urllib.parse import urlparse, parse_qsl
from dataclasses import dataclass, field, asdict, replace
from typing import Optional
from collections import Counter, defaultdict
from app import logging_config
from app.crawler.crawler import Crawl, SCRAPER_DIR
from app.crawler.helpers import host_of, normalize, url_key, is_pdf, now
from app.scraper.extract_course_data import link_extract_data, save_result, MODEL_PATH, PAGES_DIR, RESULT_DIR
from app.embeddings.finetuned import get_finetuned
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import app.config as config
from app.llm.server import LlmServer
from app.llm.download import wait_for_vram
from app.matching import catalog, matcher
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app import config
from app.crawler.crawler import Crawl
from app.crawler.helpers import host_of
from app.embeddings.finetuned import get_finetuned
from app.llm.download import wait_for_vram
from app.llm.server import LlmServer
from app.matching import catalog, matcher
from app.paths import CATALOG_DIR, CORPUS_DIR, EXTRACT_MODEL, GOAL_PAGES_FILE, RESULT_DIR
from app.scraper.extract_course_data import (
    link_extract_data,
    save_result,
)

logger = logging.getLogger("app.core.pipeline")

#VRAM do zmiany, to jest dla mojego 4 GB VRAM
MATCH_VRAM_MIB = 3500

def pipeline(domains, student, save_crawl = False, skip_gpu = False, domain_config = "all", switch_language = False,
             beam = config.BEAM, threshold = config.THRESHOLD, margin = config.MARGIN, max_depth = config.MAX_DEPTH,
             rerun_pages = config.MAX_RERUN_PAGES, on_stage = None):
    """Crawl the domains, extract course data, build catalogues and return the best matches for the student course.
    on_stage is an optional callback called with crawl, extract, catalogue and match when each stage starts."""
    def stage(name):
        if on_stage:
            on_stage(name)
    gpu = torch.cuda.is_available()
    if not gpu and not skip_gpu:
        raise RuntimeError("No CUDA GPU found, run with --skip-gpu to crawl only")
    stage("crawl")
    found = crawl_all(domains, save_crawl, domain_config, switch_language, beam, threshold, margin, max_depth, rerun_pages)
    if not gpu:
        logger.warning("No CUDA GPU, extraction and matching skipped; crawl saved in %s", CORPUS_DIR)
        return {}
    stage("extract")
    extract_all(found)
    stage("catalogue")
    catalogs = {domain: build_catalog(domain, pages) for domain, pages in found.items()}
    stage("match")
    return match_all(catalogs, student)


def crawl_all(domains, save_crawl = True, domain_config = "all", switch_language = False,
              beam = config.BEAM, threshold = config.THRESHOLD, margin = config.MARGIN, max_depth = config.MAX_DEPTH,
              rerun_pages = config.MAX_RERUN_PAGES):
    """Crawl all domains with the card judge on the LLM server, return goal pages per domain."""
    if not isinstance(domains, dict):
        domains = {domain: domain_config for domain in domains}
    server = LlmServer()
    if os.environ.get("CARD_LLM", "").lower() != "off":
        try:
            server.start()
            server.load(config.CARD_JUDGE_MODEL)
        except (RuntimeError, TimeoutError) as e:
            logger.warning("LLM not available, heuristics only: %s", e)
            os.environ["CARD_LLM"] = "off"
    try:
        return {domain: domain_handle(domain, save_crawl, config, switch_language, beam, threshold, margin, max_depth, rerun_pages) for domain, config in domains.items()}
    finally:
        server.stop()


def domain_handle(og_link, save_crawl = True, domain_config = "all", switch_language = False,
                  beam = config.BEAM, threshold = config.THRESHOLD, margin = config.MARGIN, max_depth = config.MAX_DEPTH,
                  rerun_pages = config.MAX_RERUN_PAGES):
    """Crawl one domain and return its goal pages and PDFs.
    domain_config: all - all domains and subdomains, same_host - staying on same subdomain or faculty_only - staying on the same path."""
    if save_crawl:
        from app.offline.build_corpus import build_corpus
        corpus, templates, crawl = build_corpus(og_link, beam = beam, max_depth = max_depth, max_pages = config.MAX_RUN_PAGES, rerun = True, rerun_pages= rerun_pages, compress = False,
                                                domain_config = domain_config, switch_language = switch_language, run_id = None,
                                                threshold = threshold, margin = margin)
        # if corpus.saved:
        #     try:
        #         export_labels(corpus.host, run=corpus.run_id)
        #     except ValueError as e:     #no crawl ranking (first run without candidates)
        #         logger.warning("Labels not exported for %s: %s", corpus.host, e)
        pages = crawl.goal_pages
        pdfs = [pdf for pdf in crawl.all_pdfs if pdf.score == 2]
        goal_pages = pdfs + pages
    else:
        crawl = Crawl(og_link, beam = beam, max_depth= max_depth, max_pages= config.MAX_RUN_PAGES, domain_config = domain_config, switch_language = switch_language,
                      threshold = threshold, margin = margin)
        templates = crawl.run()
        pages, pdfs = crawl.rerun(templates, max_pages=rerun_pages)
        goal_pages = pages + pdfs

    # def to_json(c):
    #     d = asdict(c)
    #     if "vector" in d:
    #         d["vector"] = c.vector.tolist() if c.vector is not None else None
    #     return d

    # #ogarnac per domena
    # with open(GOAL_PAGES_FILE, "w", encoding="utf-8") as f:
    #     json.dump([to_json(g) for g in goal_pages], f, ensure_ascii=False, indent=2,
    #               default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    return goal_pages


def extract(goal_pages, tokenizer = None, model = None):
    """Extract course data from each goal page, or save an error when there is no model."""
    if model is not None and tokenizer is not None:
        for page in goal_pages:
            short = replace(page, raw_md = (page.raw_md or "")[:6000])
            try:
                link_extract_data(short, model, tokenizer)
            except torch.OutOfMemoryError:
                logger.warning("Out of memory while extracting %s", page.url)
                torch.cuda.empty_cache()
                save_result(page, {"url": page.url, "error": "out of memory", "raw_md": page.raw_md})
    else:
        for page in goal_pages:
            save_result(page, {"url": page.url, "error": "model not loaded", "raw_md": page.raw_md})


def extract_all(found):
    """Load the extraction model, extract data for all domains and free the GPU."""
    sys.stdout.reconfigure(encoding = "utf-8", errors = "replace")
    get_finetuned.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    try:
        tokenizer = AutoTokenizer.from_pretrained(EXTRACT_MODEL)
        model = AutoModelForCausalLM.from_pretrained(EXTRACT_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    except Exception as e:
        logger.error("Extraction model not loaded (%s), data extraction skipped: %r", EXTRACT_MODEL, e)
        tokenizer = None
        model = None

    for goal_pages in found.values():
        extract(goal_pages, tokenizer, model)

    if model is not None:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def build_catalog(domain, goal_pages):
    """Build the course catalogue of one domain from the extraction results and save it."""
    courses = []
    for host in {host_of(page.url) for page in goal_pages}:
        courses += catalog.from_results(os.path.join(RESULT_DIR, host))
    if not courses:
        logger.warning("No courses extracted for %s", domain)
        return courses
    path = Path(CATALOG_DIR) / f"{host_of(domain)}.jsonl"
    catalog.save(courses, path)
    logger.info("Catalogue %s: %d courses", path, len(courses))
    return courses


def match_all(catalogs, student):
    """Match the student course with each catalogue and return the best courses per domain."""
    results = {}
    catalogs = {domain: courses for domain, courses in catalogs.items() if courses}
    if not catalogs:
        logger.warning("No courses to match")
        return results
    gc.collect()
    torch.cuda.empty_cache()
    if not wait_for_vram(MATCH_VRAM_MIB):
        logger.error("Matching skipped, catalogues are saved and can be matched later")
        return results
    query = f"{student['title']}. {student['description']}"
    try:
        with LlmServer(models_max = 2) as server:
            server.load(config.EMB_MODEL)
            server.load(config.RER_MODEL)
            for domain, courses in catalogs.items():
                logger.info("Matching with %s", domain)
                results[domain] = matcher.match(query, courses, term = student.get("term"))
                logger.info("%s -> %s", student["title"], [c.title for c in results[domain]])
    except (RuntimeError, TimeoutError) as e:
        logger.error("Matching failed: %s", e)
    return results


if __name__ == '__main__':
    domains = ["https://tiss.tuwien.ac.at/curriculum/studyCodes.xhtml?dswid=8593&dsrid=898" ]
    # with open("app/data/university_list_train.json", "r", encoding="utf-8") as file:
    #     UNIVERSITIES = [uni["link"] for uni in json.load(file)]
    #     domains = UNIVERSITIES
    student = {"title": "Analiza matematyczna I", 
         "term": "winter", 
         "ects": 6.0, 
         "description": """Całka nieoznaczona, własności. Metody całkowania. Całkowanie przez części i przez podstawienie.
            Całkowanie funkcji wymiernych. Całkowanie funkcji trygonometrycznych. Całkowanie funkcji
            niewymiernych. Metody obliczania całek oznaczonych. Zastosowania całek oznaczonych. Całki
            niewłaściwe. Zastosowania całek niewłaściwych. Funkcje wielu zmiennych. Definicja, przykłady. Granica
            funkcji wielu zmiennych. Pochodne cząstkowe. Ekstrema funkcji dwóch zmiennych. Całka podwójna po
            prostokącie i obszarze normalnym. Zamiana zmiennych w całce podwójnej. Zastosowania całek
            podwójnych. Całka potrójna po prostopadłościanie i obszarze normalnym. Zamiana zmiennych w całce
            potrójnej. Zastosowania całek potrójnych. Funkcja zespolona zmiennej zespolonej. Różniczkowalność
            funkcji zespolonej. Warunki Cauchy-Riemanna. Całkowanie funkcji zespolonych. Transformata Laplace`a."""
    }

    args = sys.argv[1:] + ["", "", ""]
    gpu_config = args[0]
    skip_gpu = False
    switch_language = False
    if gpu_config == "skip":
        skip_gpu = True
    domain_config = args[1]
    if domain_config not in ("same_host", "faculty_only"):
        domain_config = "all"
    switch_language = args[2]
    if switch_language == "switch":
        switch_language = True
    
    save_crawl = False
    results = pipeline(domains, student, save_crawl = save_crawl, skip_gpu = skip_gpu, domain_config = domain_config, switch_language = switch_language)
