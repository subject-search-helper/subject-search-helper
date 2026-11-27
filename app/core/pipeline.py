'''Startin point of teh web search and grading'''
#uv run python -m app.core.pipeline

#Z frontendem:
#uv run uvicorn app.web.server:app --port 8001

#Przy zmianach w kodzie 
#uv run uvicorn app.web.server:app --reload --port 8001

import gc
import os
import sys
import re
import json
import random
import asyncio
import argparse
import logging
import time
import numpy as np
from urllib.parse import urlparse, parse_qsl
from dataclasses import dataclass, field, asdict, replace
from typing import Optional
from collections import Counter, defaultdict
from app import logging_config
from app.crawler.crawler import Crawl, SCRAPER_DIR
from app.crawler.helpers import host_of, normalize, url_key, is_pdf, now
from app.crawler.crawler_tests import build_corpus, export_labels
from app.scraper.extract_course_data import link_extract_data, save_result, MODEL_PATH, PAGES_DIR, RESULT_DIR
from app.embeddings.run_embeddings import run_embeddings, rerank
from app.embeddings.finetuned import get_finetuned
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import app.config as config
from app.llm.server import LlmServer
from app.llm.download import wait_for_vram
from app.matching import catalog, matcher
import torch

logger = logging.getLogger("app.core.pipeline")

CATALOG_DIR = config.ROOT / "app" / "data" / "catalogs"
EXTRACT_MODEL = os.environ.get("EXTRACT_MODEL", str(config.ROOT / "models" / "sgai-qwen3-1.7b"))
#VRAM do zmiany, to jest dla mojego 4 GB VRAM
MATCH_VRAM_MIB = 3700

def pipeline(domains, students, save_crawl = True, skip_gpu = False, domain_config = "all", on_stage = None, switch_language = False):
    """Crawl the domains, extract course data, build catalogues and return the best matches for the student course."""
    logger.info("Pipeline: %d domain(s) %s, %d student course(s)", len(domains), [host_of(d) for d in domains], len(students))
    gpu = torch.cuda.is_available()
    if not gpu and not skip_gpu:
        raise RuntimeError("No CUDA GPU found, run with --skip-gpu to crawl only")
    times = {}
    if on_stage:
        on_stage("crawl")
    start = time.monotonic()
    found = crawl_all(domains, save_crawl, domain_config, switch_language)
    if not gpu:
        logger.warning("No CUDA GPU, extraction and matching skipped; crawl saved in %s",
                       os.path.join(SCRAPER_DIR, "corpus"))
        return {}
    times["crawl"] = time.monotonic() - start
    if on_stage:
        on_stage("extract")
    start = time.monotonic()
    extract_all(found)
    times["extract"] = time.monotonic() - start
    if on_stage:
        on_stage("catalogue")
    start = time.monotonic()
    catalogs = {domain: build_catalog(domain, pages) for domain, pages in found.items()}
    times["catalogue"] = time.monotonic() - start
    if on_stage:
        on_stage("match")
    start = time.monotonic()
    results = match_all(catalogs, students)
    times["match"] = time.monotonic() - start
    logger.info("Pipeline done: %s", ", ".join(f"{k} {v:.0f} s" for k, v in times.items()))
    return results


def crawl_all(domains, save_crawl = True, domain_config = "all", switch_language = False):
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
    if os.environ.get("CARD_LLM", "").lower() == "off":
        logger.info("LLM for checking subject cards: off")
    else:
        logger.info("LLM for checking subject cards: on (%s)", config.CARD_JUDGE_MODEL)
    try:
        return {domain: domain_handle(domain, save_crawl, config, switch_language) for domain, config in domains.items()}
    finally:
        server.stop()


def domain_handle(og_link, save_crawl = True, domain_config = "all", switch_language = False):
    """Crawl one domain and return its goal pages and PDFs.
    domain_config: all - all domains and subdomains, same_host - staying on same subdomain or faculty_only - staying on the same path."""
    start = time.monotonic()
    if save_crawl:
        corpus, templates, crawl = build_corpus(og_link, beam = 2, max_depth = 5, max_pages = 300, rerun = True, rerun_pages= 500, compress = False,
                                                domain_config = domain_config, switch_language = switch_language)
        if corpus.saved:
            try:
                export_labels(corpus.host, run=corpus.run_id)
            except ValueError as e:     #no crawl ranking (first run without candidates)
                logger.warning("Labels not exported for %s: %s", corpus.host, e)
        pages = crawl.goal_pages
        pdfs = [pdf for pdf in crawl.all_pdfs if pdf.score == 2]
        goal_pages = pdfs + pages
    else:
        crawl = Crawl(og_link, beam = 2, max_depth= 5, max_pages= 300, domain_config = domain_config, switch_language = switch_language)
        templates = crawl.run()
        pages, pdfs = crawl.rerun(templates, max_pages=500)
        goal_pages = pages + pdfs
    logger.info("%s: %d goal pages (%d HTML, %d PDF) in %.0f s", host_of(og_link), len(goal_pages), len(pages), len(pdfs), time.monotonic() - start)

    def to_json(c):
        d = asdict(c)
        if "vector" in d:
            d["vector"] = c.vector.tolist() if c.vector is not None else None
        return d

    host = host_of(og_link)
    path = os.path.join(SCRAPER_DIR, "crawls", host)
    os.makedirs(path, exist_ok = True)
    goal_path = os.path.join(path, f"goal_pages_{host}.json")
    with open(goal_path, "w", encoding="utf-8") as f:
        json.dump([to_json(g) for g in goal_pages], f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    logger.debug("Goal pages saved to %s", goal_path)
    return goal_pages


def extract(goal_pages, tokenizer = None, model = None):
    """Extract course data from each goal page, or save an error when there is no model, return the number of failed pages."""
    failed = 0
    if model is not None and tokenizer is not None:
        for page in goal_pages:
            short = replace(page, raw_md = (page.raw_md or "")[:6000])
            try:
                link_extract_data(short, model, tokenizer)
            except torch.OutOfMemoryError:
                logger.warning("Out of memory while extracting %s", page.url)
                torch.cuda.empty_cache()
                save_result(page, {"url": page.url, "error": "out of memory", "raw_md": page.raw_md})
                failed += 1
    else:
        for page in goal_pages:
            save_result(page, {"url": page.url, "error": "model not loaded", "raw_md": page.raw_md})
            failed += 1
    return failed


def extract_all(found):
    """Load the extraction model, extract data for all domains and free the GPU."""
    sys.stdout.reconfigure(encoding = "utf-8", errors = "replace")
    get_finetuned.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    start = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(EXTRACT_MODEL)
        model = AutoModelForCausalLM.from_pretrained(EXTRACT_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
        logger.info("Extraction model loaded in %.1f s", time.monotonic() - start)
    except Exception as e:
        logger.error("Extraction model not loaded (%s), data extraction skipped: %r", EXTRACT_MODEL, e)
        tokenizer = None
        model = None

    start = time.monotonic()
    total = 0
    failed = 0
    for goal_pages in found.values():
        total += len(goal_pages)
        failed += extract(goal_pages, tokenizer, model)
    logger.info("Extraction: %d pages, %d failed (out of memory or no model) in %.0f s", total, failed, time.monotonic() - start)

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
    path = CATALOG_DIR / f"{host_of(domain)}.jsonl"
    catalog.save(courses, path)
    logger.info("Catalogue %s: %d courses", path, len(courses))
    return courses


def match_all(catalogs, students):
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

    try:
        with LlmServer(models_max = 2) as server:
            server.load(config.EMB_MODEL)
            server.load(config.RER_MODEL)
            for domain, courses in catalogs.items():
                logger.info("Matching with %s", domain)
                results[domain] = {}
                for student in students:
                    start = time.monotonic()
                    query = f"{student['title']}. {student['description']}"
                    best = matcher.match(query, courses, term = student.get("term"))
                    results[domain][student["title"]] = best
                    logger.info("%s -> %s", student["title"], [c.title for c in best])
                    for i, c in enumerate(best, 1):
                        logger.info("%d. %s | %s", i, c.title, c.url)
                    logger.info("Matching %s: %.0f s", host_of(domain), time.monotonic() - start)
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
    


    students = [student]
    results = pipeline(domains, students, save_crawl = True, skip_gpu = skip_gpu, domain_config = domain_config, switch_language = switch_language)
    for domain, per_student in results.items():
        for title, best in per_student.items():
            print(domain, title, [(c.title, c.ects, c.url) for c in best])