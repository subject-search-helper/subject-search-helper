
import argparse
import gc
import logging
import os
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import torch
from app import config
from app.config import MATCH_VRAM_MIB
from app.crawler.crawler import Crawl
from app.crawler.data_types import Page_candidate, Pdf_candidate
from app.crawler.helpers import host_of
from app.embeddings.finetuned import get_finetuned
from app.llm.download import wait_for_vram
from app.llm.server import LlmServer
from app.matching import catalog, matcher
from app.matching.catalog import Course
from app.paths import CATALOG_DIR, RESULT_DIR
from app.scraper.extract_course_data import link_extract_data, save_result

logger = logging.getLogger("app.core.pipeline")


def pipeline(domains: list[str] | dict[str, str], students: list[dict], save_crawl: bool = False, skip_gpu: bool = False,
             domain_config: str = "all", switch_language: bool = False, beam: int = config.BEAM,
             threshold: float = config.THRESHOLD, margin: float = config.MARGIN, max_depth: int = config.MAX_DEPTH,
             rerun_pages: int = config.MAX_RERUN_PAGES,
             on_stage: Callable[[str], None] | None = None) -> dict[str, dict[str, list[Course]]]:
    '''
    Crawl the domains, extract course data, build catalogues and return the best matches for the student courses.
    on_stage is an optional callback called with crawl, extract, catalogue and match when each stage starts.

    Args:
        domains (list[str] | dict[str, str]): links to crawl, or a dict of link to its domain_config
        students (list[dict]): student courses, each with "title", "description" and optionally "term"
        save_crawl (bool, optional): turns on saving of crawl data. Defaults to False.
        skip_gpu (bool, optional): debug option, without a GPU only crawl instead of raising an error. Defaults to False.
        domain_config (str, optional): "all", "same_host" or "faculty_only" - how far the crawl can move from the root link,
        ignored when domains is a dict. Defaults to "all".
        switch_language (bool, optional): True if switch between language versions of site is needed. Defaults to False.
        beam (int, optional): size of beam for beam search. Defaults to config.BEAM.
        threshold (float, optional): minimum cosine similarity needed for vector to be added to cluster. Defaults to config.THRESHOLD.
        margin (float, optional): minimum Wilson upper bound to keep the cluster valid. Defaults to config.MARGIN.
        max_depth (int, optional): max depth of crawl. Defaults to config.MAX_DEPTH.
        rerun_pages (int, optional): maximum amount of sites visited during rerun. Defaults to config.MAX_RERUN_PAGES.
        on_stage (Callable[[str], None], optional): called with the stage name when each stage starts,
        used by the GUI. Defaults to None.

    Raises:
        RuntimeError: no CUDA GPU is detected and skip_gpu is False

    Returns:
        dict[str, dict[str, list[Course]]]: best courses per domain and student course title,
        empty when there is no GPU or matching was not possible
    '''

    def stage(name: str) -> None:
        '''Pass the stage name to on_stage, if it was given.

        Args:
            name (str): "crawl", "extract", "catalogue" or "match"
        '''
        if on_stage:
            on_stage(name)
    gpu = torch.cuda.is_available()
    if not gpu and not skip_gpu:
        raise RuntimeError("No CUDA GPU found, run with --skip-gpu to crawl only")
    stage("crawl")
    found = crawl_all(domains, save_crawl, domain_config, switch_language, beam, threshold, margin, max_depth, rerun_pages)
    if not gpu:
        logger.warning("No CUDA GPU, extraction and matching skipped")
        return {}
    stage("extract")
    extract_all(found)
    stage("catalogue")
    catalogs = {domain: build_catalog(domain, pages) for domain, pages in found.items()}
    stage("match")
    return match_all(catalogs, students)


def crawl_all(domains: list[str] | dict[str, str], save_crawl: bool = True, domain_config: str = "all",
              switch_language: bool = False, beam: int = config.BEAM, threshold: float = config.THRESHOLD,
              margin: float = config.MARGIN, max_depth: int = config.MAX_DEPTH,
              rerun_pages: int = config.MAX_RERUN_PAGES) -> dict[str, list[Page_candidate | Pdf_candidate]]:
    '''
    Crawl all domains with the card judge on the LLM server, return goal pages per domain.

    Args:
        domains (list[str] | dict[str, str]): links to crawl, or a dict of link to its domain_config
        save_crawl (bool, optional): turns on saving of crawl data. Defaults to True.
        domain_config (str, optional): "all", "same_host" or "faculty_only", ignored when domains is a dict. Defaults to "all".
        switch_language (bool, optional): True if switch between language versions of site is needed. Defaults to False.
        beam (int, optional): size of beam for beam search. Defaults to config.BEAM.
        threshold (float, optional): minimum cosine similarity needed for vector to be added to cluster. Defaults to config.THRESHOLD.
        margin (float, optional): minimum Wilson upper bound to keep the cluster valid. Defaults to config.MARGIN.
        max_depth (int, optional): max depth of crawl. Defaults to config.MAX_DEPTH.
        rerun_pages (int, optional): maximum amount of sites visited during rerun. Defaults to config.MAX_RERUN_PAGES.

    Returns:
        dict[str, list[Page_candidate | Pdf_candidate]]: goal pages and PDFs for each domain
    '''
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


def domain_handle(og_link: str, save_crawl: bool = True, domain_config: str = "all", switch_language: bool = False,
                  beam: int = config.BEAM, threshold: float = config.THRESHOLD, margin: float = config.MARGIN,
                  max_depth: int = config.MAX_DEPTH,
                  rerun_pages: int = config.MAX_RERUN_PAGES) -> list[Page_candidate | Pdf_candidate]:
    '''
    Crawl one domain and return its goal pages and PDFs.

    Args:
        og_link (str): url of root
        save_crawl (bool, optional): turns on saving of crawl data. Defaults to True.
        domain_config (str, optional): "all" - site domain with subdomains, "same_host" - staying on the same subdomain,
        "faculty_only" - staying on the same path as the root. Defaults to "all".
        switch_language (bool, optional): True if switch between language versions of site is needed. Defaults to False.
        beam (int, optional): size of beam for beam search. Defaults to config.BEAM.
        threshold (float, optional): minimum cosine similarity needed for vector to be added to cluster. Defaults to config.THRESHOLD.
        margin (float, optional): minimum Wilson upper bound to keep the cluster valid. Defaults to config.MARGIN.
        max_depth (int, optional): max depth of crawl. Defaults to config.MAX_DEPTH.
        rerun_pages (int, optional): maximum amount of sites visited during rerun. Defaults to config.MAX_RERUN_PAGES.

    Returns:
        list[Page_candidate | Pdf_candidate]: goal pages and PDFs
    '''

    if save_crawl:
        from app.offline.build_corpus import build_corpus
        corpus, templates, crawl = build_corpus(og_link, beam = beam, max_depth = max_depth, max_pages = config.MAX_RUN_PAGES, rerun = True, rerun_pages= rerun_pages, compress = False,
                                                domain_config = domain_config, switch_language = switch_language, run_id = None,
                                                threshold = threshold, margin = margin)

        pages = crawl.goal_pages
        pdfs = [pdf for pdf in crawl.all_pdfs if pdf.score == 2]
        goal_pages = pdfs + pages
    else:
        crawl = Crawl(og_link, beam = beam, max_depth= max_depth, max_pages= config.MAX_RUN_PAGES, domain_config = domain_config, switch_language = switch_language,
                      threshold = threshold, margin = margin)
        templates = crawl.run()
        pages, pdfs = crawl.rerun(templates, max_pages=rerun_pages)
        goal_pages = pages + pdfs

    return goal_pages


def extract(goal_pages: list[Page_candidate | Pdf_candidate], loaded: bool = True) -> None:
    '''
    Extract course data from each goal page with the model on the LLM server, or save an error when the model is not loaded.

    Args:
        goal_pages (list[Page_candidate | Pdf_candidate]): goal pages and PDFs of one domain
        loaded (bool, optional): True if extraction model loaded successfully. Defaults to True.
    '''

    if loaded:
        for page in goal_pages:
            short = replace(page, raw_md = (page.raw_md or "")[:6000])
            try:
                link_extract_data(short)
            except RuntimeError as e:
                logger.warning("Extraction failed for %s: %s", page.url, e)
                save_result(page, {"url": page.url, "error": str(e), "raw_md": page.raw_md})
    else:
        for page in goal_pages:
            save_result(page, {"url": page.url, "error": "model not loaded", "raw_md": page.raw_md})


def extract_all(found: dict[str, list[Page_candidate | Pdf_candidate]]) -> None:
    '''
    Load the extraction model on the LLM server, extract data for all domains and stop the server.

    Args:
        found (dict[str, list[Page_candidate | Pdf_candidate]]): goal pages and PDFs for each domain
    '''
    sys.stdout.reconfigure(encoding = "utf-8", errors = "replace")
    get_finetuned.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    server = LlmServer()
    try:
        server.start()
        server.load(config.EXTRACT_MODEL)
        loaded = True
    except (RuntimeError, TimeoutError) as e:
        logger.error("Extraction model %s not loaded, data extraction skipped: %s", config.EXTRACT_MODEL, e)
        loaded = False
    try:
        for goal_pages in found.values():
            extract(goal_pages, loaded)
    finally:
        server.stop()


def build_catalog(domain: str, goal_pages: list[Page_candidate | Pdf_candidate]) -> list[Course]:
    '''
    Build the course catalogue of one domain from the extraction results and save it.

    Args:
        domain (str): link of the domain, its host names the catalogue file
        goal_pages (list[Page_candidate | Pdf_candidate]): goal pages and PDFs, their hosts say which results to read

    Returns:
        list[Course]: courses of the catalogue, empty when nothing was extracted (then no file is saved)
    '''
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


def match_all(catalogs: dict[str, list[Course]], students: list[dict]) -> dict[str, dict[str, list[Course]]]:
    '''
    Match each student course with each catalogue and return the best courses per domain and student course title.

    Args:
        catalogs (dict[str, list[Course]]): catalogue of courses for each domain
        students (list[dict]): student courses, each with "title", "description" and optionally "term"

    Returns:
        dict[str, dict[str, list[Course]]]: best courses per domain and student course title,
        empty or partial when there is nothing to match, not enough VRAM or matching failed
    '''
    results = {}
    catalogs = {domain: courses for domain, courses in catalogs.items() if courses}
    if not catalogs:
        logger.warning("No courses to match")
        return results
    gc.collect()
    torch.cuda.empty_cache()
    if not wait_for_vram(config.MATCH_VRAM_MIB):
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
                    query = f"{student['title']}. {student['description']}"
                    results[domain][student["title"]] = matcher.match(query, courses, term = student.get("term"))
                    logger.info("%s -> %s", student["title"], [c.title for c in results[domain][student["title"]]])
    except (RuntimeError, TimeoutError) as e:
        logger.error("Matching failed: %s", e)
    return results


if __name__ == '__main__':
    domains = ["https://tiss.tuwien.ac.at/curriculum/studyCodes.xhtml?dswid=8593&dsrid=898" ]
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

    parser = argparse.ArgumentParser()
    parser.add_argument("--save_data", action = "store_true")
    parser.add_argument("--domain_config", choices = ("all", "same_host"), default = "all")
    parser.add_argument("--switch_language", action = "store_true")
    parser.add_argument("--beam", type = int, default = config.BEAM)
    parser.add_argument("--threshold", type = float, default = config.THRESHOLD)
    parser.add_argument("--margin", type = float, default = config.MARGIN)
    parser.add_argument("--max_depth", type = int, default = config.MAX_DEPTH)
    parser.add_argument("--rerun_pages", type = int, default = config.MAX_RERUN_PAGES)
    parser.add_argument("--skip_gpu", action = "store_true")
    args = parser.parse_args()
    
    results = pipeline(domains, [student], save_crawl = args.save_data, skip_gpu = args.skip_gpu, domain_config = args.domain_config, switch_language = args.switch_language,
                       beam= args.beam, threshold=args.threshold, margin = args.margin, max_depth= args.max_depth, rerun_pages= args.rerun_pages)
