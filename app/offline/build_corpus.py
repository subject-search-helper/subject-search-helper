
#uv run python -m app.offline.build_corpus
import json
import logging
import os
from datetime import datetime

from app import config
from app.crawler.crawler import Crawl
from app.crawler.helpers import host_of, now
from app.offline.corpus import Corpus
from app.paths import UNIVERSITY_LIST

logger = logging.getLogger(__name__)


def save_clusters(templates):
    '''
    Converts clusters to dictionary, to be saved in clusters.json.

    Args:
        templates (Dom_templates): Dataclass containing all information regarding clusters.

    Returns:
        dict: threshold, margin and statistics, links and centroid of each cluster
    '''
    return {"threshold": templates.threshold, "margin": templates.margin,
            "clusters": [{"id": i,
                            "num_all_links": len(cluster.all_links), "num_goals": len(cluster.goal_links),
                            "num_expanded": len(cluster.expanded), "num_ancestors": len(cluster.ancestor_links),
                            "links": sorted(cluster.all_links), "goals": sorted(cluster.goal_links),
                            "expanded": sorted(cluster.expanded), "ancestors": sorted(cluster.ancestor_links),
                            "centroid": dict(cluster.centroid)}
                            for i, cluster in enumerate(templates.clusters)]}


def build_corpus(og_link, run_id = None, beam=config.BEAM, max_depth=config.MAX_DEPTH, max_pages=config.MAX_RUN_PAGES, rerun=True,
                 rerun_pages=config.MAX_RERUN_PAGES, mode="fill", compress=True, domain_config="all", switch_language = True,
                 threshold = config.THRESHOLD, margin = config.MARGIN):
    '''
    Crawls one university site and saves visited pages, scores,
    clusters and run metadata to corpus.

    Args:
        og_link (str): url of root
        run_id (str, optional): Name of the run directory, created from start time if None. Defaults to None.
        beam (int, optional): Number of best candidates chosen as roots of next level in beam search. Defaults to config.BEAM.
        max_depth (int, optional): Maximum depth of crawled pages. Defaults to config.MAX_DEPTH.
        max_pages (int, optional): Maximum amount of pages to be fetched. Defaults to config.MAX_RUN_PAGES.
        rerun (bool, optional): If True, rerun is performed after first run. Defaults to True.
        rerun_pages (int, optional): Maximum amount of pages to be fetched in rerun. Defaults to config.MAX_RERUN_PAGES.
        mode (str, optional): "fill" - a page missing from the store is fetched by the crawler and saved,
        "offline" - only the store is used, a missing page comes back as a failure (no network). Defaults to "fill".
        compress (bool, optional): save new records as .json.gz, reading accepts both. Defaults to True.
        domain_config (str, optional): "all" - site domain with subdomains, "same_host" - site is not on different
        subdomain, "faculty_only" - site continues the same url as root. Defaults to "all".
        switch_language (bool, optional): If False, links to other language versions than root are rejected. Defaults to True.
        threshold (float, optional): Minimum cosine similarity for vector to be added to cluster. Defaults to config.THRESHOLD.
        margin (float, optional): Minimum value of Wilson upper bound to keep the cluster valid. Defaults to config.MARGIN.

    Returns:
        tuple[Corpus, Dom_templates, Crawl]: corpus of the run, templates created in first run and crawler object
    '''    
    host = host_of(og_link)
    started_at = now()
    if run_id is None:
        run_id =  datetime.fromisoformat(started_at).strftime("%Y-%m-%d_%H%M%S")
    logger.info(f"build corpus {host} (run {run_id}, rerun: {rerun}, mode: {mode})")
    corpus = Corpus(host, run_id, mode=mode, compress=compress)
    corpus.set_phase("run")
    crawl = Crawl(og_link, beam=beam, max_depth=max_depth, max_pages=max_pages, corpus=corpus,
                  domain_config=domain_config, switch_language=switch_language, threshold = threshold, margin = margin)
    templates = crawl.run()
    corpus.write_scores()
    corpus.write_ranking(candidate.key for candidate in crawl.all_candidates)
    clusters = {"first_run": save_clusters(templates)}
    templates.plot.save(os.path.join(corpus.root, "clusters_first_run.pdf"), templates.clusters)
    stats = {"depth_reached": crawl.depth, "pages_scraped": crawl.pages_scraped, "stop_reason": crawl.stop_reason,
             "root_fetches": crawl.root_fetches}
    if rerun:
        corpus.set_phase("rerun")
        goal_pages, goal_pdfs = crawl.rerun(templates, max_pages=rerun_pages)
        corpus.write_scores()
        clusters["rerun_done"] = save_clusters(templates)
        templates.plot.save(os.path.join(corpus.root, "clusters_rerun.pdf"), templates.clusters)
        stats["rerun"] = {"max_pages": rerun_pages, "depth_reached": crawl.depth,
                          "pages_scraped": crawl.pages_scraped, "stop_reason": crawl.stop_reason,
                          "goal_pages": len(goal_pages), "goal_pdfs": len(goal_pdfs),
                          "root_fetches": crawl.root_fetches}
    corpus.write_run_metadata({
        "og_link": og_link, "run_id": run_id, "started_at": started_at, "finished_at": now(),
        "beam": beam, "max_depth": max_depth, "max_pages": max_pages, "domain_config": domain_config, **stats,
        "language": crawl.url_filter.domain,
        "run_config": crawl.analysis.config.dump(),
        "threshold": threshold,
        "margin" : margin,
        "switch_language": switch_language
    })
    with open(os.path.join(corpus.root, "clusters.json"), "w", encoding="utf-8") as f:
        json.dump(clusters, f, ensure_ascii=False, indent=2, default=str)

    logger.info(f"{host}: {corpus.counters()}, finished in "
                f"{datetime.fromisoformat(now()) - datetime.fromisoformat(started_at)}")
    return corpus, templates, crawl


def build_bfs_corpus(og_link: str, max_depth: int = 2, max_pages: int = 10**9, run_id: str | None = None,
                     domain_config: str = "all", switch_language: bool = False) -> tuple[Corpus, "Bfs_crawl"]:
    '''
    Crawls one university site with BFS (every page of a level is expanded, without ranking and goal limit)
    and saves visited pages, scores and run metadata to corpus. Used as reference run in benchmarks.

    Args:
        og_link (str): url of root
        max_depth (int, optional): Maximum depth of crawled pages. Defaults to 2.
        max_pages (int, optional): Maximum amount of pages to be fetched, only html pages of a level are cut,
        pdfs are always downloaded. Defaults to 10**9.
        run_id (str | None, optional): Name of the run directory, created from start time and max depth if None. Defaults to None.
        domain_config (str, optional): "all" - site domain with subdomains, "same_host" - site is not on different
        subdomain, "faculty_only" - site continues the same url as root. Defaults to "all".
        switch_language (bool, optional): If False, links to other language versions than root are rejected. Defaults to False.

    Returns:
        tuple[Corpus, Bfs_crawl]: corpus of the run and crawler object
    '''
    host = host_of(og_link)
    started_at = now()
    if run_id is None:
        run_id = f"{datetime.fromisoformat(started_at).strftime('%Y-%m-%d_%H%M%S')}_bfs_L{max_depth}"
    corpus = Corpus(host, run_id)
    corpus.set_phase("run")
    from app.benchmarks.bfs import Bfs_crawl
    crawl = Bfs_crawl(og_link, max_depth=max_depth, max_pages=max_pages, corpus=corpus,
                      domain_config=domain_config, switch_language=switch_language)
    crawl.run()
    corpus.write_scores()
    corpus.write_run_metadata({
        "og_link": og_link, "run_id": run_id, "variant": "bfs", "started_at": started_at, "finished_at": now(),
        "beam": None, "max_depth": max_depth, "max_pages": max_pages, "domain_config": domain_config,
        "switch_language": switch_language, "depth_reached": crawl.depth, "pages_scraped": crawl.pages_scraped,
        "stop_reason": crawl.stop_reason, "root_fetches": crawl.root_fetches, "goals": crawl.goals_found,
        "language": crawl.url_filter.domain, "run_config": crawl.analysis.config.dump(),
        "threshold": None, "margin": None
    })
    logger.info(f"{host}: bfs run {run_id} saved in {corpus.root}, {corpus.counters()}, finished in "
                f"{datetime.fromisoformat(now()) - datetime.fromisoformat(started_at)}")
    return corpus, crawl


# UNIVERSITIES = [
#     # "https://www.pg.edu.pl/",
#     "https://www.uah.es/en/estudios/estudios-oficiales/grados/",
#     "https://tiss.tuwien.ac.at/curriculum/studyCodes.xhtml?dswid=8593&dsrid=898",
#     # TODO: uzupelnic partnerami z lista_umow_erasmus.pdf
# ]


if __name__ == '__main__':
    with open(UNIVERSITY_LIST, "r", encoding="utf-8") as file:
        UNIVERSITIES = [uni["link"] for uni in json.load(file)]
    logger.info(f"{len(UNIVERSITIES)} universities to crawl")
    for i, og_link in enumerate(UNIVERSITIES, 1):
        logger.info(f"=== [{i}/{len(UNIVERSITIES)}] {og_link} ===")
        corpus, templates, crawl = build_corpus(og_link)
        if corpus.visits:
            corpus.export_labels()
