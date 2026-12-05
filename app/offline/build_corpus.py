
#uv run python -m app.offline.build_corpus
import json
import logging
import os
from datetime import datetime
from app.crawler.utils import THRESHOLD, MARGIN

from app.crawler.crawler import Crawl
from app.crawler.helpers import host_of, now
from app.offline.corpus import Corpus

logger = logging.getLogger(__name__)


def save_clusters(templates):
    '''
    _summary_

    Args:
        templates (_type_): _description_

    Returns:
        _type_: _description_
    '''
    return {"threshold": templates.threshold, "margin": templates.margin,
            "clusters": [{"id": i,
                            "num_all_links": len(cluster.all_links), "num_goals": len(cluster.goal_links),
                            "num_expanded": len(cluster.expanded), "num_ancestors": len(cluster.ancestor_links),
                            "links": sorted(cluster.all_links), "goals": sorted(cluster.goal_links),
                            "expanded": sorted(cluster.expanded), "ancestors": sorted(cluster.ancestor_links),
                            "centroid": dict(cluster.centroid)}
                            for i, cluster in enumerate(templates.clusters)]}


def build_corpus(og_link, run_id = None, beam=5, max_depth=5, max_pages=500, rerun=True, rerun_pages=15000,
                 mode="fill", compress=True, domain_config="all", switch_language = True, threshold = THRESHOLD, margin = MARGIN):
    '''
    _summary_

    Args:
        og_link (_type_): _description_
        run_id (_type_, optional): _description_. Defaults to None.
        beam (int, optional): _description_. Defaults to 5.
        max_depth (int, optional): _description_. Defaults to 5.
        max_pages (int, optional): _description_. Defaults to 500.
        rerun (bool, optional): _description_. Defaults to True.
        rerun_pages (int, optional): _description_. Defaults to 15000.
        mode (str, optional): _description_. Defaults to "fill".
        compress (bool, optional): _description_. Defaults to True.
        domain_config (str, optional): _description_. Defaults to "all".
        switch_language (bool, optional): _description_. Defaults to True.
        threshold (_type_, optional): _description_. Defaults to THRESHOLD.
        margin (_type_, optional): _description_. Defaults to MARGIN.

    Returns:
        _type_: _description_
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
        "language": crawl.url_filter.language,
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


# UNIVERSITIES = [
#     # "https://www.pg.edu.pl/",
#     "https://www.uah.es/en/estudios/estudios-oficiales/grados/",
#     "https://tiss.tuwien.ac.at/curriculum/studyCodes.xhtml?dswid=8593&dsrid=898",
#     # TODO: uzupelnic partnerami z lista_umow_erasmus.pdf
# ]


if __name__ == '__main__':
    with open("app/data/university_list.json", "r", encoding="utf-8") as file:
        UNIVERSITIES = [uni["link"] for uni in json.load(file)]
    logger.info(f"{len(UNIVERSITIES)} universities to crawl")
    for i, og_link in enumerate(UNIVERSITIES, 1):
        logger.info(f"=== [{i}/{len(UNIVERSITIES)}] {og_link} ===")
        corpus, templates, crawl = build_corpus(og_link)
        if corpus.visits:
            corpus.export_labels()
