import sys
import os
from datetime import datetime
from app.crawler.val_data import load_labels, BFS_DIR, TESTS_DIR
from app.benchmarks.helpers import RESULTS_DIR
from app.crawler.crawler_tests import *
from app.crawler.goal_template import dom_templates
from app.crawler.cluster_plot import ClusterPlot

def run_no_first(og_link, beam=5, max_depth=5, max_pages=500, rerun_pages=15000, freeze=True, compress=False):
    host = host_of(og_link)
    started_at = now()
    clusters = defaultdict(list)
    run_id = datetime.fromisoformat(started_at).strftime("%Y-%m-%d_%H%M%S")
    corpus = Corpus(host, run_id, enabled=freeze, compress=compress)

    crawl = Crawl(og_link, beam=beam, max_depth=max_depth, max_pages=max_pages, corpus=corpus)
    templates = dom_templates([], plot=ClusterPlot(live=False))
    stats = {}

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
        "beam": beam, "max_depth": max_depth, "max_pages": max_pages, **stats,
        "language": crawl.url_filter.language,
        "run_config": crawl.analysis.config.dump(),
    })
    with open(os.path.join(corpus.root, "clusters.json"), "w", encoding="utf-8") as f:
        json.dump(clusters, f, ensure_ascii=False, indent=2, default=str)

    print(f"frozen websides: {corpus.saved}")
    export_labels(host, run=run_id)
    return corpus, templates, crawl

if __name__ == '__main__':
    links = sys.argv[1:] or ["https://ects.pg.edu.pl/"]
    for og_link in links:
        print(f"\n=== {og_link} ===")
        run_no_first(og_link)