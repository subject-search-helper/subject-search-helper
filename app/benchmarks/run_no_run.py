import sys
import os
from datetime import datetime
from app.crawler.val_data import load_labels, LABELS_DIR, TESTS_DIR
from app.benchmarks.helpers import RESULTS_DIR, load_comparison
from app.crawler.val_data import BFS_DIR
from app.crawler.crawler_tests import *
from app.crawler.goal_template import dom_templates
from app.crawler.cluster_plot import ClusterPlot

NO_RUN_RUN_DIR = os.path.join(RESULTS_DIR, "no_run_run")
NO_RUN_RUN_LABELS_DIR = os.path.join(LABELS_DIR, "labels_no_first")

def run_no_first(og_link, beam=5, max_depth=5, max_pages=500, rerun_pages=5000, freeze=True, compress=False, domain_config = "all"):
    host = host_of(og_link)
    started_at = now()
    clusters = defaultdict(list)
    run_id = datetime.fromisoformat(started_at).strftime("%Y-%m-%d_%H%M%S")
    corpus = Corpus(host, run_id, enabled=freeze, compress=compress)

    crawl = Crawl(og_link, beam=beam, max_depth=max_depth, max_pages=max_pages, corpus=corpus, domain_config=domain_config)
    templates = dom_templates([], plot=ClusterPlot(live=False))
    stats = {}

    corpus.set_phase("rerun")
    try:
        crawl.rerun(templates, max_pages=rerun_pages)
    except BaseException as e:
        crawl.stop_reason = f"crashed: {e!r} (level {crawl.depth + 1}, pages {crawl.pages_scraped})"
        raise
    finally:
        goal_pdfs = [pdf for pdf in crawl.all_pdfs if pdf.score == 2]
        corpus.write_scores()
        clusters["rerun_done"] = save_clusters(templates)
        stats["rerun"] = {"max_pages": rerun_pages, "depth_reached": crawl.depth,
                            "pages_scraped": crawl.pages_scraped, "stop_reason": crawl.stop_reason,
                            "goal_pages": len(crawl.goal_pages), "goal_pdfs": len(goal_pdfs),
                            "root_fetches": crawl.root_fetches}
        corpus.write_run_metadata({
            "og_link": og_link, "run_id": run_id, "started_at": started_at, "finished_at": now(),
            "beam": beam, "max_depth": max_depth, "max_pages": max_pages, **stats, "domain_config": domain_config,
            "language": crawl.url_filter.language,
            "run_config": crawl.analysis.config.dump()
        })
        with open(os.path.join(corpus.root, "clusters.json"), "w", encoding="utf-8") as f:
            json.dump(clusters, f, ensure_ascii=False, indent=2, default=str)

        print(f"frozen websides: {corpus.saved}")
        export_labels(host, run=run_id, dir = NO_RUN_RUN_LABELS_DIR)
        templates.plot.save(os.path.join(corpus.root, "clusters_rerun.pdf"), templates.clusters)
    return corpus, templates, crawl

if __name__ == '__main__':
    links = sys.argv[1:] or ["https://tiss.tuwien.ac.at/curriculum/studyCodes.xhtml?dswid=8593&dsrid=898"]
    for og_link in links:
        corpus, templates, crawl = run_no_first(og_link, domain_config = "same_host")
        load_comparison(host = host_of(og_link), ref_dir= NO_RUN_RUN_LABELS_DIR, test_dir = TESTS_DIR, save_dir = NO_RUN_RUN_DIR)