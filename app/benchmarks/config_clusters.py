import os
import sys
import argparse
# from app.benchmarks.helpers import RESULTS_DIR, plot_goal
from app.offline.corpus import Corpus
from app.crawler.helpers import host_of
from app.crawler.utils import MAX_RUN_PAGES
from dataclasses import dataclass, fields, asdict
import logging
from app.benchmarks.helpers import RESULTS_DIR
from app.offline.corpus import SAVE_DIR
from app.offline.build_corpus import build_corpus
import csv
logger = logging.getLogger(__name__)

@dataclass
class Config_stats:
    run_id: str
    threshold: float
    margin: float
    beam: int
    first_run_pages: int
    rerun_pages: int
    goals: int
    non_goals: float
    recall: float
    precision: float
    misses: float | None
    stop_reason: str | None

def fill_stats(corpus, margin, threshold, beam, run_id, ref_goals):
    data = corpus.load_run_metadata()
    pages, pdfs = corpus.read_phase("rerun")
    rerun = data.get("rerun") or {}
    # visits = sorted(pages + pdfs, key=lambda link: link["time"])
    scores = corpus.final_scores("rerun")
    goals = {key for key, score in scores.items() if score == 2}
    non_goals = {key for key, score in scores.items() if score != 2}
    misses = {key for key, score in scores.items() if score == 0}
    rerun_pages = rerun.get("pages_scraped")
    stats = Config_stats(
        run_id = run_id,
        threshold= threshold,
        margin= margin,
        beam = beam,
        first_run_pages= data.get("pages_scraped"),
        rerun_pages= rerun_pages,
        goals= len(goals),
        non_goals = len(non_goals),
        misses = len(misses),
        recall = round(len(goals)/ref_goals, 3) if ref_goals > 0 else 0,
        precision = round(len(goals)/rerun_pages, 3) if rerun_pages > 0 else 0,
        stop_reason = rerun.get("stop_reason")
    )
    return stats

def get_scores(scores):
    goals = {key for key, score in scores.items() if score == 2}
    non_goals =  {key for key, score in scores.items() if score != 2}
    misses = {key for key, score in scores.items() if score == 0}
    return goals, non_goals, misses



if __name__ =='__main__':
    margins = [0.2 , 0.3, 0.4, 0.5]
    thresholds = [0.5, 0.6, 0.7, 0.8]
    beams = [5, 10 , 20]
    parser = argparse.ArgumentParser()
    parser.add_argument("url", type =str)
    parser.add_argument("bfs_run_id", type = str)
    parser.add_argument("--max_rerun_pages", type = int, default= 6000)
    args = parser.parse_args()
    host = host_of(args.url)
    if args.bfs_run_id not in Corpus.runs(host):
        raise Exception("No run found under id")
    bfs_corpus = Corpus(host, args.bfs_run_id)
    data = bfs_corpus.load_run_metadata()
    # pages, pdfs = bfs_corpus.read_phase("run")
    # # visits = sorted(pages + pdfs, key=lambda link: link["time"])
    # scores = bfs_corpus.final_scores("run")
    ref_goals, ref_non_goals, ref_misses = get_scores(bfs_corpus.load_scores())
    metadata = bfs_corpus.load_run_metadata()
    dir = os.path.join(RESULTS_DIR, "config_clusters")
    os.makedirs(dir, exist_ok=True)
    with open(os.path.join(dir, f"{host}.csv"), 'w', newline='', encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=[field.name for field in fields(Config_stats)])
        writer.writeheader()
        bfs_stats = Config_stats(run_id="bfs", threshold= None, margin=None, beam = None, recall = None, precision= round(len(ref_goals)/data.get("pages_scraped"), 3), first_run_pages= data.get("pages_scraped"), rerun_pages= None, goals = len(ref_goals), non_goals= len(ref_non_goals), misses= len(ref_misses), stop_reason="bfs")
        writer.writerow(asdict(bfs_stats))
        csvfile.flush()
        for beam in beams:
            for margin in margins:
                for threshold in thresholds:
                    # stats = Config_stats(1, 2, 3, 4,2, 3,4,4,4,4,4,4,4,4,4,4)
                    run_id = f"m{margin}_t{threshold}_b{beam}"
                    if os.path.exists(os.path.join(SAVE_DIR, host, "runs", run_id)):
                        corpus = Corpus(host, run_id, mode= "offline")
                    else:
                        corpus, _, _ = build_corpus(metadata.get("og_link"), run_id = run_id, beam = beam, max_pages= MAX_RUN_PAGES, max_depth=metadata.get("max_depth"), rerun_pages=args.max_rerun_pages, mode="offline", compress=True, domain_config=metadata.get("domain_config"), switch_language = metadata.get("switch_language"), threshold = threshold, margin =margin)
                    stats = fill_stats(corpus, margin, threshold, beam, run_id, len(ref_goals))
                    writer.writerow(asdict(stats))
                    csvfile.flush()




