import os
import sys
import argparse
# from app.benchmarks.helpers import RESULTS_DIR, plot_goal
from app.offline.corpus import Corpus
from app.crawler.helpers import host_of
from dataclasses import dataclass, fields, asdict
import logging
from app.benchmarks.helpers import RESULTS_DIR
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
    ref_goals: int
    goals: int
    extra_goals: int
    recall: float
    pages_to_50: int | None
    pages_to_90: int | None
    pages_to_95: int | None
    missing: int
    missing_is_pdf: int
    stop_reason: str | None    


if __name__ =='__main__':
    margins = [0.2 , 0.3, 0.4, 0.5]
    thresholds = [0.5, 0.6, 0.7, 0.8]
    parser = argparse.ArgumentParser()
    parser.add_argument("url", type =str)
    parser.add_argument("bfs_run_id", type = str)
    parser.add_argument("--beam", type = int, default=5)
    parser.add_argument("--max_rerun_pages", default= 6000)
    parser.add_argument("--domain_config", default= "all")
    parser.add_argument("--switch_language", action = "store_false")
    parser.add_argument("--max_depth", type = int, default = 3)
    args = parser.parse_args()
    if args.bfs_run_id not in Corpus.runs(host_of(args.url)):
        raise Exception("No run found under id")
    bfs_corpus = Corpus(host_of(args.url), args.bfs_run_id, "offline")
    
    dir = os.path.join(RESULTS_DIR, "config_clusters") 
    os.makedirs(dir, exist_ok=True)
    with open(os.path.join(dir, f"{host_of(args.url)}_{args.bfs_run_id}_b{args.beam}.csv"), 'w', newline='', encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=[field.name for field in fields(Config_stats)])
        writer.writeheader()
        for margin in margins:
            for threshold in thresholds:
                stats = Config_stats(1, 2, 3, 4,2, 3,4,4,4,4,4,4,4,4,4,4)
                run_id = f"{args.bfs_run_id}_tr{threshold}_ma{margin}_beam{args.beam}"
                writer.writerow(asdict(stats))
                csvfile.flush()
    

    

    
