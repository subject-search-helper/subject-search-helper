import sys
import os
from datetime import datetime
from app.crawler.val_data import load_labels, BFS_DIR, TESTS_DIR
from app.benchmarks.helpers import RESULTS_DIR, load_comparison

DOM_VS_BFS_DIR = os.path.join(RESULTS_DIR, "dom_vs_bfs")


if __name__ == '__main__':
    args = sys.argv[1:]
    if not args:
        args = ["ects.pg.edu.pl"]
    host = args[0]
    load_comparison(host, BFS_DIR, TESTS_DIR, DOM_VS_BFS_DIR)