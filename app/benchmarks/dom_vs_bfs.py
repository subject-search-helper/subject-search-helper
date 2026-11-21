import sys
import os
from datetime import datetime
from app.crawler.val_data import load_labels, BFS_DIR, TESTS_DIR
from app.benchmarks.helpers import RESULTS_DIR

DOM_VS_BFS_DIR = os.path.join(RESULTS_DIR, "dom_vs_bfs")

def load_comparison(host):
    ref_labels = list(load_labels(host, BFS_DIR).values())
    test_labels = list(load_labels(host, TESTS_DIR).values())
    max_level = max(int(label.get("depth")) for label in ref_labels)
    test_labels = [label for label in test_labels if int(label.get("depth")) <= max_level]
    test_num = len(test_labels)
    ref_num = len(ref_labels)
    ref_useless = [label for label in ref_labels if label.get("label") == "0"]
    test_useless = [label for label in test_labels if label.get("score") == "0"]
    ref_goals = [label for label in ref_labels if label.get("label") == "2"]
    test_goals = [label for label in test_labels if label.get("score") == "2"]

    os.makedirs(DOM_VS_BFS_DIR, exist_ok=True)
    with open(os.path.join(DOM_VS_BFS_DIR, f"{host}.txt"), "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} max_level={max_level}\n"
                f"ref_num={ref_num} test_num={test_num} procent_less = {(1 - test_num/ref_num)* 100}%\n "
                f"ref_goals={len(ref_goals)} test_goals={len(test_goals)}  procent_less ={(1 - len(test_goals)/len(ref_goals))* 100}%\n"
                f"ref_useless={len(ref_useless)} test_useless={len(test_useless)}  procent_less ={(1 - len(test_useless)/len(ref_useless))* 100}% procent = {(1 - len(test_useless)/len(test_labels))* 100}%\n")

if __name__ == '__main__':
    args = sys.argv[1:]
    if not args:
        args = ["ects.pg.edu.pl"]
    host = args[0]
    load_comparison(host)