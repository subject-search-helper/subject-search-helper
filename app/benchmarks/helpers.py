import os
from datetime import datetime

import matplotlib.pyplot as plt

from app.crawler.helpers import canonical
from app.offline.corpus import (
    load_labels
)

def grade_of(label):
    return label.get("label") or label.get("score")

def load_comparison(host, ref_dir, test_dir, save_dir):
    ref_labels = list(load_labels(host, ref_dir).values())
    test_labels = list(load_labels(host, test_dir).values())
    max_level = max(int(label.get("depth")) for label in ref_labels)
    test_labels = [label for label in test_labels if int(label.get("depth")) <= max_level]
    test_num = len(test_labels)
    ref_num = len(ref_labels)
    ref_useless = [label for label in ref_labels if grade_of(label) == "0"]
    test_useless = [label for label in test_labels if grade_of(label) == "0"]
    ref_goals = [label for label in ref_labels if grade_of(label) == "2"]
    test_goals = [label for label in test_labels if grade_of(label) == "2"]
    ref_urls = [label["url"] for label in ref_labels]
    diff_links = [label for label in test_labels if label["url"] not in ref_urls]
    ref_by_url = {label["url"]: label for label in ref_labels}
    ref_urls = set(ref_by_url)
    diff_links = [label for label in test_labels if label["url"] not in ref_urls]
    diff_grade = [(label["url"], grade_of(ref_by_url[label["url"]]), grade_of(label))
                for label in test_labels
                if label["url"] in ref_by_url
                and grade_of(ref_by_url[label["url"]])
                and grade_of(ref_by_url[label["url"]]) != grade_of(label)]

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, f"{host}.txt"), "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} max_level={max_level}\n"
                f"ref_num={ref_num} test_num={test_num} procent_less = {(1 - test_num/ref_num)* 100}%\n "
                f"ref_goals={len(ref_goals)} test_goals={len(test_goals)}  procent_done ={(len(test_goals)/len(ref_goals))* 100}%\n"
                f"ref_useless={len(ref_useless)} test_useless={len(test_useless)}  procent_less ={(1 - len(test_useless)/len(ref_useless))* 100}%\n"
                f"diff links:\n")
        f.writelines(f"{link.get("url")} score: {grade_of(link)} depth: {link.get("depth")}\n" for link in diff_links)
        f.write("diff grade:\n")
        f.writelines(f"{url} ref: {ref} test: {test}\n" for url, ref, test in diff_grade)

# def goal_curve(host, run=None, phases=("rerun",)):
#     root = run_dir(host, run)
#     entries = []
#     for phase in phases:
#         pages, pdfs = read_phase(root, phase)
#         entries += pages + pdfs
#     entries.sort(key=lambda e: e["fetched_at"])

#     seen, xs, ys = set(), [], []
#     for i, entry in enumerate(entries, 1):
#         if entry.get("score") == 2:
#             seen.add(canonical(entry["url"]))
#         xs.append(i)
#         ys.append(len(seen))
#     return xs, ys

def plot_goal(host, run=None, phases=("rerun",)):
    xs, ys = goal_curve(host, run, phases)
    plt.step(xs, ys, where="post")
    plt.xlabel("pobrane strony")
    plt.ylabel("odkryte goale")
    plt.title(host)
    plt.show()
