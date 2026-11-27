'''Handling of data export for manual tests.'''
import csv
import io
import json
import os
import shutil
import sys
from collections import Counter

from app.crawler.helpers import canonical, read_jsonl, url_key

SCRAPER_DIR = os.path.dirname(__file__)
CORPUS_DIR = os.path.join(SCRAPER_DIR, "corpus")
LABELS_DIR = os.path.join(os.path.dirname(SCRAPER_DIR), "data", "labels")
TESTS_DIR = os.path.join(LABELS_DIR, "labels_tests")
BFS_DIR = os.path.join(LABELS_DIR, "bfs")

FIELDS = ("key", "url", "title", "depth", "source", "label", "note", "score")
GRADES = {"0": 0, "1": 1, "2": 2}
PHASES = ("run", "rerun")

EVAL_K = 10


def labels_path(host, directory=LABELS_DIR):
    return os.path.join(directory, f"{host}.csv")

def read_phase(root, phase):
    '''Manifest and pdf entries of one crawl phase; old runs keep one mixed manifest.jsonl / pdfs.jsonl.'''
    def read(name):
        path = os.path.join(root, f"{name}_{phase}.jsonl")
        if not os.path.exists(path) and phase == "run":
            path = os.path.join(root, f"{name}.jsonl")
        return read_jsonl(path) if os.path.exists(path) else []
    return read("manifest"), read("pdfs")

def has_crawl(path):
    return any(os.path.exists(os.path.join(path, name)) for name in ("manifest_run.jsonl", "manifest.jsonl"))

def run_dir(host, run=None):
    host_dir = os.path.join(CORPUS_DIR, host)
    if run is None:
        runs = sorted(name for name in os.listdir(host_dir) if has_crawl(os.path.join(host_dir, name)))
        if not runs:
            raise FileNotFoundError(f"{host}: no crawls saved under directory: {host_dir}")
        run = runs[-1]
    return os.path.join(host_dir, run)


def load_manifest(host, run=None, phase=None):
    '''Entries by key; without phase both phases merged, first visit wins.'''
    root = run_dir(host, run)
    manifest = {}
    for name in ([phase] if phase else PHASES):
        for entry in read_phase(root, name)[0]:
            manifest.setdefault(entry["key"], entry)
    return manifest

def load_pdfs(host, run=None, phase=None):
    root = run_dir(host, run)
    pdfs = {}
    for name in ([phase] if phase else PHASES):
        for entry in read_phase(root, name)[1]:
            pdfs.setdefault(canonical(entry["url"]), entry)
    return pdfs


def final_scores(root, phase):
    '''Crawler result of one phase: 2 goal, 1 ancestor of a goal (crawl path or direct link), 0 rest.'''
    pages, pdfs = read_phase(root, phase)
    scores, parent_of = {}, {}
    for entry in pages + pdfs:
        scores[entry["key"]] = 2 if entry.get("score") == 2 else 0
        if entry.get("parent"):
            parent_of[entry["key"]] = url_key(entry["parent"])
    goals = {key for key, score in scores.items() if score == 2}

    def mark_ancestors(key):
        parent, seen = parent_of.get(key), set()
        while parent in scores and parent not in seen and scores[parent] == 0:
            seen.add(parent)
            scores[parent] = 1
            parent = parent_of.get(parent)

    for goal in goals:
        mark_ancestors(goal)
    # a goal first reached from another page still makes this page its parent
    for entry in pages:
        if scores[entry["key"]] == 0 and goals & set(entry.get("children") or []):
            scores[entry["key"]] = 1
            mark_ancestors(entry["key"])
    return scores

def load_scores(host, run=None):
    '''Run scores overridden by rerun scores; computed on the fly for an interrupted phase.'''
    root = run_dir(host, run)
    scores = {}
    for phase in PHASES:
        path = os.path.join(root, f"scores_{phase}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                scores.update(json.load(f))
        elif phase == "run" or os.path.exists(os.path.join(root, f"manifest_{phase}.jsonl")):
            scores.update(final_scores(root, phase))
    return scores

def groups_of(manifest):
    groups = {}
    for key, entry in manifest.items():
        groups.setdefault(canonical(entry["url"]), []).append(key)
    return groups

def canonical_ranking(keys, manifest):
    return list(dict.fromkeys(canonical(manifest[key]["url"]) for key in keys if key in manifest))


def crawl_started_at(host, run=None):
    path = os.path.join(run_dir(host, run), "run.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("started_at")

def load_crawl_ranking(host, manifest, run=None):

    path = os.path.join(run_dir(host, run), "crawl_ranking.json")
    started_at = crawl_started_at(host, run)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            frozen = json.load(f)
        if isinstance(frozen, dict) and frozen.get("started_at") == started_at:
            return frozen["keys"]
    # Crawl.finish() saves the first-run ranking per host, next to the run folders
    clean_path = os.path.join(CORPUS_DIR, host, "links_clean.jsonl")
    keys = [candidate.get("key") for candidate in read_jsonl(clean_path)] if os.path.exists(clean_path) else []
    if not keys or not all(key in manifest for key in keys):
        raise ValueError(f"{clean_path} not from the last crawl")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"started_at": started_at, "keys": keys}, f, indent=0)
    print(f"{host}: ranking saved at {path}")
    return keys

def load_rankings(host, run=None):
    folder = os.path.join(run_dir(host, run), "rankings")
    rankings = {}
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name.endswith(".json"):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    rankings[name.removesuffix(".json")] = json.load(f)
    return rankings


def read_labels(host, directory=LABELS_DIR):
    path = labels_path(host, directory)
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1250")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") >= header.count(",") else ","
    return [{field: (row.get(field) or "").strip() for field in FIELDS}
            for row in csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)]

def load_labels(host, directory=LABELS_DIR):
    rows = {}
    for row in read_labels(host, directory):
        rows.setdefault(canonical(row["url"]), row)
    return rows


def graded(host, manifest=None, run=None):
    manifest = manifest or load_manifest(host, run)
    groups = groups_of(manifest)
    return {key: GRADES[row["label"]] for page, row in load_labels(host).items()
            if row["label"] in GRADES for key in groups.get(page, [])}


def export_labels(host, run=None, dir = TESTS_DIR):
    manifest = load_manifest(host, run)
    groups = groups_of(manifest)
    try:
        crawl_ranking = load_crawl_ranking(host, manifest, run)
    except:
        crawl_ranking = []
    pool = {page: "corpus" for page in groups}
    pdfs = load_pdfs(host, run)
    scores = load_scores(host, run)
    for page in pdfs:
        pool.setdefault(page, "pdf")
    existing = load_labels(host, dir)
    rank = {key: position for position, key in enumerate(crawl_ranking)}

    pages = list(existing)
    for page in pool:
        if page not in existing:
            pages.append(page)

    rows = []
    for page in pages:
        old = existing.get(page, {})
        if page in groups:
            key = min(groups[page], key=lambda k: rank.get(k, len(rank)))
            entry = manifest[key]
            row = {"key": key, "url": page, "title": entry.get("title") or "", "depth": entry["depth"]}
            row["score"] = max((scores[k] for k in groups[page] if k in scores), default="")
        elif page in pdfs:
            row = {"key": pdfs[page]["key"], "url": page, "title": "", "depth": pdfs[page]["depth"]}
            row["score"] = scores.get(pdfs[page]["key"], "")
        else:
            row = {field: old[field] for field in ("key", "url", "title", "depth")}
            row["score"] = ""
        row["source"] = old.get("source") or pool.get(page, "manual")
        row["label"] = old.get("label", "")
        row["note"] = old.get("note", "")
        rows.append(row)
    rows.sort(key=lambda row: (row["label"] != "", row["url"]))

    path = labels_path(host, dir)
    os.makedirs(dir, exist_ok=True)
    try:
        if os.path.exists(path): 
            shutil.copyfile(path, os.path.join(CORPUS_DIR, host, "labels_tests.csv.bak"))
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter=";")
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError:
        print(f"{host}: cant be written (perhaps Excel open)")
        return
    added = len(rows) - len(existing)
    todo = sum(not row["label"] for row in rows)
    print(f"{host}: {len(rows)} pages in file ({added} added), {todo} to be graded")


def stats(host, run=None):
    manifest = load_manifest(host, run)
    rows = list(load_labels(host).values())
    if not rows:
        print(f"{host}: no crawl done")
        return
    done = [row for row in rows if row["label"] in GRADES]
    print(f"{host}: graded {len(done)}/{len(rows)} pages (crawl {os.path.basename(run_dir(host, run))}: "
          f"{len(manifest)} versions, {len(groups_of(manifest))} pages after combining)")
    counts = Counter(row["label"] for row in done)
    print(", ".join(f"{grade}: {counts[grade]}" for grade in GRADES))
    for source in sorted({row["source"] for row in rows}):
        of_source = [row for row in rows if row["source"] == source]
        graded_rows = [row for row in of_source if row["label"] in GRADES]
        relevant = sum(GRADES[row["label"]] >= 1 for row in graded_rows)
        print(f"  {source:<18} {len(of_source):>3} pages, graded: {len(graded_rows):>3}, grade 1 or 2: {relevant}")

    labelled = {canonical(row["url"]) for row in done}
    rankings = load_rankings(host, run)
    try:
        merged = {"crawl": load_crawl_ranking(host, manifest, run)}
        merged.update(rankings)
        rankings = merged
    except ValueError:
        pass
    for name, keys in rankings.items():
        missing = [page for page in canonical_ranking(keys, manifest)[:EVAL_K] if page not in labelled]
        if missing:
            print(f"ranking '{name}' has {len(missing)} ungraded websides in its top {EVAL_K}")

#uv run python -m app.crawler.val_data export pg.edu.pl

if __name__ == "__main__":
    '''Startpoint of the test script. 
    Export - create csv data from last crawl,
    Stats - counts and prins out statistic values from selected webside.'''
    args = sys.argv[1:]
    if not args:
        args = ["stats"]
    command = args[0]
    hosts = args[1:]
    if command not in ("export", "stats"):
        sys.exit("wrong command")
    for host in hosts or sorted(name for name in os.listdir(CORPUS_DIR)
                                if os.path.isdir(os.path.join(CORPUS_DIR, name))):
        if command == "export":
            export_labels(host)
        else:
            stats(host)
