import os
import io
import sys
import csv
import json
import random
import shutil
from collections import Counter
from urllib.parse import urlparse, parse_qsl, urlencode

SCRAPER_DIR = os.path.dirname(__file__)
CORPUS_DIR = os.path.join(SCRAPER_DIR, "corpus")
LINKS_DIR = os.path.join(SCRAPER_DIR, "links")
LABELS_DIR = os.path.join(SCRAPER_DIR, "labels")

FIELDS = ("key", "url", "title", "depth", "source", "label", "note")
GRADES = {"0": 0, "1": 1, "2": 2}

NOISE_PARAMS = {"fontsize", "contrast", "returnto", "gclid", "fbclid", "gbraid", "wbraid",
                "pk_campaign", "pk_kwd"}
NOISE_PREFIXES = ("utm_", "gad_")

CRAWL_K = 30
POOL_K = 20                       
EVAL_K = 10                                
STRATA = ((30, 100, 10), (100, None, 10))  
UNRANKED_N = 5
SEED = 0


def canonical(url):
    p = urlparse(url)
    query = sorted((k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
                   if k.lower() not in NOISE_PARAMS and not k.lower().startswith(NOISE_PREFIXES))
    return p._replace(netloc=p.netloc.lower().removeprefix("www."), path=p.path.rstrip("/") or "/",
                      query=urlencode(query), fragment="").geturl()

def labels_path(host):
    return os.path.join(LABELS_DIR, f"{host}.csv")

def run_dir(host, run=None):
    host_dir = os.path.join(CORPUS_DIR, host)
    if run is None:
        runs = sorted(name for name in os.listdir(host_dir)
                      if os.path.exists(os.path.join(host_dir, name, "manifest.jsonl")))
        if not runs:
            raise FileNotFoundError(f"{host}: brak zapisanych crawli w {host_dir}")
        run = runs[-1]
    return os.path.join(host_dir, run)

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def load_manifest(host, run=None):
    return {entry["key"]: entry for entry in read_jsonl(os.path.join(run_dir(host, run), "manifest.jsonl"))}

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
    clean_path = os.path.join(LINKS_DIR, "links_clean.jsonl")
    keys = [candidate.get("key") for candidate in read_jsonl(clean_path)] if os.path.exists(clean_path) else []
    if not keys or not all(key in manifest for key in keys):
        raise ValueError(f"{host}: brak aktualnego {path}, a links_clean.jsonl nie pochodzi "
                         f"z ostatniego crawla tej uczelni")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"started_at": started_at, "keys": keys}, f, indent=0)
    print(f"{host}: ranking crawla zapisany do {path}")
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


def build_pool(manifest, crawl_ranking, rankings, seed=SEED):
    ranked = canonical_ranking(crawl_ranking, manifest)
    rng = random.Random(seed)
    pool = {}
    for start, stop, n in STRATA:
        band = ranked[start:stop]
        for page in rng.sample(band, min(n, len(band))):
            pool[page] = f"random_{start + 1}-{min(stop or len(ranked), len(ranked))}"
    unranked = sorted(set(groups_of(manifest)) - set(ranked))
    for page in rng.sample(unranked, min(UNRANKED_N, len(unranked))):
        pool[page] = "random_unranked"
    for page in ranked[:CRAWL_K]:
        pool.setdefault(page, "crawl")
    for keys in rankings.values():
        for page in canonical_ranking(keys, manifest)[:POOL_K]:
            pool.setdefault(page, "pool")
    return pool


def read_labels(host):
    path = labels_path(host)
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

def load_labels(host):
    rows = {}
    for row in read_labels(host):
        rows.setdefault(canonical(row["url"]), row)
    return rows

def validate(host, manifest):
    groups, seen, problems = groups_of(manifest), {}, []
    for line, row in enumerate(read_labels(host), start=2):
        page = canonical(row["url"])
        if row["label"] and row["label"] not in GRADES:
            problems.append(f"wiersz {line}: ocena '{row['label']}' spoza 0/1/2")
        if page in seen:
            problems.append(f"wiersz {line}: ta sama strona co w wierszu {seen[page]} - liczy sie tylko pierwszy")
        seen.setdefault(page, line)
        if page not in groups:
            problems.append(f"wiersz {line}: strony nie ma w korpusie ({row['url']})")
    return problems

def graded(host, manifest=None, run=None):
    manifest = manifest or load_manifest(host, run)
    groups = groups_of(manifest)
    return {key: GRADES[row["label"]] for page, row in load_labels(host).items()
            if row["label"] in GRADES for key in groups.get(page, [])}


def export_labels(host, full=False, run=None):
    manifest = load_manifest(host, run)
    groups = groups_of(manifest)
    crawl_ranking = load_crawl_ranking(host, manifest, run)
    if full:
        pool = {page: "corpus" for page in groups}
    else:
        pool = build_pool(manifest, crawl_ranking, load_rankings(host, run))
    existing = load_labels(host)
    rank = {key: position for position, key in enumerate(crawl_ranking)}

    rows = []
    for page in dict.fromkeys([*existing, *pool]):
        old = existing.get(page, {})
        if page in groups:
            key = min(groups[page], key=lambda k: rank.get(k, len(rank)))
            entry = manifest[key]
            row = {"key": key, "url": page, "title": entry.get("title") or "", "depth": entry["depth"]}
        else:
            row = {field: old[field] for field in ("key", "url", "title", "depth")}
        row["source"] = old.get("source") or pool.get(page, "manual")
        row["label"] = old.get("label", "")
        row["note"] = old.get("note", "")
        rows.append(row)
    rows.sort(key=lambda row: (row["label"] != "", row["url"]))   # same sections side by side

    path = labels_path(host)
    os.makedirs(LABELS_DIR, exist_ok=True)
    try:
        if os.path.exists(path): 
            shutil.copyfile(path, os.path.join(CORPUS_DIR, host, "labels.csv.bak"))
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter=";")
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError:
        print(f"{host}: nie moge zapisac {path} - zamknij plik w Excelu i uruchom ponownie")
        return
    added = len(rows) - len(existing)
    todo = sum(not row["label"] for row in rows)
    print(f"{host}: {len(rows)} stron w pliku ({added} nowych), {todo} do oceny")


def stats(host, run=None):
    manifest = load_manifest(host, run)
    rows = list(load_labels(host).values())
    if not rows:
        print(f"{host}: brak pliku z ocenami - uruchom export")
        return
    done = [row for row in rows if row["label"] in GRADES]
    print(f"{host}: ocenione {len(done)}/{len(rows)} stron (crawl {os.path.basename(run_dir(host, run))}: "
          f"{len(manifest)} wersji, {len(groups_of(manifest))} stron po scaleniu)")
    counts = Counter(row["label"] for row in done)
    print("  rozklad: " + ", ".join(f"{grade}: {counts[grade]}" for grade in GRADES))
    for source in sorted({row["source"] for row in rows}):
        of_source = [row for row in rows if row["source"] == source]
        graded_rows = [row for row in of_source if row["label"] in GRADES]
        relevant = sum(GRADES[row["label"]] >= 1 for row in graded_rows)
        print(f"  {source:<18} {len(of_source):>3} stron, ocenione {len(graded_rows):>3}, trafne (>=1) {relevant}")

    labelled = {canonical(row["url"]) for row in done}
    rankings = load_rankings(host, run)
    try:
        rankings = {"crawl": load_crawl_ranking(host, manifest, run), **rankings}
    except ValueError:
        pass
    for name, keys in rankings.items():
        missing = [page for page in canonical_ranking(keys, manifest)[:EVAL_K] if page not in labelled]
        if missing:
            print(f"ranking '{name}' ma {len(missing)} nieocenionych stron w top-{EVAL_K}")
    for problem in validate(host, manifest):
        print(f"  BLAD: {problem}")

#uv run python -m app.scraper.val_data export --full pg.edu.pl

if __name__ == "__main__":
    command, *args = sys.argv[1:] or ["stats"]
    full = "--full" in args
    hosts = [arg for arg in args if arg != "--full"]
    if command not in ("export", "stats") or (full and command != "export"):
        sys.exit("uzycie: python -m app.scraper.val_data {export [--full]|stats} [host ...]")
    for host in hosts or sorted(name for name in os.listdir(CORPUS_DIR)
                                if os.path.isdir(os.path.join(CORPUS_DIR, name))):
        if command == "export":
            export_labels(host, full)
        else:
            stats(host)
