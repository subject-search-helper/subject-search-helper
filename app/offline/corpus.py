'''
File contains helper functions used for crawl storage for offline tests.
File some of file contents were modified by AI.
'''
#uv run python -m app.offline.corpus export pg.edu.pl
import csv
import io
import json
import logging
import os
import shutil
import sys
from collections import Counter
from urllib.parse import parse_qsl, urlencode, urlparse

from app.crawler.data_types import Page_candidate, Pdf_candidate
from app.crawler.helpers import normalize, now, read_jsonl, url_key
from app.crawler.helpers import is_pdf as check_is_pdf
from app.offline.store import Store_page
from app.paths import CORPUS_DIR, LABELS_DIR, SAVE_DIR, TESTS_DIR

logger = logging.getLogger(__name__)


FIELDS = ("key", "url", "title", "depth", "source", "label", "note", "score")
GRADES = {"0": 0, "1": 1, "2": 2}
PHASES = ("run", "rerun")
MODES = ("fill", "offline")
EVAL_K = 10


def labels_path(host, directory=LABELS_DIR):
    return os.path.join(directory, f"{host}.csv")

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

def groups_of(manifest):
    groups = {}
    for key, entry in manifest.items():
        groups.setdefault(canonical(entry["url"]), []).append(key)
    return groups

def canonical_ranking(keys, manifest):
    return list(dict.fromkeys(canonical(manifest[key]["url"]) for key in keys if key in manifest))


class Corpus:
    '''One crawl run of one host: the run log (what the crawler visited, in order) in store/<host>/runs/<run_id>/,
    page content through the host store (Store_page), shared by all runs.

    mode fill: a page missing from the store is fetched by the crawler and saved,
    mode offline: only the store is used, a missing page comes back as a failure (no network).'''

    def __init__(self, host, run_id=None, mode="fill", compress=True):
        '''run_id None: the last saved run of the host (for reading). Nothing is written or truncated here.'''
        if mode not in MODES:
            raise ValueError(f"unknown corpus mode {mode!r}, expected one of {MODES}")
        if run_id is None:
            runs = self.runs(host)
            if not runs:
                raise FileNotFoundError(f"{host}: no runs saved under {os.path.join(SAVE_DIR, host, 'runs')}")
            run_id = runs[-1]
        self.host = host
        self.run_id = run_id
        self.mode = mode
        self.store = Store_page(host, compress)
        self.root = os.path.join(SAVE_DIR, host, "runs", run_id)
        # a run saved earlier is only read, set_phase would truncate its manifests
        self.read_only = os.path.exists(os.path.join(self.root, "manifest_run.jsonl"))
        self.phase = None
        self.hits = 0               # pages and pdfs taken from the store
        self.fetched = 0            # pages and pdfs fetched from the network and saved in the store
        self.failed = 0             # failed network fetches saved in the store
        self.missing = 0            # offline: pages and pdfs not in the store
        self.missing_is_pdf = 0     # offline: urls without a stored is_pdf answer (decided by suffix only)
        self.visits = 0             # lines written to the run log

    @staticmethod
    def runs(host):
        '''Saved run ids of a host, oldest first.'''
        runs_dir = os.path.join(SAVE_DIR, host, "runs")
        if not os.path.isdir(runs_dir):
            return []
        return sorted(name for name in os.listdir(runs_dir)
                      if os.path.exists(os.path.join(runs_dir, name, "manifest_run.jsonl")))

    def load_run_metadata(self):
        with open(os.path.join(self.root, "run.json"), encoding="utf-8") as f:
            return json.load(f)

    def load_page(self, url, kind="html"):
        '''Stored fetch result of url (dict with the crawl4ai result fields), None if the crawler has to fetch it.
        Offline a page missing from the store comes back as a failure, so the crawl never goes to the network.'''
        stored = self.store.load_page(url, kind)
        if stored is not None:
            self.hits += 1
            return stored
        if self.mode == "offline":
            self.missing += 1
            logger.debug(f"offline, not in store: {url}")
            return {"key": url_key(url), "url": url, "success": False, "status_code": None,
                    "redirected_url": None, "error_message": "offline: not in store"}
        return None

    def save_page(self, candidate, result=None, children=()):
        '''Logs a visited page. result given = fetched from the network in this run, so it also goes to the store;
        None = the page came from the store, nothing new to save.'''
        if result is not None and self.mode == "fill":
            self.store.save_page(candidate, result)
            self.fetched += 1
        return self.visit(self.manifest_path, candidate, children)

    def save_root(self, candidate, result):
        '''A page fetched only for its links (Crawl.links_of -> Page_analysis.fetch_links): stored with score None,
        so a later visit of the same url still grades it; not in the run log.'''
        if self.mode == "fill":
            self.store.save_page(candidate, result)
            self.fetched += 1

    def save_failure(self, url, kind="html", status_code=None, error_message=None):
        '''A failed network fetch, kept in the store so a later run replays the same failure.
        Not in the run log: final scores only use visited pages.'''
        if self.mode == "fill":
            self.store.save_failure(url, kind, status_code, error_message)
            self.failed += 1

    def save_pdf(self, pdf, content=None):
        '''Logs a graded pdf once per phase. content given = downloaded in this run, so the record and the pdf file
        also go to the store.'''
        if pdf.url in self.saved_pdfs:
            return None
        self.saved_pdfs.add(pdf.url)
        if content is not None and self.mode == "fill":
            self.store.save_page(pdf)
            self.store.save_pdf_file(pdf.key or url_key(pdf.url), content)
            self.fetched += 1
        return self.visit(self.pdfs_path, pdf)

    def pdf_file(self, url):
        path = self.store.pdf_file_path(url_key(url))
        return path if os.path.exists(path) else None

    def save_visit(self, page):
        '''Logs a page the rerun took from its in-memory cache (Crawl.reuse_cached).'''
        return self.visit(self.manifest_path, page, page.child_links)

    def is_pdf(self, url, client=None):
        '''helpers.is_pdf with stored answers, so an offline run splits links into pages and pdfs the same way.
        Offline an unknown url is decided by its suffix only.'''
        stored = self.store.load_is_pdf(url)
        if stored is not None:
            return stored
        if self.mode == "offline":
            self.missing_is_pdf += 1
            return check_is_pdf(url)
        value = check_is_pdf(url, client)
        self.store.save_is_pdf(url, value)
        return value

    # ------------------------------------------------------------------ run log

    def set_phase(self, phase):
        '''Starts writing a phase: truncates its manifest and pdf log. Only build_corpus calls it.'''
        if self.read_only:
            raise RuntimeError(f"run {self.run_id} of {self.host} is already saved, start a new run instead")
        self.phase = phase
        self.manifest_path = os.path.join(self.root, f"manifest_{phase}.jsonl")
        self.pdfs_path = os.path.join(self.root, f"pdfs_{phase}.jsonl")
        self.saved_pdfs = set()
        os.makedirs(self.root, exist_ok=True)
        open(self.manifest_path, "w", encoding="utf-8").close()
        open(self.pdfs_path, "w", encoding="utf-8").close()
        logger.info(f"corpus phase '{phase}' ({self.mode}): {self.root}")

    def append(self, path, entry):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def visit(self, path, candidate, children=()):
        '''One line of the run log: a page or pdf the crawler visited in this phase, wherever its content came from.
        Fields are the ones the readers use: final_scores (key, score, parent, children), export_labels (url, title,
        depth) and sorting (time).'''
        key = candidate.key or url_key(candidate.url)
        entry = {"key": key, "url": candidate.url, "title": candidate.title, "depth": candidate.depth,
                 "parent": candidate.parent, "score": candidate.score, "time": candidate.time or now(),
                 "children": sorted({url_key(child["href"]) for child in children or []} - {key})}
        self.append(path, entry)
        self.visits += 1
        return entry

    def write_scores(self):
        scores = self.final_scores(self.phase)
        with open(os.path.join(self.root, f"scores_{self.phase}.json"), "w", encoding="utf-8") as f:
            json.dump(scores, f, indent=0)
        values = list(scores.values())
        logger.info(f"scores_{self.phase}.json written ({len(scores)} entries: {values.count(2)} goals, "
                    f"{values.count(1)} ancestors, {values.count(0)} other)")

    def write_ranking(self, keys):
        '''First-run ranking (candidate keys in Crawl.finish order), read back by load_crawl_ranking.'''
        with open(os.path.join(self.root, "crawl_ranking.json"), "w", encoding="utf-8") as f:
            json.dump({"keys": list(keys)}, f, indent=0)

    def counters(self):
        return {"mode": self.mode, "hits": self.hits, "fetched": self.fetched, "failed": self.failed,
                "missing": self.missing, "missing_is_pdf": self.missing_is_pdf, "visits": self.visits}

    def write_run_metadata(self, fields):
        metadata = {"host": self.host, **self.counters()}
        metadata.update(fields)
        with open(os.path.join(self.root, "run.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)


    def read_phase(self, phase):
        '''Manifest and pdf entries of one crawl phase.'''
        def read(name):
            path = os.path.join(self.root, f"{name}_{phase}.jsonl")
            return read_jsonl(path) if os.path.exists(path) else []
        return read("manifest"), read("pdfs")

    def load_manifest(self, phase=None):
        '''Entries by key; without phase both phases merged, first visit wins.'''
        manifest = {}
        for name in ([phase] if phase else PHASES):
            for entry in self.read_phase(name)[0]:
                manifest.setdefault(entry["key"], entry)
        return manifest

    def load_pdfs(self, phase=None):
        pdfs = {}
        for name in ([phase] if phase else PHASES):
            for entry in self.read_phase(name)[1]:
                pdfs.setdefault(canonical(entry["url"]), entry)
        return pdfs

    def final_scores(self, phase):
        '''Crawler result of one phase: 2 goal, 1 ancestor of a goal (crawl path or direct link), 0 rest.'''
        pages, pdfs = self.read_phase(phase)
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

    def load_scores(self):
        '''Run scores overridden by rerun scores; computed on the fly for an interrupted phase.'''
        scores = {}
        for phase in PHASES:
            path = os.path.join(self.root, f"scores_{phase}.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    scores.update(json.load(f))
            elif phase == "run" or os.path.exists(os.path.join(self.root, f"manifest_{phase}.jsonl")):
                scores.update(self.final_scores(phase))
        return scores

    def crawl_started_at(self):
        path = os.path.join(self.root, "run.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("started_at")

    def load_crawl_ranking(self, manifest):
        path = os.path.join(self.root, "crawl_ranking.json")
        started_at = self.crawl_started_at()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                frozen = json.load(f)
            # written by write_ranking (no started_at) or frozen from links_clean by an earlier call
            if isinstance(frozen, dict) and frozen.get("started_at") in (None, started_at):
                return frozen["keys"]
        # Crawl.finish() saves the first-run ranking per host, next to the run folders
        clean_path = os.path.join(CORPUS_DIR, self.host, "links_clean.jsonl")
        keys = [candidate.get("key") for candidate in read_jsonl(clean_path)] if os.path.exists(clean_path) else []
        if not keys or not all(key in manifest for key in keys):
            raise ValueError(f"{clean_path} not from the last crawl")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"started_at": started_at, "keys": keys}, f, indent=0)
        print(f"{self.host}: ranking saved at {path}")
        return keys

    def load_rankings(self):
        folder = os.path.join(self.root, "rankings")
        rankings = {}
        if os.path.isdir(folder):
            for name in sorted(os.listdir(folder)):
                if name.endswith(".json"):
                    with open(os.path.join(folder, name), encoding="utf-8") as f:
                        rankings[name.removesuffix(".json")] = json.load(f)
        return rankings

    def graded(self, manifest=None):
        manifest = manifest or self.load_manifest()
        groups = groups_of(manifest)
        return {key: GRADES[row["label"]] for page, row in load_labels(self.host).items()
                if row["label"] in GRADES for key in groups.get(page, [])}

    def export_labels(self, directory=TESTS_DIR):
        manifest = self.load_manifest()
        groups = groups_of(manifest)
        try:
            crawl_ranking = self.load_crawl_ranking(manifest)
        except Exception:
            crawl_ranking = []
        pool = {page: "corpus" for page in groups}
        pdfs = self.load_pdfs()
        scores = self.load_scores()
        for page in pdfs:
            pool.setdefault(page, "pdf")
        existing = load_labels(self.host, directory)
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

        path = labels_path(self.host, directory)
        os.makedirs(directory, exist_ok=True)
        try:
            if os.path.exists(path):
                shutil.copyfile(path, os.path.join(self.root, "labels_tests.csv.bak"))
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter=";")
                writer.writeheader()
                writer.writerows(rows)
        except PermissionError:
            print(f"{self.host}: cant be written (perhaps Excel open)")
            return
        added = len(rows) - len(existing)
        todo = sum(not row["label"] for row in rows)
        print(f"{self.host}: {len(rows)} pages in file ({added} added), {todo} to be graded")

def canonical(url):
    p = urlparse(normalize(url))
    return p._replace(query=urlencode(sorted(parse_qsl(p.query, keep_blank_values=True)))).geturl()

def load_candidates(host: str) -> tuple[list[Page_candidate], list[Pdf_candidate]]:
    host_dir = os.path.join(CORPUS_DIR, host)
    pdf_candidates = [Pdf_candidate(**entry) for entry in read_jsonl(os.path.join(host_dir, "pdfs.jsonl"))]
    page_candidates = [Page_candidate(**entry) for entry in read_jsonl(os.path.join(host_dir, "links_clean.jsonl"))]
    return page_candidates, pdf_candidates

if __name__ == "__main__":
    '''export - write the labels csv from the last run, stats - grading statistics of the last run.'''
    args = sys.argv[1:] or ["stats"]
    command, hosts = args[0], args[1:]
    if command not in ("export", "stats"):
        sys.exit("wrong command")
    for host in hosts or sorted(name for name in os.listdir(SAVE_DIR) if Corpus.runs(name)):
        corpus = Corpus(host)
        if command == "export":
            corpus.export_labels()
        else:
            corpus.stats()
