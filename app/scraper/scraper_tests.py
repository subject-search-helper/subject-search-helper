'''Crawl from scraper.py plus freezing every fetched page to corpus/ and exporting labels for manual grading.'''
#uv run python -m app.scraper.scraper_tests
from crawl4ai.__version__ import __version__ as CRAWL4AI_VERSION
import os
import gzip
import json
from datetime import datetime
from app.embeddings.run_embeddings import COMPARISON_TEXT
from app.scraper.scraper import Crawl
from app.scraper.val_data import export_labels, run_dir
from app.scraper.helpers import host_of, normalize, url_key, now

SCRAPER_DIR = os.path.dirname(__file__)
CORPUS_DIR = os.path.join(SCRAPER_DIR, "corpus")

FORM_NAMES = ("html", "cleaned_html", "filtered_html", "raw_md", "fit_md", "schema_html")



def extract_forms(result):

    markdown = result.markdown
    return {
        "html": result.html or "",
        "cleaned_html": result.cleaned_html or "",
        "filtered_html": (markdown.fit_html if markdown else "") or "",
        "raw_md": (markdown.raw_markdown if markdown else "") or "",
        "fit_md": (markdown.fit_markdown if markdown else "") or "",
        "schema_html": result.fit_html or "",
    }


class Corpus:

    def __init__(self, host, run_id, enabled=True, compress=False):
        self.host = host
        self.run_id = run_id
        self.enabled = enabled
        self.compress = compress
        self.root = os.path.join(CORPUS_DIR, host, run_id)   # every crawl keeps its own corpus
        self.pages_dir = os.path.join(self.root, "pages")
        self.manifest_path = os.path.join(self.root, "manifest.jsonl")
        self.saved = 0
        if self.enabled:
            os.makedirs(self.pages_dir, exist_ok=True)
            open(self.manifest_path, "w", encoding="utf-8").close()  # fresh run

    def page_path(self, key):
        return os.path.join(self.pages_dir, f"{key}.json" + (".gz" if self.compress else ""))

    def save_page(self, result, link):
        if not self.enabled:
            return None
        url = link['href']
        key = url_key(url)
        forms = extract_forms(result)
        metadata = result.metadata or {}
        record = {
            "key": key,
            "url": url,
            "normalized_url": normalize(url),
            "host": self.host,
            "depth": link['depth'],
            "parent": link.get('parent'),
            "fetched_at": now(),
            "status_code": result.status_code,
            "redirected_url": result.redirected_url,
            "title": metadata.get("title"),
            "description": metadata.get("description"),
            "tables": result.tables or [],
            "forms": forms,
        }
        path = self.page_path(key)
        payload = json.dumps(record, ensure_ascii=False, indent=2)
        if self.compress:
            with gzip.open(path, "wt", encoding="utf-8") as f:
                f.write(payload)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write(payload)

        entry = {field: record[field] for field in
                 ("key", "url", "host", "depth", "parent", "status_code", "title", "fetched_at")}
        entry["file"] = os.path.relpath(path, self.root).replace("\\", "/")
        entry["n_tables"] = len(record["tables"])
        entry["chars"] = {name: len(forms[name]) for name in FORM_NAMES}
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.saved += 1
        return entry

    def write_run_metadata(self, fields):
        if not self.enabled:
            return
        metadata = {"host": self.host, "pages_saved": self.saved,
                    "crawl4ai_version": CRAWL4AI_VERSION,
                    "comparison_text": COMPARISON_TEXT,
                    "forms": list(FORM_NAMES)}
        metadata.update(fields)
        with open(os.path.join(self.root, "run.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)


def iter_corpus(host, forms=None, run=None):
    """Reads a frozen corpus back (run=None: the latest crawl). forms=('fit_md',) keeps
    only what you need in memory - the html form alone runs 100-500 kB per page."""
    root = run_dir(host, run)
    with open(os.path.join(root, "manifest.jsonl"), encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
    for entry in entries:
        path = os.path.join(root, entry["file"])
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            record = json.load(f)
        if forms is not None:
            record["forms"] = {name: record["forms"].get(name, "") for name in forms}
        yield record


def frozen_crawl(og_link, beam=5, max_depth=5, max_pages=500, freeze=True, compress=False):
    host = host_of(og_link)
    started_at = now()
    run_id = datetime.fromisoformat(started_at).strftime("%Y-%m-%d_%H%M%S")
    corpus = Corpus(host, run_id, enabled=freeze, compress=compress)
    crawl = Crawl(og_link, beam=beam, max_depth=max_depth, max_pages=max_pages, corpus=corpus)
    crawl.run()
    corpus.write_run_metadata({
        "og_link": og_link, "run_id": run_id, "started_at": started_at, "finished_at": now(),
        "beam": beam, "max_depth": max_depth, "max_pages": max_pages,
        "depth_reached": crawl.depth, "pages_scraped": crawl.pages_scraped,
        "stop_reason": crawl.stop_reason, "language": crawl.url_filter.language,
        "run_config": crawl.analysis.config.dump(),
    })
    print(f"frozen websides: {corpus.saved}")
    return corpus


# UNIVERSITIES = [
#     # "https://www.pg.edu.pl/",
#     "https://www.uah.es/en/estudios/estudios-oficiales/grados/",
#     "https://tiss.tuwien.ac.at/curriculum/studyCodes.xhtml?dswid=8593&dsrid=898",
#     # TODO: uzupelnic partnerami z lista_umow_erasmus.pdf
# ]


if __name__ == '__main__':
    with open("app/data/university_list.json", "r", encoding="utf-8") as file:
        UNIVERSITIES = [uni["link"] for uni in json.load(file)]
    for og_link in UNIVERSITIES:
        print(f"\n=== {og_link} ===")
        corpus = frozen_crawl(og_link)
        if corpus.saved:
            export_labels(corpus.host, run=corpus.run_id)
