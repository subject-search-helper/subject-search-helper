#uv run python -m app.crawler.crawler_tests
from crawl4ai.__version__ import __version__ as CRAWL4AI_VERSION
import os
import gzip
import json
import logging
from dataclasses import asdict
from collections import defaultdict
from datetime import datetime
from app.embeddings.run_embeddings import get_comparison_text
from app.crawler.crawler import Crawl
from app.crawler.goal_template import log_clusters
from app.crawler.val_data import export_labels, run_dir, final_scores
from app.crawler.helpers import host_of, normalize, url_key, now

logger = logging.getLogger(__name__)

SCRAPER_DIR = os.path.dirname(__file__)
CORPUS_DIR = os.path.join(SCRAPER_DIR, "corpus")

# FORM_NAMES = ("html", "cleaned_html", "filtered_html", "raw_md", "fit_md", "schema_html")
FORM_NAMES = ("html", "raw_md")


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
        self.root = os.path.join(CORPUS_DIR, host, run_id)
        self.pages_dir = os.path.join(self.root, "pages")
        self.saved = 0
        self.entries = {}          # key -> last manifest entry, reused for cache visits in the rerun
        if self.enabled:
            os.makedirs(self.pages_dir, exist_ok=True)
        self.set_phase("run")

    def set_phase(self, phase):
        self.phase = phase
        self.manifest_path = os.path.join(self.root, f"manifest_{phase}.jsonl")
        self.pdfs_path = os.path.join(self.root, f"pdfs_{phase}.jsonl")
        self.saved_pdfs = set()
        logger.info(f"corpus phase '{phase}': {self.root if self.enabled else 'disabled'}")
        if self.enabled:
            open(self.manifest_path, "w", encoding="utf-8").close()
            open(self.pdfs_path, "w", encoding="utf-8").close()

    def append(self, path, entry):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def page_path(self, key):
        return os.path.join(self.pages_dir, f"{key}.json" + (".gz" if self.compress else ""))

    def save_page(self, result, link, score = None, child_links = None):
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
            "score": score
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
                 ("key", "url", "host", "depth", "parent", "status_code", "title", "fetched_at", "score")}
        entry["file"] = os.path.relpath(path, self.root).replace("\\", "/")
        entry["n_tables"] = len(record["tables"])
        entry["chars"] = {name: len(forms[name]) for name in FORM_NAMES}
        entry["children"] = sorted({url_key(child["href"]) for child in child_links or []} - {key})
        self.append(self.manifest_path, entry)
        self.entries[key] = entry
        self.saved += 1
        logger.debug(f"corpus page #{self.saved}: {url} -> {entry['file']}")
        return entry

    def save_visit(self, page):
        if not self.enabled:
            return None
        known = self.entries.get(url_key(page.url))
        if known is None:
            logger.warning(f"cache visit of a page not in the corpus, not logged: {page.url}")
            return None
        entry = dict(known, depth=page.depth, parent=page.parent, score=page.score, fetched_at=now())
        self.append(self.manifest_path, entry)
        return entry

    def save_pdf(self, pdf):
        if not self.enabled or pdf.url in self.saved_pdfs:
            return
        self.saved_pdfs.add(pdf.url)
        entry = asdict(pdf)
        entry["host"] = self.host
        entry["fetched_at"] = now()
        self.append(self.pdfs_path, entry)

    def write_scores(self):
        if not self.enabled:
            return
        scores = final_scores(self.root, self.phase)
        with open(os.path.join(self.root, f"scores_{self.phase}.json"), "w", encoding="utf-8") as f:
            json.dump(scores, f, indent=0)
        values = list(scores.values())
        logger.info(f"scores_{self.phase}.json written ({len(scores)} entries: {values.count(2)} goals, "
                    f"{values.count(1)} ancestors, {values.count(0)} other)")

    def write_run_metadata(self, fields):
        if not self.enabled:
            return
        metadata = {"host": self.host, "pages_saved": self.saved,
                    "crawl4ai_version": CRAWL4AI_VERSION,
                    "comparison_text": get_comparison_text(),
                    "forms": list(FORM_NAMES)}
        metadata.update(fields)
        with open(os.path.join(self.root, "run.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)


def build_corpus(og_link, beam=5, max_depth=5, max_pages=500, rerun=True, rerun_pages=15000,
                 freeze=True, compress=False, domain_config="all"):
    host = host_of(og_link)
    started_at = now()
    clusters = defaultdict(list)
    run_id = datetime.fromisoformat(started_at).strftime("%Y-%m-%d_%H%M%S")
    logger.info(f"build corpus {host} (run {run_id}, rerun: {rerun}, freeze: {freeze})")
    corpus = Corpus(host, run_id, enabled=freeze, compress=compress)
    crawl = Crawl(og_link, beam=beam, max_depth=max_depth, max_pages=max_pages, corpus=corpus,
                  domain_config=domain_config)
    templates = crawl.run()
    corpus.write_scores()
    clusters = {"first_run": save_clusters(templates)}
    templates.plot.save(os.path.join(corpus.root, "clusters_first_run.pdf"), templates.clusters)
    stats = {"depth_reached": crawl.depth, "pages_scraped": crawl.pages_scraped, "stop_reason": crawl.stop_reason,
             "root_fetches": crawl.root_fetches}
    if rerun:
        corpus.set_phase("rerun")
        goal_pages, goal_pdfs = crawl.rerun(templates, max_pages=rerun_pages)
        log_clusters(templates)
        corpus.write_scores()
        clusters["rerun_done"] = save_clusters(templates)
        templates.plot.save(os.path.join(corpus.root, "clusters_rerun.pdf"), templates.clusters)
        stats["rerun"] = {"max_pages": rerun_pages, "depth_reached": crawl.depth,
                          "pages_scraped": crawl.pages_scraped, "stop_reason": crawl.stop_reason,
                          "goal_pages": len(goal_pages), "goal_pdfs": len(goal_pdfs),
                          "root_fetches": crawl.root_fetches}
    corpus.write_run_metadata({
        "og_link": og_link, "run_id": run_id, "started_at": started_at, "finished_at": now(),
        "beam": beam, "max_depth": max_depth, "max_pages": max_pages, "domain_config": domain_config, **stats,
        "language": crawl.url_filter.language,
        "run_config": crawl.analysis.config.dump(),
    })
    with open(os.path.join(corpus.root, "clusters.json"), "w", encoding="utf-8") as f:
        json.dump(clusters, f, ensure_ascii=False, indent=2, default=str)

    logger.info(f"{host}: frozen websides: {corpus.saved}, finished in "
                f"{datetime.fromisoformat(now()) - datetime.fromisoformat(started_at)}")
    return corpus, templates, crawl

def save_clusters(templates):
    '''Copies cluster state, so the rerun cannot change an earlier state.'''
    return {"threshold": templates.threshold, "margin": templates.margin,
            "clusters": [{"id": i,
                            "num_all_links": len(cluster.all_links), "num_goals": len(cluster.goal_links),
                            "num_expanded": len(cluster.expanded), "num_ancestors": len(cluster.ancestor_links),
                            "links": sorted(cluster.all_links), "goals": sorted(cluster.goal_links),
                            "expanded": sorted(cluster.expanded), "ancestors": sorted(cluster.ancestor_links),
                            "centroid": dict(cluster.centroid)}
                            for i, cluster in enumerate(templates.clusters)]}


# UNIVERSITIES = [
#     # "https://www.pg.edu.pl/",
#     "https://www.uah.es/en/estudios/estudios-oficiales/grados/",
#     "https://tiss.tuwien.ac.at/curriculum/studyCodes.xhtml?dswid=8593&dsrid=898",
#     # TODO: uzupelnic partnerami z lista_umow_erasmus.pdf
# ]


if __name__ == '__main__':
    from app import logging_config
    with open("app/data/university_list.json", "r", encoding="utf-8") as file:
        UNIVERSITIES = [uni["link"] for uni in json.load(file)]
    logger.info(f"{len(UNIVERSITIES)} universities to crawl")
    for i, og_link in enumerate(UNIVERSITIES, 1):
        logger.info(f"=== [{i}/{len(UNIVERSITIES)}] {og_link} ===")
        corpus, templates, crawl = build_corpus(og_link)
        if corpus.saved:
            export_labels(corpus.host, run=corpus.run_id)
