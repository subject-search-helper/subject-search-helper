import argparse
import gzip
import json
import os
import shutil
from collections import Counter

from app.crawler.helpers import read_jsonl
from app.paths import SAVE_DIR

INDEXES = (("html", "pages.jsonl"), ("pdf", "pdfs.jsonl"))


def load_index(path):
    if not os.path.exists(path):
        return {}
    return {entry["key"]: entry for entry in read_jsonl(path)}


def has_record(directory, kind, key):
    return any(os.path.exists(os.path.join(directory, folder, key + extension))
               for folder in (kind, f"{kind}_failed") for extension in (".json.gz", ".json"))


def write(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False))


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def link_file(source, target):
    if os.path.abspath(source) == os.path.abspath(target) or os.path.exists(target):
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def failed_record(key, entry):
    return {"key": key, "url": entry["url"], "success": False, "status_code": entry.get("status_code"),
            "redirected_url": None, "error_message": entry.get("error_message"), "time": entry.get("fetched_at")}


def convert_host(source, target, dry_run=False):
    stats = Counter()
    scores = load_index(os.path.join(source, "scores.jsonl"))
    markdowns = load_index(os.path.join(source, "pdf_md.jsonl"))
    for kind, index_name in INDEXES:
        for key, entry in load_index(os.path.join(source, index_name)).items():
            if has_record(target, kind, key):
                stats[f"{kind}_already_new"] += 1
                continue
            if not entry["success"]:
                stats[f"{kind}_failed"] += 1
                if not dry_run:
                    write(os.path.join(target, f"{kind}_failed", key + ".json.gz"), failed_record(key, entry))
                continue
            html = raw_md = None
            if kind == "html":
                page = {"html": "", "raw_md": ""}
                if entry.get("file"):
                    page_path = os.path.join(source, entry["file"])
                    if not os.path.exists(page_path):
                        stats["html_file_missing"] += 1
                        continue
                    with open(page_path, encoding="utf-8") as f:
                        page = json.load(f)
                html, raw_md = page.get("html"), page.get("raw_md")
            else:
                pdf_path = os.path.join(source, entry["file"])
                if not os.path.exists(pdf_path):
                    stats["pdf_file_missing"] += 1
                elif not dry_run:
                    link_file(pdf_path, os.path.join(target, "pdf", key + ".pdf"))
                markdown = markdowns.get(key)
                if markdown and os.path.exists(os.path.join(source, markdown["file"])):
                    raw_md = read_text(os.path.join(source, markdown["file"]))
            score = scores.get(key, {}).get("score")
            stats[kind] += 1
            stats[f"{kind}_no_score"] += score is None
            if not dry_run:
                write(os.path.join(target, kind, key + ".json.gz"),
                      {"key": key, "url": entry["url"], "success": True, "status_code": entry.get("status_code"),
                       "redirected_url": entry.get("redirected_url"), "error_message": entry.get("error_message") or None,
                       "title": entry.get("title"), "score": score, "raw_md": raw_md, "html": html,
                       "time": entry.get("fetched_at")})
    source_is_pdf = os.path.join(source, "is_pdf.jsonl")
    target_is_pdf = os.path.join(target, "is_pdf.jsonl")
    if os.path.abspath(source_is_pdf) != os.path.abspath(target_is_pdf) and os.path.exists(source_is_pdf):
        known = load_index(target_is_pdf)
        new = [entry for key, entry in load_index(source_is_pdf).items() if key not in known]
        stats["is_pdf_added"] = len(new)
        if new and not dry_run:
            os.makedirs(target, exist_ok=True)
            with open(target_is_pdf, "a", encoding="utf-8") as f:
                for entry in new:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hosts", nargs="*")
    parser.add_argument("--source", default=str(SAVE_DIR))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    hosts = args.hosts or sorted(host for host in os.listdir(args.source)
                                 if any(os.path.exists(os.path.join(args.source, host, name)) for _, name in INDEXES))
    for host in hosts:
        stats = convert_host(os.path.join(args.source, host), os.path.join(SAVE_DIR, host), args.dry_run)
        print(host, dict(stats))
