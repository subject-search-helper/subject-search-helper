import os

from app.config import ROOT

SCRAPER_DIR = os.path.join(ROOT, "app", "crawler")
LINKS_DIR = os.path.join(SCRAPER_DIR, "links")
CORPUS_DIR = os.path.join(SCRAPER_DIR, "corpus")
KEYWORDS_DIR = os.path.join(SCRAPER_DIR, "keywords")
PDF_DIR = os.path.join(SCRAPER_DIR, "pdf")

SAVE_DIR = os.path.join(ROOT, "app", "offline", "store")

LABELS_DIR = os.path.join(ROOT, "app", "data", "labels")
TESTS_DIR = os.path.join(LABELS_DIR, "labels_tests")
CATALOG_DIR = os.path.join(ROOT, "app", "data", "catalogs")

RESULTS_DIR = os.path.join(ROOT, "app", "benchmarks", "results")
DOM_VS_BFS_DIR = os.path.join(RESULTS_DIR, "dom_vs_bfs")

MODEL_PATH = "/data/alesloms/sgai-qwen3-1.7b"
RESULT_DIR = os.path.join(ROOT, "app", "scraper", "results")
PAGES_DIR = os.path.join(ROOT, "app", "scraper", "pages")
EXTRACT_MODEL = os.environ.get("EXTRACT_MODEL", os.path.join(ROOT, "models", "sgai-qwen3-1.7b"))

FT_MODELS_DIR = os.getenv("FT_MODELS_DIR") or os.path.join(ROOT, "app", "embeddings", "finetuned_models")
PROMPTS_FILE = os.path.join(ROOT, "app", "embeddings", "prompts.json")

CATALOG = os.path.join(CATALOG_DIR, "uio.no.jsonl")
QUERIES = os.path.join(ROOT, "tests", "matching_eval", "data", "queries_pg.jsonl")
