import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
#crawler
CRAWLER_DIR = ROOT / "app" / "crawler"
KEYWORDS_DIR = CRAWLER_DIR / "keywords"
KEYWORDS_FILE = KEYWORDS_DIR / "keywords.json"
ANTY_KEYWORDS_FILE = KEYWORDS_DIR / "anty_keywords.json"
CORPUS_DIR = CRAWLER_DIR / "corpus"
GOAL_PAGES_FILE = CRAWLER_DIR / "goal_pages.json"


SAVE_DIR = ROOT / "app" / "offline" / "store"
LABELS_DIR = ROOT / "app" / "data" / "labels"
CATALOG_DIR = ROOT / "app" / "data" / "catalogs"
TESTS_DIR = LABELS_DIR / "labels_tests"
BFS_DIR = LABELS_DIR / "bfs"
UNIVERSITY_LIST = ROOT / "app" / "data" / "university_list.json"
EXAMPLE_INPUT = ROOT / "app" / "data" / "example_input.json"

RESULTS_DIR = ROOT / "app" / "benchmarks" / "results"
DOM_VS_BFS_DIR = RESULTS_DIR / "dom_vs_bfs"
CONFIG_CLUSTERS_DIR = RESULTS_DIR / "config_clusters"

RESULT_DIR = ROOT / "app" / "scraper" / "results"
PAGES_DIR = ROOT / "app" / "scraper" / "pages"
MODEL_PATH = "/data/alesloms/sgai-qwen3-1.7b"
EXTRACT_MODEL = os.environ.get("EXTRACT_MODEL", str(ROOT / "models" / "sgai-qwen3-1.7b"))

LLAMA_SERVER_BIN = os.environ.get("LLAMA_SERVER_BIN")
LLM_PRESETS = ROOT / "app" / "llm" / "models.ini"

FT_MODELS_DIR = Path(os.getenv("FT_MODELS_DIR") or ROOT / "app" / "embeddings" / "finetuned_models")
PROMPTS_FILE = ROOT / "app" / "embeddings" / "prompts.json"
PDF_ANCHORS_FILE = ROOT / "app" / "pdf_extractor" / "pdf_anchors.json"

CATALOG = CATALOG_DIR / "uio.no.jsonl"
QUERIES = ROOT / "tests" / "matching_eval" / "data" / "queries_pg.jsonl"

WEB_RESULTS_DIR = ROOT / "app" / "data" / "results"
NAMES_PATH = ROOT / "app" / "web" / "universities.json"
FRONTEND_DIR = ROOT / "frontend" / "dist"

LOGS_DIR = ROOT / "logs"
APP_LOG_FILE = LOGS_DIR / "app.log"
LLAMA_LOG_FILE = LOGS_DIR / "llama_server.log"
