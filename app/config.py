'''Do czytania env itd'''

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]

FT_MODELS_DIR = Path(os.getenv("FT_MODELS_DIR") or Path(__file__).parent / "embeddings" / "finetuned_models")

LLAMA_SERVER_BIN = os.environ.get("LLAMA_SERVER_BIN")
LLM_URL = (os.environ.get("LLM_URL") or "http://127.0.0.1:8080").rstrip("/")
LLM_TIMEOUT = 30
LLM_PRESETS = ROOT / "app" / "llm" / "models.ini"

CARD_JUDGE_MODEL = "qwen2.5-3b"
EMB_MODEL = "qwen3-emb-0.6b"
RER_MODEL = "qwen3-rr-4b"

TOKENIZER = "Qwen/Qwen3-Embedding-0.6B"

#extraction constants
THRESHOLD = 0.8
MARGIN = 0.2
MAX_RUN_PAGES = 500
MAX_RERUN_PAGES = 6000
BEAM = 20
BEAM_SEARCH_GOAL_NUM = 20
MAX_DEPTH = 5

