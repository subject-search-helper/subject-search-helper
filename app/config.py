'''Do czytania env itd'''

import os

from dotenv import load_dotenv

load_dotenv()

LLM_URL = (os.environ.get("LLM_URL") or "http://127.0.0.1:8080").rstrip("/")
LLM_TIMEOUT = 30
MATCH_VRAM_MIB = 3500

ACTIVE_RERANKER = "bge"
ACTIVE_ENCODER = "e5"
RANKING = "e5_ft+bge_ft"
USE_FINETUNED = True

CARD_JUDGE_MODEL = "qwen2.5-3b"
EMB_MODEL = "qwen3-emb-0.6b"
RER_MODEL = "qwen3-rr-4b"
EXTRACT_MODEL = "qwen3-1.7b"

TOKENIZER = "Qwen/Qwen3-Embedding-0.6B"

#extraction constants
THRESHOLD = 0.8
MARGIN = 0.2
MAX_RUN_PAGES = 300
MAX_RERUN_PAGES = 6000
BEAM = 20
BEAM_SEARCH_GOAL_NUM = 20
MAX_DEPTH = 5

