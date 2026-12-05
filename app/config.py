'''Do czytania env itd'''

import os

from dotenv import load_dotenv

load_dotenv()

#LLM
LLM_URL = (os.environ.get("LLM_URL") or "http://127.0.0.1:8080").rstrip("/")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT") or 30)

JUDGE_MODEL = os.environ.get("JUDGE_MODEL") or "qwen3-4b"
CARD_JUDGE_MODEL = os.environ.get("CARD_JUDGE_MODEL") or "qwen2.5-3b"
EMB_MODEL = os.environ.get("EMB_MODEL") or "qwen3-emb-0.6b"
RER_MODEL = os.environ.get("RER_MODEL") or "qwen3-rr-4b"

#extraction constants
THRESHOLD = 0.8
MARGIN = 0.2
MAX_RUN_PAGES = 500
MAX_RERUN_PAGES = 6000
BEAM = 20
BEAM_SEARCH_GOAL_NUM = 20
MAX_DEPTH = 5