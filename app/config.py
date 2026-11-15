'''Do czytania env itd'''

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]

LLAMA_SERVER_BIN = os.environ.get("LLAMA_SERVER_BIN")
LLM_URL = (os.environ.get("LLM_URL") or "http://127.0.0.1:8080").rstrip("/")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT") or 30)
LLM_PRESETS = ROOT / "app" / "llm" / "models.ini"

JUDGE_MODEL = os.environ.get("JUDGE_MODEL") or "qwen3-4b"
CARD_JUDGE_MODEL = os.environ.get("CARD_JUDGE_MODEL") or "qwen2.5-3b"
EMB_MODEL = os.environ.get("EMB_MODEL") or "qwen3-emb-0.6b"
RER_MODEL = os.environ.get("RER_MODEL") or "qwen3-rr-4b"
