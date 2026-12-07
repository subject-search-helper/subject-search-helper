import argparse
import json
import threading
import webbrowser
from pathlib import Path

import uvicorn

from app import config
from app.paths import EXAMPLE_INPUT

#uv run python -m app.main

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_gui", action = "store_true")
    parser.add_argument("--input", type = Path, default = EXAMPLE_INPUT)
    parser.add_argument("--save_data", action = "store_true")
    parser.add_argument("--domain_config", choices = ("all", "same_host"), default = "all")
    parser.add_argument("--switch_language", action = "store_true")
    parser.add_argument("--beam", type = int, default = config.BEAM)
    parser.add_argument("--threshold", type = float, default = config.THRESHOLD)
    parser.add_argument("--margin", type = float, default = config.MARGIN)
    parser.add_argument("--max_depth", type = int, default = config.MAX_DEPTH)
    parser.add_argument("--rerun_pages", type = int, default = config.MAX_RERUN_PAGES)
    args = parser.parse_args()

    if args.no_gui:
        from app.core.pipeline import pipeline
        with open(args.input, encoding = "utf-8") as f:
            data = json.load(f)
        pipeline(data["domains"], data["students"], save_crawl = args.save_data, skip_gpu=True, domain_config = args.domain_config,
                 switch_language = args.switch_language, beam = args.beam, threshold = args.threshold, margin = args.margin,
                 max_depth = args.max_depth, rerun_pages = args.rerun_pages)
    else:
        threading.Timer(1.5, webbrowser.open, args = ["http://localhost:8001"]).start()
        uvicorn.run("app.web.server:app", port = 8001)
