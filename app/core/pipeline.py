'''Startin point of teh web search and grading'''
#uv run python -m app.core.pipeline
import os
import re
import json
import random
import asyncio
import numpy as np
from urllib.parse import urlparse, parse_qsl
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import Counter, defaultdict
from app.crawler.crawler import Crawl, SCRAPER_DIR
from app.crawler.helpers import host_of, normalize, url_key, is_pdf, now
from app.crawler.crawler_tests import build_corpus, export_labels
from app.scraper.generate_schema import link_extract_data, MODEL_PATH
from app.embeddings.run_embeddings import run_embeddings, rerank
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import torch

def pipeline(domains, save_crawl=True):
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="eager").to("cuda")
    except:
        tokenizer = None
        model = None


    for domain in domains:
        domain_handle(domain, tokenizer, model, save_crawl)


def domain_handle(og_link, tokenizer = None, model = None, save_crawl=True):
    if save_crawl:
        corpus, templates, crawl = build_corpus(og_link)
        if corpus.saved:
            export_labels(corpus.host, run=corpus.run_id)
        goal_pages = crawl.goal_pages
        pdfs = [pdf for pdf in crawl.all_pdfs if pdf.score == 2]
    else:
        crawl = Crawl(og_link, beam = 2, max_depth= 5, max_pages= 600)
        templates = crawl.run()
        goal_pages, pdfs = crawl.rerun(templates, max_pages=15000)
    if model is not None and tokenizer is not None:
        for page in goal_pages:
            link_extract_data(page, model, tokenizer)

    def to_json(c):
        d = asdict(c)
        if "vector" in d:
            d["vector"] = c.vector.tolist() if c.vector is not None else None
        return d

    #ogarnac per domena
    goals = goal_pages + pdfs
    with open(os.path.join(SCRAPER_DIR, "goal_pages.json"), "w", encoding="utf-8") as f:
        json.dump([to_json(g) for g in goals], f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if isinstance(o, np.generic) else str(o))


if __name__ == '__main__':
    domains = ["https://www.uio.no/studier/emner/matnat/ifi/IN5320/index.html"] 
    pipeline(domains, save_crawl = True)