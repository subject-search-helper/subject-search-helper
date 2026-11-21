import os
import gzip
import json
from dataclasses import asdict
from collections import defaultdict
from datetime import datetime
from app.embeddings.run_embeddings import get_comparison_text
from app.crawler.crawler import Crawl, Page_candidate, Pdf_candidate
from app.crawler.val_data import load_labels
from app.crawler.helpers import host_of, normalize, url_key, now, canonical
import app.config as config


RESULTS_DIR = os.path.join(config.ROOT, "app", "benchmarks", "results", "first_run_variants")