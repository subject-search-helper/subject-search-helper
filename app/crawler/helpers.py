"Helper functions used across scraping logic"
import hashlib
import tldextract
from urllib.parse import urlparse, parse_qsl, urlencode
from datetime import datetime, timezone
import json
import re
import hashlib

NOISE_PARAMS = {"fontsize", "contrast", "returnto", "gclid", "fbclid", "gbraid", "wbraid",
                "pk_campaign", "pk_kwd"}
NOISE_PREFIXES = ("utm_", "gad_")
OFFLINE_SUFFIX_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())

def host_of(url):
    return urlparse(url).netloc.lower().removeprefix("www.")

def get_site_domain(url):
    ext = OFFLINE_SUFFIX_EXTRACT(url)
    main_domain = ext.top_domain_under_public_suffix
    if main_domain:
        return main_domain
    return host_of(url)

def in_site(url, site):
    host = host_of(url)
    return host == site or host.endswith("." + site)


def url_shape(url):
    p = urlparse(url)
    path = re.sub(r"\d+", "#", p.path.rstrip("/"))
    query = sorted((key, "#" if re.search(r"\d", value) else value)
                   for key, value in parse_qsl(p.query, keep_blank_values=True))
    return host_of(url), path, tuple(query)


def strip_noise(url):
    p = urlparse(url)
    params = parse_qsl(p.query, keep_blank_values=True)
    query = [(k, v) for k, v in params
             if k.lower() not in NOISE_PARAMS and not k.lower().startswith(NOISE_PREFIXES)]
    if len(query) == len(params):
        return url
    return p._replace(query=urlencode(query)).geturl()

def normalize(url):
    p = urlparse(strip_noise(url))
    return p._replace(netloc=host_of(url), path=p.path.rstrip("/") or "/", fragment="").geturl()

def url_key(url):
    return hashlib.sha1(normalize(url).encode("utf-8")).hexdigest()[:16]

def is_pdf(url):
    return urlparse(url).path.lower().endswith(".pdf")

def pdf_filename(url, max_len=120):
    name = urlparse(url).path.strip("/").replace("/", "_")
    if len(name) <= max_len:
        return name
    compact = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    return f"{name[:max_len - len(compact) - 5]}_{compact}.pdf"

def canonical(url):
    p = urlparse(normalize(url))
    return p._replace(query=urlencode(sorted(parse_qsl(p.query, keep_blank_values=True)))).geturl()

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]