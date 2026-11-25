"Helper functions used across scraping logic"
import hashlib
import tldextract
import httpx
from urllib.parse import urlparse, parse_qsl, urlencode, unquote_plus
from datetime import datetime, timezone
import json
import re
import logging

logger = logging.getLogger(__name__)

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

def get_url_template(link):
    parsed = urlparse(link)
    template_path = re.sub(r"\d+", "#", parsed.path.rstrip("/"))
    template_bigrams = get_link_bigrams(parsed.query)
    return host_of(link), template_path, tuple(template_bigrams)

# def match_url_template(link, template_link):
#     link_host, link_path, link_bigrams = get_url_template(link)
#     template_host, template_path, template_bigrams = get_url_template(template_link)
#     return link_host == template_host and link_path == template_path and link_bigrams == template_bigrams


def get_link_bigrams(link):
    pairs = []
    for part in link.split("&"):
        if not part:
            continue
        key, _, value = part.partition("=")
        value = unquote_plus(value)
        pairs.append((unquote_plus(key), "#" if re.search(r"\d", value) else value))
    return sorted(pairs)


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

def is_pdf(url, client=None):
    if urlparse(url).path.lower().endswith(".pdf"):
        return True
    if client is None:
        return False
    non_pdfs = (".html", ".php", ".xslt", ".xml", ".jpeg", ".png", ".xhtml", ".jpg", ".csv", ".doc", ".docs")
    if urlparse(url).path.lower().endswith(non_pdfs):
        return False
    try:
        with client.stream("GET", url) as response:
            return 'pdf' in response.headers.get('content-type', '').lower()
    except Exception as error:
        logger.debug(f"content-type check failed, treated as page: {url} ({error!r})")
        return False


def pdf_filename(url, max_len=120):
    name = urlparse(url).path.strip("/").replace("/", "_")
    if len(name) <= max_len and not urlparse(url).query and name.lower().endswith(".pdf"):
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