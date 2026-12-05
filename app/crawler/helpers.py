"Helper functions used across scraping logic"
import hashlib
import json
import logging
import os
import re
from datetime import UTC, datetime
from urllib.parse import parse_qsl, unquote_plus, urlencode, urlparse
from app.crawler.utils import *
import numpy as np
import tldextract

logger = logging.getLogger(__name__)


def dom_token(node):
    '''
    _summary_

    Args:
        node (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    classes = (node.get("class") or "").split() #example: <div class="course ui-widget" id="main">
    ident = (node.get("id") or "").strip()
    return node.tag + ("." + " ".join(classes) if classes else "") + ("#" + ident if ident else "")


def scope_prefix(url):
    '''
    _summary_

    Args:
        url (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    path = urlparse(url).path or "/"
    return path[:path.rfind("/") + 1]


def host_of(url):
    '''
    _summary_

    Args:
        url (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    return urlparse(url).netloc.lower().removeprefix("www.")

def get_site_domain(url):
    '''
    _summary_

    Args:
        url (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    no_fetch_extract = tldextract.TLDExtract(suffix_list_urls=())
    ext = no_fetch_extract(url)
    main_domain = ext.top_domain_under_public_suffix
    if main_domain:
        return main_domain
    return host_of(url)

def in_site(url, site):
    '''
    _summary_

    Args:
        url (_type_): _description_
        site (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    host = host_of(url)
    return host == site or host.endswith("." + site)


def get_link_bigrams(link):
    '''
    _summary_

    Args:
        link (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    pairs = []
    for part in link.split("&"):
        if not part:
            continue
        key, _, value = part.partition("=")
        value = unquote_plus(value)
        pairs.append((unquote_plus(key), "#" if re.search(r"\d", value) else value))
    return sorted(pairs)


def strip_noise(url):
    '''
    _summary_

    Args:
        url (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    p = urlparse(url)
    params = parse_qsl(p.query, keep_blank_values=True)
    query = [(k, v) for k, v in params
             if k.lower() not in NOISE_PARAMS and not k.lower().startswith(NOISE_PREFIXES)]
    if len(query) == len(params):
        return url
    return p._replace(query=urlencode(query)).geturl()

def normalize(url):
    '''
    _summary_

    Args:
        url (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    p = urlparse(strip_noise(url))
    return p._replace(netloc=host_of(url), path=p.path.rstrip("/") or "/", fragment="").geturl()

def url_key(url):
    '''
    _summary_

    Args:
        url (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    return hashlib.sha1(normalize(url).encode("utf-8")).hexdigest()[:16]

def is_pdf(url, client=None):
    '''
    Checks link if it contains pdf, to determine grading function.
    First cheaply by link ending, then by html header.

    Args:
        url (str): _description_
        client (_type_, optional): _description_. Defaults to None.

    Returns:
        bool: True if link contains pdf.
    '''    
    if urlparse(url).path.lower().endswith(".pdf"):
        return True
    if client is None:
        return False
    non_pdfs = (".html", ".php", ".xhtml")
    if urlparse(url).path.lower().endswith(non_pdfs):
        return False
    try:
        with client.stream("GET", url) as response:
            return 'pdf' in response.headers.get('content-type', '').lower()
    except Exception as error:
        logger.debug(f"content-type check failed, treated as page: {url} ({error!r})")
        return False


def pdf_filename(url, max_len=120):
    '''
    Compact pdf filename, because too long filenames crushed the system.

    Args:
        url (_type_): _description_
        max_len (int, optional): _description_. Defaults to 120.

    Returns:
        _type_: _description_
    '''    
    name = urlparse(url).path.strip("/").replace("/", "_")
    if len(name) <= max_len and not urlparse(url).query and name.lower().endswith(".pdf"):
        return name
    compact = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    return f"{name[:max_len - len(compact) - 5]}_{compact}.pdf"

def canonical(url):
    '''
    _summary_

    Args:
        url (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    p = urlparse(normalize(url))
    return p._replace(query=urlencode(sorted(parse_qsl(p.query, keep_blank_values=True)))).geturl()

def now() -> str:
    '''
    _summary_

    Returns:
        str: _description_
    '''    
    return datetime.now(UTC).isoformat(timespec="seconds")

def read_jsonl(path):
    '''
    _summary_

    Args:
        path (_type_): _description_

    Returns:
        _type_: _description_
    '''    
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def wilson_upper_bound(goals, n, z = 1.645) -> float:
    '''
    Function determines Wilson lower bound of cluster, to determine wheather link if worth downloading or not.

    Args:
        goals (int): number of goals/ancestors in cluster
        n (int): number of all links/all expanded links in clustrt
        z (float, optional): Constant from wilson equation for 95% one sided bound. Defaults to 1.645.

    Returns:
        upper bound (float): Wilson upper bound of cluster
    '''
    if n == 0:
        return 1.0
    p = goals/n
    denominator = 1 + z**2/n
    centre_adjusted_probability = p + z*z / (2*n)
    adjusted_standard_deviation = np.sqrt((p*(1 - p) + z*z / (4*n)) / n)
    upper_bound = (centre_adjusted_probability + z*adjusted_standard_deviation) / denominator
    return upper_bound

def wilson_lower_bound(goals, n, z = 1.645):
    '''
    Function determines Wilson lower bound of cluster, to determine queue of link downloading.

    Args:
        goals (int): number of goals/ancestors in cluster
        n (int): number of all links/all expanded links in clustrt
        z (float, optional): Constant from wilson equation for 95% one sided bound. Defaults to 1.645.

    Returns:
        lower bound (float): Wilson lower bound of cluster
    '''
    if n == 0:
        return 0.0
    p = goals/n
    denominator = 1 + z**2/n
    centre_adjusted_probability = p + z*z / (2*n)
    adjusted_standard_deviation = np.sqrt((p*(1 - p) + z*z / (4*n)) / n)
    lower_bound = max(0.0, (centre_adjusted_probability - z*adjusted_standard_deviation) / denominator)
    return lower_bound