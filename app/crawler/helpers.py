"Helper functions used across scraping logic"
import hashlib
import json
import logging
import re
from datetime import UTC, datetime
from urllib.parse import parse_qsl, urlencode, urlparse
from app.crawler.data_types import Fetch_result
import httpx
import numpy as np
import tldextract
from lxml.html import HtmlElement

from app.crawler.utils import *

logger = logging.getLogger(__name__)


def dom_token(node: HtmlElement) -> str:
    '''
    Creates token of a DOM node used in dom paths - tag with its classes and id.

    Args:
        node (HtmlElement): node of parsed html tree

    Returns:
        str: token in format tag.class1 class2#id
    '''
    classes = (node.get("class") or "").split() #example: <div class="course ui-widget" id="main">
    ident = (node.get("id") or "").strip()
    return node.tag + ("." + " ".join(classes) if classes else "") + ("#" + ident if ident else "")


def scope_prefix(url: str) -> str:
    '''
    Gets directory part of url path, used for faculty_only domain config.

    Args:
        url (str): string of site link

    Returns:
        str: url path up to and including its last "/"
    '''
    path = urlparse(url).path or "/"
    return path[:path.rfind("/") + 1]


def host_of(url: str) -> str:
    '''
    Gets host of url.

    Args:
        url (str): string of site link

    Returns:
        str: lowercased host without "www." prefix
    '''
    return urlparse(url).netloc.lower().removeprefix("www.")

def get_site_domain(url: str) -> str:
    '''
    Gets main domain of url

    Args:
        url (str): string of site link

    Returns:
        str: main domain, or host if it can not be extracted
    '''
    no_fetch_extract = tldextract.TLDExtract(suffix_list_urls=())
    ext = no_fetch_extract(url)
    main_domain = ext.top_domain_under_public_suffix
    if main_domain:
        return main_domain
    return host_of(url)

def in_site(url: str, site: str) -> bool:
    '''
    Checks if url belongs to site domain or its subdomain.

    Args:
        url (str): string of site link
        site (str): main domain of site

    Returns:
        bool: True if host of url is site or its subdomain
    '''    
    host = host_of(url)
    return host == site or host.endswith("." + site)



def strip_noise(url: str) -> str:
    '''
    Removes tracking and display query parameters from url.

    Args:
        url (str): string of site link

    Returns:
        str: url without noise parameters
    '''
    p = urlparse(url)
    params = parse_qsl(p.query, keep_blank_values=True)
    query = [(k, v) for k, v in params
             if k.lower() not in NOISE_PARAMS and not k.lower().startswith(NOISE_PREFIXES)]
    if len(query) == len(params):
        return url
    return p._replace(query=urlencode(query)).geturl()

def normalize(url: str) -> str:
    '''
    Normalizes url for comparing links - removes noise parameters, "www.", trailing "/" and fragment.

    Args:
        url (str): string of site link

    Returns:
        str: normalized url
    '''
    p = urlparse(strip_noise(url))
    return p._replace(netloc=host_of(url), path=p.path.rstrip("/") or "/", fragment="").geturl()

def url_key(url: str) -> str:
    '''
    Creates short key of url, used to identify pages in cache and offline tests

    Args:
        url (str): string of site link

    Returns:
        str: first 16 characters of sha1 hash of normalized url
    '''
    return hashlib.sha1(normalize(url).encode("utf-8")).hexdigest()[:16]

def is_pdf(url: str, client: httpx.Client | None = None) -> bool:
    '''
    Checks link if it contains pdf, to determine grading function.
    First cheaply by link ending, then by html content-type header.

    Args:
        url (str): string of site link
        client (httpx.Client, optional): http connection session object. Defaults to None.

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


def pdf_filename(url: str, max_len: int = 120) -> str:
    '''
    Compact pdf filename, because too long filenames crushed the system.

    Args:
        url (str): string of site link
        max_len (int, optional): Maximum length of filename. Defaults to 120.

    Returns:
        str: url path as filename, or its shortened version with url hash, if it is too long,
        has query or does not end with .pdf
    '''    
    name = urlparse(url).path.strip("/").replace("/", "_")
    if len(name) <= max_len and not urlparse(url).query and name.lower().endswith(".pdf"):
        return name
    compact = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    return f"{name[:max_len - len(compact) - 5]}_{compact}.pdf"



def now() -> str:
    '''
    Current time, used as time of visit.

    Returns:
        str: time with seconds precision
    '''
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_jsonl(path: str) -> list[dict]:
    '''
    Reads jsonl file, skipping empty lines.

    Args:
        path (str): path to the jsonl file

    Returns:
        list[dict]: one dictionary per line
    '''    
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson_upper_bound(goals: int, n: int, z: float = 1.645) -> float:
    '''
    Function determines Wilson upper bound of cluster, to determine wheather link if worth downloading or not.

    Args:
        goals (int): number of goals/ancestors in cluster
        n (int): number of all links/all expanded links in clustrt
        z (float, optional): Constant from wilson equation for 95% one sided bound. Defaults to 1.645.

    Returns:
        upper_bound (float): Wilson upper bound of cluster
    '''
    if n == 0:
        return 1.0
    p = goals/n
    denominator = 1 + z**2/n
    centre_adjusted_probability = p + z*z / (2*n)
    adjusted_standard_deviation = np.sqrt((p*(1 - p) + z*z / (4*n)) / n)
    upper_bound = (centre_adjusted_probability + z*adjusted_standard_deviation) / denominator
    return upper_bound


def wilson_lower_bound(goals: int, n: int, z: float = 1.645) -> float:
    '''
    Function determines Wilson lower bound of cluster, to determine queue of link downloading.

    Args:
        goals (int): number of goals/ancestors in cluster
        n (int): number of all links/all expanded links in clustrt
        z (float, optional): Constant from wilson equation for 95% one sided bound. Defaults to 1.645.

    Returns:
        lower_bound (float): Wilson lower bound of cluster
    '''
    if n == 0:
        return 0.0
    p = goals/n
    denominator = 1 + z**2/n
    centre_adjusted_probability = p + z*z / (2*n)
    adjusted_standard_deviation = np.sqrt((p*(1 - p) + z*z / (4*n)) / n)
    lower_bound = max(0.0, (centre_adjusted_probability - z*adjusted_standard_deviation) / denominator)
    return lower_bound

def from_crawl(result) -> Fetch_result:
    '''
    Creates dataclass object from online crawl used to save record for offline comparisons

    Args:
        result (CrawlResult): result of crawl4ai arun for one url

    Returns:
        Fetch_result: url, status, error, html, raw markdown (only for successful fetch) and page title
    '''
    markdown = result.markdown.raw_markdown if result.success and result.markdown else None
    return Fetch_result(url=result.url, success=result.success, status_code=result.status_code,
                        redirected_url=result.redirected_url, error_message=result.error_message,
                        html=result.html, raw_md=markdown, title=(result.metadata or {}).get("title"))

def from_record(record) -> Fetch_result:
    '''
    Creates dataclass object from fetched record from offline save

    Args:
        record (dict): stored fetch result from Corpus.load_page, needs url and success keys, other fields are optional

    Returns:
        Fetch_result: fetch result with saved score, missing fields are None
    '''
    return Fetch_result(url=record["url"], success=record["success"], status_code=record.get("status_code"),
                        redirected_url=record.get("redirected_url"), error_message=record.get("error_message"),
                        html=record.get("html"), raw_md=record.get("raw_md"), title=record.get("title"),
                        score=record.get("score"))