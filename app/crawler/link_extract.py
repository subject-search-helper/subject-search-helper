
import logging
from collections import defaultdict
from urllib.parse import urljoin, urlparse

import lxml.html
from crawl4ai.utils import normalize_url

from app.crawler.helpers import (
    DOMAIN_CONFIGS,
    SKIP_HREF,
    dom_token,
    get_site_domain,
    host_of,
    scope_prefix,
    strip_noise,
    url_key,
)
from app.crawler.utils import DIFF_DATA_TYPES

logger = logging.getLogger(__name__)

class Link_extract:
    
    def __init__(self, url: str, depth: int = 0, og_link: str | None = None, domain_config: str = "all"):
        if domain_config not in DOMAIN_CONFIGS:
            raise ValueError(f"unknown domain_config {domain_config!r}, expected one of {DOMAIN_CONFIGS}")
        self.url = url
        self.depth = depth
        self.og_link = og_link or url
        self.domain_config = domain_config
        self.host = get_site_domain(self.og_link)
        self.start_host = host_of(self.og_link)
        self.prefix = scope_prefix(self.og_link)


    def same_host(self, url: str) -> bool:
        '''
        Returns True if set criteria of site are delivered. 
        same_host - site is not on different subdomain
        faculty_only - site continues the same url as root

        Args:
            url (str): string of site link

        Returns:
            bool: True if criteria are satisfied, else False
        '''   
        host = host_of(url)
        if self.domain_config == "same_host":
            return host == self.start_host
        if self.domain_config == "faculty_only":
            return host == self.start_host and (urlparse(url).path or "/").startswith(self.prefix)
        return host == self.host or host.endswith("." + self.host)


    def links_from_html(self, html: str, base_url: str) -> list[dict]:
        '''
        Extracts urls from pages html

        Args:
            html (str): HTML of extracted site
            base_url (str): Link of extracted site

        Returns:
            list[dict]: Dictionaries containing data needed to safe link in the queue.
        '''        
        links = {}
        paths, abs_links, titles= self.get_dom_path_to_link(html, base_url)
        for link in abs_links:
            url = abs_links[link]
            url = strip_noise(url)
            if url and url not in links and self.same_host(url) and not url.endswith(DIFF_DATA_TYPES):
                links[url] = {"href": url, "title": titles[link], "depth": self.depth + 1,
                            "dom_paths": paths[link]}
        return list(links.values())


    def get_dom_path_to_link(self, html: str, base_url: str) -> tuple[defaultdict[str, list[list[str]]],
                                                                     dict[str, str], dict[str, str | None]]:
        '''
        Extracts all dom paths of all links found in a html with their found titles.

        Args:
            html (str): HTML of extracted site
            base_url (str): Link of extracted site
        Returns:
            dom_paths (defaultdict[str, list[list[str]]]): Dom paths of one link, as it may appear multiple times.
            links (dict[str, str]): Links found in html
            titles (dict[str, str | None]): Titles extracted from links
        '''        
        dom_paths = defaultdict(list)
        links = {}
        titles = {}
        # diff_node_links = {}
        if not html:
            logger.debug(f"{base_url}: empty html, no links")
            return dom_paths, links, titles
        try:
            tree = lxml.html.fromstring(html)
        except Exception as error:
            logger.warning(f"{base_url}: html could not be parsed ({error!r}), no links")
            return dom_paths, links, titles
        base_tags = tree.xpath("//head/base[@href]")
        if base_tags:
            base_tag = urljoin(base_url, base_tags[0].get("href").strip())
        else:
            base_tag = None
        for link_tag in tree.xpath("//a | //area | //frame | //iframe | //*[@data-href]"):
            relative_link = (link_tag.get("href") or link_tag.get("src") or "").strip()
            data_node = (link_tag.get("data-href") or "").strip()
            # diff_link_node = False
            if data_node and not (link_tag.get("href") or link_tag.get("src")):
                #handle situation of double nodes, taking only exterior
                parent_node = link_tag.getparent()
                if parent_node and (parent_node.get("data-href") or "").strip() == data_node:
                    continue
                # diff_link_node = True
                relative_link = data_node
            if not relative_link or relative_link.lower().startswith(SKIP_HREF):
                continue
            steps = []
            for node in reversed(list(link_tag.iterancestors())):
                steps.append (dom_token(node))
            steps.append(dom_token(link_tag))
            try:
                if base_tag and base_tag is not None:
                    absolute_url =  normalize_url(relative_link, base_tag)
                else:
                    absolute_url = normalize_url(relative_link, base_url)
                key = url_key(absolute_url)
                links[key]  = absolute_url
                titles[key] = link_tag.get("title")
            except Exception as error:
                logger.debug(f"{base_url}: skipped href {relative_link!r} ({error!r})")
                continue
            # if link_tag.tag in ("area", "frame", "iframe"):
            #     diff_link_node = True
            # if diff_link_node:
            if steps not in dom_paths[key]:
                dom_paths[key].append(steps)
        return dom_paths, links, titles