import json
import logging
from urllib.parse import urlparse

from app.crawler.utils import HTML_LANG_REGEX, LANG_SIGN_REGEX, PATH_LANG_REGEX, LANGUAGE_CODES
from app.paths import ANTY_KEYWORDS_FILE, KEYWORDS_FILE

logger = logging.getLogger(__name__)


class Url_filter:
    def __init__(self, og_link: str):
        with open(KEYWORDS_FILE, encoding="utf-8") as f:
            keywords = json.load(f)
        with open(ANTY_KEYWORDS_FILE, encoding="utf-8") as f:
            anty_keywords = json.load(f)
        self.domain = self.extract_language(og_link, list(keywords.keys()))
        self.keywords = self.for_language(keywords)
        self.anty_keywords = self.for_language(anty_keywords)
        self.site_language = check_language(og_link)
        logger.info(f"language: {self.domain}, keywords: {len(self.keywords)}, "
                    f"anty keywords: {len(self.anty_keywords)}, og link language: {self.site_language}")


    def extract_language(self, og_link: str, languages: list[str]) -> str:
        '''
        Checks for country domain to load keywords/antykeywords.
        Args:
            og_link (str): url of root
            languages (list[str]): list of countries domains

        Returns:
            str: Returns domain if found in language list, else fallback.
        '''        
        labels = urlparse(og_link).netloc.lower().split(".")
        for language in languages:
            if language in labels:
                return language
        return "fallback"


    def for_language(self, table: dict[str, list[str]]) -> list[str]:
        '''
        Loads keywords/antykeywords for detected language site + english fallback.

        Args:
            table (dict[str, list[str]]): {"language": list[str]}: Keyword dict loaded from json file

        Returns:
            list[str]: A list of keywords/antykewords
        '''    
        return list(dict.fromkeys(table.get(self.domain, []) + table.get("fallback", [])))


    def set_site_language(self, html: str | None) -> None:
        '''
        Sets site language as the language detected of the root.

        Args:
            html (str | None): HTML of extracted site
        '''
        if self.site_language:
            logger.info(f"site language: {self.site_language} (from url)")
            return
        match = HTML_LANG_REGEX.search(html or "")
        if match:
            self.site_language = match.group(1).lower()
            source = "html lang"
        else:
            source = "none"
        logger.info(f"site language: {self.site_language} (from {source})")


    def is_other_language(self, url: str) -> bool:
        '''
        Checks if language version of link is different than starting point.

        Args:
            url (str): url of checked site.

        Returns:
            bool: True if language of a link has changed
        '''        
        language = check_language(url)
        return bool(self.site_language and language and language != self.site_language)


    def html_in_other_language(self, response) -> None | bool:
        '''
        checks site language from html, it is already taken from download queue but 
        can be cut to not give its children to queue

        Args:
            response (Response): http get response

        Returns:
            None | bool:  if site is in other language
        '''        
        if response is False:
            return False
        match = HTML_LANG_REGEX.search(response or "")
        if match:
            language = match.group(1).lower()
            if language in LANGUAGE_CODES.split("|") and self.site_language:
                if language != self.site_language and {language, self.site_language} != {"no", "nb"}:
                    return True
        return False


def check_language(url: str) -> str | None:
    '''
    Finds site language.

    Args:
        url (str): url of checked site.

    Returns:
        str | None: Returns matched language if found else None.
    '''  
    if url is None:
        return None
    p = urlparse(url.lower())
    match = PATH_LANG_REGEX.search(p.path) or LANG_SIGN_REGEX.search(p.query)
    return match.group(2) if match else None