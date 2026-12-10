
import logging
from collections.abc import Callable
from dataclasses import replace

import httpx
import pymupdf

from app.crawler.clusters import Dom_templates
from app.crawler.data_types import Pdf_candidate
from app.crawler.helpers import now, url_key

logger = logging.getLogger(__name__)


def open_pdf(source: bytes | str | None) -> pymupdf.Document | None:
    '''
    Opens pdf from file for offline crawl and passes opened pdf 
    for online crawl (so no pdf is downoaded)

    Args:
        source (bytes | str | None): either path to pdf or bytes of opened one

    Returns:
        pymupdf.Document | None: pymupdf object
    '''    
    if source is None:
        return None
    try:
        if isinstance(source, bytes):
            return pymupdf.open(stream=source, filetype="pdf")
        return pymupdf.open(source)
    except Exception as error:
        logger.warning(f"pdf unreadable ({error!r})")
        return None


class Pdf_download:
    def __init__(self, university_url: str, corpus=None, cache: dict[str, Pdf_candidate] | None = None):
        self.university_url = university_url
        self.corpus = corpus
        self.cache = cache if cache is not None else {}


    async def run(self, links: list[dict], grade_pdf: Callable[[Pdf_candidate, bytes | None], bool],
                  templates: Dom_templates | None = None) -> list[Pdf_candidate]:
        '''
        Commands download of pdfs (in beam search) or a single pdf in gbfs.

        Args:
            links (list(dict)): {"href": str, "dom_paths": list[list[str]], "parent": str, "depth": int, "title": str}
            grade_pdf (Callable[[Pdf_candidate, bytes | None], bool]): Called grade_pdf function, (passed from crawler because it relies on its attributes)
            templates (Dom_templates, optional): Dataclass containing all information regarding clusters. Defaults to None.

        Returns:
            list[Pdf_candidate]: downloaded PDFs
        '''        
        pdfs = []
        self.skipped = 0
        async with httpx.AsyncClient(follow_redirects=True, timeout=6, verify=False) as client:
            for link in links:
                if templates and not templates.allow_link_download(link.get("dom_paths")):
                    self.skipped += 1
                    logger.debug(f"page rejected: {link['href']}")
                    continue
                pdf, content = await self.download(client, link)
                if pdf:
                    pdfs.append(pdf)
                    goals_done = grade_pdf(pdf, content)
                    if templates:
                        templates.update_clusters(pdf)
                    if goals_done:
                        logger.info("goals satisfied during pdf download, stopping")
                        break
                elif templates:
                    empty = self.candidate(link, stored={"score": 0})
                    pdfs.append(empty)
                    templates.update_clusters(empty)
        if links:
            logger.info(f"pdfs: {len(pdfs)}/{len(links)} downloaded")
        return pdfs


    def candidate(self, link: dict, path: str | None = None, stored: dict | None = None) -> Pdf_candidate:
        '''
        Transforms gathered link data to dataclass

        Args:
            link (dict): {"href": str, "dom_paths": list[list[str]], "parent": str, "depth": int, "title": str}
            path (str, optional): path of the pdf file in the store, None if it is not saved. Defaults to None.
            stored (dict, optional): store record of the pdf, gives its score and raw_md. Defaults to None.

        Returns:
            Pdf_candidate: dataclass of pdf
        '''        
        stored = stored or {}
        return Pdf_candidate(url=link['href'], pdf_path=path, depth=link['depth'],
                             parent=link.get('parent'), university_url=self.university_url,
                             key=url_key(link['href']), dom_paths=link.get('dom_paths'),
                             score=stored.get("score"), raw_md=stored.get("raw_md"), time=now())


    async def download(self, client: httpx.AsyncClient, link: dict) -> tuple[Pdf_candidate | None, bytes | None]:
        '''
        Performs http get on link that is determined as pdf, to download files content.

        Args:
            client (httpx.AsyncClient): http connection session object
            link (dict): {"href": str, "dom_paths": list[list[str]], "parent": str, "depth": int, "title": str}

        Returns:
            tuple[Pdf_candidate | None, bytes | None]: dataclass object of pdf and downloaded content,
            content is None if the pdf came from the rerun cache or the store
        '''
        url = link['href']
        key = url_key(url)
        if key in self.cache:
            logger.debug(f"pdf from first run cache: {url}")
            return replace(self.cache[key], depth=link['depth'], parent=link.get('parent'),
                           dom_paths=link.get('dom_paths'), time=now()), None
        if self.corpus:
            stored = self.corpus.load_page(url, "pdf")
            if stored is not None:
                if not stored["success"]:
                    logger.debug(f"pdf failed in store: {url} ({stored.get('error_message')})")
                    return None, None
                return self.candidate(link, self.corpus.pdf_file(url), stored), None
        try:
            response = await client.get(url)
            response.raise_for_status()
        except Exception as error:
            logger.warning(f"pdf download failed: {url} ({error!r})")
            if self.corpus:
                status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                self.corpus.save_failure(url, "pdf", status, repr(error))
            return None, None
        return self.candidate(link), response.content
