
import logging
import os
from collections.abc import Callable

import httpx

from app.crawler.clusters import Dom_templates
from app.crawler.data_types import Pdf_candidate
from app.crawler.helpers import host_of, now, pdf_filename, url_key
from app.paths import PDF_DIR

logger = logging.getLogger(__name__)

class Pdf_download:
    def __init__(self, university_url: str, directory: str = PDF_DIR):
        self.university_url = university_url
        self.directory = os.path.join(directory, host_of(university_url))
        os.makedirs(self.directory, exist_ok=True)


    async def run(self, links: list[dict], grade_pdf: Callable[[Pdf_candidate], bool],
                  templates: Dom_templates | None = None) -> list[Pdf_candidate]:
        '''
        Commands download of pdfs (in beam search) or a single pdf in gbfs.

        Args:
            links (list(dict)): {"href": str, "dom_paths": list[list[str]], "parent": str, "depth": int, "title": str}
            grade_pdf (Callable[[Pdf_candidate], bool]): Called grade_pdf function, (passed from crawler because it relies on its attributes)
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
                    logger.debug(f"pdf rejected by templates: {link['href']}")
                    continue
                pdf = await self.download(client, link)
                if pdf:
                    pdfs.append(pdf)
                    goals_done = grade_pdf(pdf)
                    if templates:
                        templates.update_clusters(pdf)
                    if goals_done:
                        logger.info("goals satisfied during pdf download, stopping")
                        break
        if links:
            logger.info(f"pdfs: {len(pdfs)}/{len(links)} downloaded, {self.skipped} rejected by templates")
        return pdfs


    def candidate(self, link: dict, path: str) -> Pdf_candidate:
        '''
        Transforms gathered link data to dataclass

        Args:
            link (dict): {"href": str, "dom_paths": list[list[str]], "parent": str, "depth": int, "title": str}
            path (str): path that pdf got stored in

        Returns:
            Pdf_candidate: dataclass of pdf
        '''        
        return Pdf_candidate(url=link['href'], pdf_path=path, depth=link['depth'],
                             parent=link.get('parent'), university_url=self.university_url,
                             key=url_key(link['href']), dom_paths=link.get('dom_paths'), time = now())


    async def download(self, client: httpx.AsyncClient, link: dict) -> Pdf_candidate | None:
        '''
        Performs http get on link that is determined as pdf, to download files content.

        Args:
            client (httpx.AsyncClient): http connection session object
            link (dict): {"href": str, "dom_paths": list[list[str]], "parent": str, "depth": int, "title": str}

        Returns:
            Pdf_candidate | None: dataclass object of pdf
        '''        
        url = link['href']
        path = os.path.join(self.directory, pdf_filename(url))
        if os.path.exists(path):
            logger.debug(f"pdf already on disk: {url}")
            return self.candidate(link, path)
        try:
            response = await client.get(url)
            response.raise_for_status()
        except Exception as error:
            logger.warning(f"pdf download failed: {url} ({error!r})")
            return None
        with open(path, "wb") as f:
            f.write(response.content)
        return self.candidate(link, path)
