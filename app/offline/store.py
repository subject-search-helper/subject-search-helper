import gzip
import json
import logging
import os

from app.crawler.data_types import Fetch_result, Page_candidate, Pdf_candidate
from app.crawler.helpers import now, read_jsonl, url_key
from app.paths import SAVE_DIR

logger = logging.getLogger(__name__)

EXTENSIONS = (".json.gz", ".json")


class Store_page:
    def __init__(self, host: str, compress: bool = True) -> None:
        '''
        Opens the store of one host and loads its is_pdf index.

        Args:
            host (str): host name (not a url), one store per host.
            compress (bool, optional): save new records as .json.gz, reading accepts both. Defaults to True.
        '''
        self.compress = compress
        self.dir = os.path.join(SAVE_DIR, host)
        self.is_pdf_path = os.path.join(self.dir, "is_pdf.jsonl")
        self.is_pdf = self.load_index(self.is_pdf_path)

    def save_type(self, candidate: Page_candidate | Pdf_candidate) -> str:
        '''
        Quick check of page type

        Args:
            candidate (Page_candidate | Pdf_candidate): class of a page either pdf or html

        Returns:
            str: "pdf" or "html"
        '''
        if isinstance(candidate, Pdf_candidate):
            return "pdf"
        return "html"

    def page_path(self, key: str, kind: str, failed: bool = False) -> str:
        '''
        Path of a new record (Page_candidate or Pdf_candidate) in pdf or html folder, failures in kind_failed.

        Args:
            key (str): short key of the url, names the file.
            kind (str): "html" or "pdf".
            failed (bool, optional): path for a failed fetch. Defaults to False.

        Returns:
            str: path of the record inside the host folder.
        '''
        folder = f"{kind}_failed" if failed else kind
        return os.path.join(self.dir, folder, key + ".json" + (".gz" if self.compress else ""))

    def pdf_file_path(self, key: str) -> str:
        '''
        Path of the raw pdf file: pdf/key.pdf.

        Args:
            key (str): short key of the url, names the file.

        Returns:
            str: path of the pdf file, it does not have to exist.
        '''
        return os.path.join(self.dir, "pdf", key + ".pdf")

    def save_pdf_file(self, key: str, content: bytes) -> str | None:
        '''
        Saves the downloaded pdf file.

        Args:
            key (str): short key of the url, names the file.
            content (bytes): pdf file content.

        Returns:
            str | None: path of the saved file, None if it could not be written.
        '''
        path = self.pdf_file_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, "wb") as f:
                f.write(content)
        except OSError as error:
            logger.warning(f"pdf file not saved #{key}: {error!r}")
            return None
        return path

    def write(self, path: str, record: dict) -> None:
        '''
        Writes a record as json, gzipped if path ends with .gz.

        Args:
            path (str): target file, missing folders are created.
            record (dict): json serializable record.
        '''
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = json.dumps(record, ensure_ascii=False)
        if path.endswith(".gz"):
            with gzip.open(path, "wt", encoding="utf-8") as f:
                f.write(payload)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write(payload)

    def save_page(self, candidate: Page_candidate | Pdf_candidate, result: Fetch_result | None = None) -> None:
        '''
        Saves a fetched page or pdf with its score.

        Args:
            candidate (Page_candidate | Pdf_candidate): graded page, its key names the file.
            result (Fetch_result, optional): fetch result, None for pdfs (no html). Defaults to None.
        '''
        kind = self.save_type(candidate)
        key = candidate.key or url_key(candidate.url)
        record = {"key": key,
                  "url": candidate.url,
                  "success": True,
                  "status_code": getattr(result, "status_code", None),
                  "redirected_url": getattr(result, "redirected_url", None),
                  "error_message": None,
                  "title": candidate.title,
                  "score": candidate.score,
                  "raw_md": candidate.raw_md,
                  "html": getattr(result, "html", None),
                  "time": candidate.time}
        path = self.page_path(key, kind)
        self.write(path, record)
        logger.debug(f"saved {kind} #{key}: {candidate.url} -> {path}")

    def save_failure(self, url: str, kind: str, status_code: int | None = None,
                     error_message: str | None = None) -> None:
        '''
        Saves a failed fetch, a later run replays it instead of fetching again.

        Args:
            url (str): requested url.
            kind (str): "html" or "pdf".
            status_code (int, optional): http status of the failed fetch. Defaults to None.
            error_message (str, optional): crawl4ai error message. Defaults to None.
        '''
        key = url_key(url)
        record = {"key": key,
                  "url": url,
                  "success": False,
                  "status_code": status_code,
                  "redirected_url": None,
                  "error_message": error_message,
                  "time": now()}
        path = self.page_path(key, kind, failed=True)
        self.write(path, record)
        logger.debug(f"saved failed {kind} #{key}: {url} -> {path}")

    def load_page(self, url: str, kind: str) -> dict | None:
        '''
        Stored record of url, a successful fetch wins over a failure.

        Args:
            url (str): requested url.
            kind (str): "html" or "pdf".

        Returns:
            dict | None: stored record, None if the url was never fetched.
        '''
        key = url_key(url)
        for folder in (kind, f"{kind}_failed"):
            for extension in EXTENSIONS:
                path = os.path.join(self.dir, folder, key + extension)
                if os.path.exists(path):
                    opener = gzip.open if extension.endswith(".gz") else open
                    with opener(path, "rt", encoding="utf-8") as f:
                        return json.load(f)
        return None

    def load_index(self, path: str) -> dict[str, dict]:
        '''
        Loads contents of jsonl , empty if the file does not exist.

        Args:
            path (str): path to the jsonl index file.

        Returns:
            dict[str, dict]: {key: entry}, the last entry of a key wins.
        '''
        if not os.path.exists(path):
            return {}
        return {entry["key"]: entry for entry in read_jsonl(path)}

    def append(self, path: str, entry: dict) -> None:
        '''
        Appends one entry as a line of a jsonl file, creates folder if id does not 
        exist

        Args:
            path (str): path to the jsonl file
            entry (dict): dict of json of entry.
        '''
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def load_is_pdf(self, url: str) -> bool | None:
        '''
        Loads if url is a pdf.

        Args:
            url (str): checked url.

        Returns:
            bool | None: True if str is pdf, None if this url was never checked.
        '''
        entry = self.is_pdf.get(url_key(url))
        if entry is None:
            return None
        return entry["is_pdf"]

    def save_is_pdf(self, url: str, value: bool) -> None:
        '''
        Saves if url is a pdf, in the index file and in memory.

        Args:
            url (str): checked url.
            value (bool): True if url is a pdf.
        '''
        entry = {"key": url_key(url), "url": url, "is_pdf": value}
        self.append(self.is_pdf_path, entry)
        self.is_pdf[entry["key"]] = entry
