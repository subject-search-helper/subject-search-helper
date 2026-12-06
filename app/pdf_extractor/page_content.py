"""Input structure for web page classification (markdown + optional metadata)."""

import re
from dataclasses import dataclass, field

from .utils import HEADING_REGEX


@dataclass
class PageContent:
    text: str
    url: str | None = None
    headings: list[str] = field(default_factory=list)
    tables: list[list[list[str]]] = field(default_factory=list)                

    @classmethod
    def from_markdown(cls, markdown: str, url: str = None):
        '''Creates PageContent from markdown with headings and tables

        Args:
            markdown (str): markdown from the page
            url (str, optional): url of the page. Defaults to None.

        Returns:
             PageContent: page with text, url, headings and tables
        '''        
        headings = [match.group(1).strip() for match in HEADING_REGEX.finditer(markdown)]
        tables, current_table = [], []
        for line in markdown.splitlines():
            if line.strip().startswith('|'):
                cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-{2,}:?', cell) for cell in cells if cell):
                    current_table.append(cells)
            elif current_table:
                tables.append(current_table)
                current_table = []
        if current_table:
            tables.append(current_table)
        return cls(markdown, url, headings, tables)
