'''Input structure for web page classification (markdown + optional metadata).'''

from dataclasses import dataclass, field
import re


@dataclass
class PageContent:
    text: str
    url: str | None = None
    headings: list[str] = field(default_factory=list)
    tables: list[list[list[str]]] = field(default_factory=list)                

    @classmethod
    def from_markdown(cls, md: str, url=None):
        headings = [m.group(1).strip() for m in re.finditer(r'(?m)^#{1,4}\s+(.+?)\s*#*\s*$', md)]
        tables, cur = [], []
        for line in md.splitlines():
            if line.strip().startswith('|'):
                cells = [c.strip() for c in line.strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-{2,}:?', c) for c in cells if c):
                    cur.append(cells)
            elif cur:
                tables.append(cur)
                cur = []
        if cur:
            tables.append(cur)
        return cls(md, url, headings, tables)
