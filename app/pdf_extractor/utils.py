import unicodedata
import re
import pymupdf
import pymupdf4llm

def search_tables_for_field(tables, anchors) -> str | None:
    '''
    Searches for the first anchor in the table and returns the value.
    Two-pass approach:
      1. Direct match on individual cells (high confidence)
      2. Fallback: join adjacent cells without spaces to handle split labels
         (e.g. "Język wy|kładowy" → matches "jezyk wykladowy")
    
    Args:
        tables: list of tables
        anchors: list of anchors to search for
    
    Returns:
        str: value of the field
    '''
    clean_anchors = [strip_diacritics(a.lower()) for a in anchors]
    for table in tables:
        for row in table:
            for i, cell in enumerate(row):
                if cell and any(a in strip_diacritics(cell.lower()) for a in clean_anchors):
                    for candidate in row[i + 1:]:
                        if candidate:
                            return candidate
    compact_anchors = [re.sub(r'\s+', '', a) for a in clean_anchors if len(a) >= 3]
    for table in tables:
        for row in table:
            for anchor in compact_anchors:
                for start_idx in range(len(row)):
                    acc = ""
                    for i in range(start_idx, len(row)):
                        acc += re.sub(r'\s+', '', strip_diacritics((row[i] or "").lower()))
                        if anchor in acc:
                            for candidate in row[i + 1:]:
                                if candidate and candidate.strip():
                                    return candidate.strip()
                            break
    return None

def search_text_near_anchor(text: str, anchors: list, max_chars: int = 60) -> str | None:
    '''Searches for the first anchor in the text and returns a short fragment right after it
    
    Args:
        text: text to search in
        anchors: list of anchors to search for
        max_chars: maximum number of characters to return
    
    Returns:
        str: short fragment of text right after the first anchor
    '''
    clean_anchors = [strip_diacritics(a.lower()) for a in anchors]
    text_clean = strip_diacritics(text.lower())
    for anchor in clean_anchors:
        idx = text_clean.find(anchor)
        if idx == -1:
            continue
        after = text[idx + len(anchor):idx + len(anchor) + max_chars]
        match = re.match(r"^[:\-\s]*([A-Za-zÀ-ÿ]+)", after)
        if match:
            return match.group(1)
    return None

def strip_diacritics(text: str) -> str:
    '''
    Removes diacritics from text. Handles special cases like Polish ł/Ł,
    Danish ø/Ø, German ß that don't decompose via standard NFKD normalization.
    
    Args:
        str: text with diacritics
    
    Returns:
        str: text without diacritics  
    '''
    special_map = str.maketrans({
        'ł': 'l', 'Ł': 'L',
        'ø': 'o', 'Ø': 'O',
        'đ': 'd', 'Đ': 'D',
        'ß': 'ss',
        'æ': 'ae', 'Æ': 'AE',
        'ı': 'i',
    })
    text = text.translate(special_map)
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in nfkd if unicodedata.category(c) != 'Mn')

def get_anchors_for_lang(anchor_dict: dict, lang: str) -> list:
    '''Returns anchors for detected language + English as fallback
    
    Args:
        anchor_dict: dictionary with anchors for each language
        lang: detected language
    
    Returns:
        list: anchors for detected language + English as fallback
    '''
    result = list(anchor_dict.get(lang, []))
    if lang != "en":
        result += list(anchor_dict.get("en", []))
    return result

def clean_pdf_text(text: str) -> str:
    '''Cleans text extracted from PDF: removes headers/footers, pagination, normalizes spacing.'''
    if not text:
        return ""
    text = re.sub(r'(?i)(?:strona|page)\s+\d+(?:\s*(?:z|of|/)\s*\d+)?', '', text)
    text = re.sub(r'(?i)dokument\s+wygenerowany\s+elektronicznie.*', '', text)
    text = re.sub(r'(?i)data\s+wygenerowania:?.*', '', text)
    text = text.replace('<br>', ' ').replace('<br/>', ' ')
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def pdf_to_markdown(path, markdown=True):
    with pymupdf.open(path) as pdf:
        if markdown:
            text = pymupdf4llm.to_markdown(pdf, show_progress=False)
        else:
            text = "\n".join(page.get_text() for page in doc)
    return clean_pdf_text(text)
