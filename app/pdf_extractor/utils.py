import unicodedata
import re
import pymupdf
import pymupdf4llm

def search_tables_for_field(tables, anchors):
    """Searches for the first anchor in the table and returns the value."""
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

def search_text_near_anchor(text, anchors, max_chars=60):
    """Searches for the first anchor in the text and returns a short fragment right after it."""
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

def strip_diacritics(text):
    """Removes diacritics from text."""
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

def get_anchors_for_lang(anchor_dict, lang):
    """Returns anchors for detected language + English as fallback."""
    result = list(anchor_dict.get(lang, []))
    if lang != "en":
        result += list(anchor_dict.get("en", []))
    return result

def clean_pdf_text(text):
    """Cleans text extracted from PDF: removes headers/footers, pagination, normalizes spacing."""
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
    try:
        with pymupdf.open(path) as pdf:
            if markdown:
                text = pymupdf4llm.to_markdown(pdf, show_progress=False)
            else:
                text = "\n".join(page.get_text() for page in pdf)
    except Exception:
        with pymupdf.open(path) as pdf:
            text = "\n".join(page.get_text() for page in pdf)
    return clean_pdf_text(text)

