import re
import unicodedata
from urllib.parse import urlparse

import pymupdf
import pymupdf4llm

LANGUAGE_CODES = "bg|cs|da|de|el|en|es|et|fi|fr|ga|hr|hu|is|it|lt|lv|mt|nb|nl|no|pl|pt|ro|ru|sk|sl|sv|tr|uk|zh"
PATH_LANG_REGEX = re.compile(rf"^(/[^/]+)?/({LANGUAGE_CODES})([-_][a-z]{{2}})?(/|$)")
LANG_SIGN_REGEX = re.compile(rf"(lang|locale|language|sprache|hl|idioma)=({LANGUAGE_CODES})")
HEADING_REGEX = re.compile(r"(?m)^#{1,4}\s+(.+?)\s*#*\s*$")
BOLD_LINE_REGEX = re.compile(r"\s*(\*\*|__)[^*_\n]{2,60}(\*\*|__)\s*")

def strip_diacritics(text: str) -> str:
    '''Changes characters to normalize them

    Args:
        text (str): text to be normalized

    Returns:
        str: normalized text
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
    normalized = unicodedata.normalize('NFKD', text)
    return ''.join(char for char in normalized if unicodedata.category(char) != 'Mn')

def get_anchors_for_lang(anchor_dict: dict, lang: str) -> list:
    '''Takes anchors from dictionary for detected language

    Args:
        anchor_dict (dict): dictionary with all anchors
        lang (str): language which was found on the page or in the pdf

    Returns:
        list: list of anchors in the language and in English if the language wasn't English
    '''    
    result = list(anchor_dict.get(lang, []))
    if lang != "en":
        result += list(anchor_dict.get("en", []))
    return result

def clean_pdf_text(text: str) -> str:
    '''Cleans text extracted from PDF

    Args:
        text (str): text extracted from pdf in markdown

    Returns:
        str: cleaned text
    '''    
    if not text:
        return ""
    text = re.sub(r'(?i)(?:strona|page)\s+\d+(?:\s*(?:z|of|/)\s*\d+)?', '', text)
    text = re.sub(r'(?i)dokument\s+wygenerowany\s+elektronicznie.*', '', text)
    text = re.sub(r'(?i)data\s+wygenerowania:?.*', '', text)
    text = text.replace('<br>', ' ').replace('<br/>', ' ')
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def pdf_to_markdown(path: str | pymupdf.Document, markdown: bool = True) -> str:
    '''Converts pdf to markdown for extraction

    Args:
        path (str | pymupdf.Document): path to the pdf file or open pdf
        markdown (bool, optional): return markdown instead of plain text. Defaults to True.

    Returns:
        str: cleaned text from the pdf, plain if markdown is False or conversion fails
    '''    
    pdf = path if isinstance(path, pymupdf.Document) else pymupdf.open(path)
    try:
        if markdown:
            text = pymupdf4llm.to_markdown(pdf, show_progress=False)
        else:
            text = "\n".join(page.get_text() for page in pdf)
    except Exception:
        text = "\n".join(page.get_text() for page in pdf)
    finally:
        if pdf is not path:
            pdf.close()
    return clean_pdf_text(text)

def check_language_from_url(url: str) -> str | None:
    '''Detects what language is on the page based on url 

    Args:
        url (str): url of the page, which is being checked

    Returns:
        str or None: language code, None if it is not found
    '''    
    if url is None:
        return None
    parts = urlparse(url.lower())
    match = PATH_LANG_REGEX.search(parts.path) or LANG_SIGN_REGEX.search(parts.query)
    return match.group(2) if match else None