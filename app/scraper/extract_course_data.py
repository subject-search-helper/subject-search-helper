import json
import os
from pathlib import Path
from unidecode import unidecode
from app import config
from app.crawler.data_types import Page_candidate, Pdf_candidate
from app.crawler.helpers import host_of
from app.pdf_extractor.utils import strip_diacritics
from app.llm import client
from app.paths import PAGES_DIR, RESULT_DIR


def save_result(page: Page_candidate | Pdf_candidate, data: dict, out_dir: Path = RESULT_DIR) -> None:
    '''
    Saves extracted json of course description as out_dir/host/key.json.

    Args:
        page (Page_candidate | Pdf_candidate): dataclass of html or pdf page
        data (dict): extracted course data or error info.
        out_dir (Path, optional): result directory. Defaults to RESULT_DIR.
    '''   
    path = os.path.join(out_dir, host_of(page.url))
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, f"{page.key}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)

def clean_nonunicode(text: str) -> str:
    '''
    Cleans up non unicode characters for the model to perform better

    Args:
        text (str): markdown of the page

    Returns:
        str: cleaned up markdown
    '''  
    try:  
        text_clean = unidecode(text)
    except Exception:
        text_clean = strip_diacritics(text)
    return text_clean

def link_extract_data(page: Page_candidate | Pdf_candidate) -> None:
    '''
    extracts course data from markdown of a page (html or pdf) with finetuned
    qwen3-1.7b. If the answer is not valid json, saves the error and the raw answer.

    Args:
        page (Page_candidate | Pdf_candidate): dataclass of page or pdf with filled raw_md attribute.

    Raises:
        RuntimeError: if the request to the LLM server fails or the response is unexpected.
    '''   

    schema = json.dumps({
        "type": "object",
        "properties": {
            "course_title": {"type": "string"},
            "ECTS": {"type": "number"},
            "semester": {
                "type": "string",
                "enum": ["spring/summer", "fall/winter", "both", "null"],
                "description": "Semester of the current offering: W = fall/winter, S = spring/summer",
            },
            "course_description": {
                "type": "string",
                "description": "Short summary in English of the course content",
            },
        },
        "required": ["course_title", "ECTS", "semester", "course_description"],
    }, ensure_ascii=False)

    content_raw = page.raw_md
    content = clean_nonunicode(content_raw)

    prompt = f"""Extract data from the content according to the JSON schema.
    Schema: {schema}
    Content: {content}
    Return ONLY valid JSON matching the schema."""

    text = client.chat(prompt, config.EXTRACT_MODEL, max_tokens = 300)
    try:
        data = json.loads(text)
        save_result(page, {"url": page.url, **data})
        print("OK:", data)
    except json.JSONDecodeError as e:
        print("Niepoprawny JSON:", e)
        save_result(page, {"url": page.url, "error": f"invalid json: {e}", "raw_output": text})



if __name__ == '__main__':
    #uv run python -m app.scraper.extract_course_data
    from types import SimpleNamespace

    from app.llm.server import LlmServer
    with LlmServer() as server:
        server.load(config.EXTRACT_MODEL)
        for host in os.listdir(PAGES_DIR):
            for name in os.listdir(os.path.join(PAGES_DIR, host)):
                with open(os.path.join(PAGES_DIR, host, name), encoding="utf-8") as f:
                    page = SimpleNamespace(**json.load(f))
                link_extract_data(page)
