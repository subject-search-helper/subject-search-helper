import json
import os

from app import config
from app.crawler.helpers import host_of
from app.llm import client
from app.paths import PAGES_DIR, RESULT_DIR


def save_result(page, data, out_dir=RESULT_DIR):
    path = os.path.join(out_dir, host_of(page.url))
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, f"{page.key}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def link_extract_data(page):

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

    content = page.raw_md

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
    #uv run python -m app.scraper.generate_schema
    from types import SimpleNamespace

    from app.llm.server import LlmServer
    with LlmServer() as server:
        server.load(config.EXTRACT_MODEL)
        for host in os.listdir(PAGES_DIR):
            for name in os.listdir(os.path.join(PAGES_DIR, host)):
                with open(os.path.join(PAGES_DIR, host, name), encoding="utf-8") as f:
                    page = SimpleNamespace(**json.load(f))
                link_extract_data(page)
