import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from app.crawler.helpers import host_of
from app.paths import MODEL_PATH, PAGES_DIR, RESULT_DIR


def save_result(page, data, out_dir=RESULT_DIR):
    path = os.path.join(out_dir, host_of(page.url))
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, f"{page.key}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def link_extract_data(page, model, tokenizer):

    model_path = MODEL_PATH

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

    inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to("cuda")

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    t0 = time.time()
    out = model.generate(**inputs, max_new_tokens= 300, do_sample=False, streamer=streamer)

    text = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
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
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="eager").to("cuda")
    for host in os.listdir(PAGES_DIR):
        for name in os.listdir(os.path.join(PAGES_DIR, host)):
            with open(os.path.join(PAGES_DIR, host, name), encoding="utf-8") as f:
                page = SimpleNamespace(**json.load(f))
            link_extract_data(page, model, tokenizer)
