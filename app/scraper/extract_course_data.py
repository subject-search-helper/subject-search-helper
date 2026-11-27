import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from app.crawler.helpers import host_of

# TODO - ogarnięcie ścieżki dla modelu
MODEL_PATH = "/data/alesloms/sgai-qwen3-1.7b"
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages")
# MODEL_PATH = "/models"

# hf download scrapegraphai/sgai-qwen3-1.7b --local-dir MODEL_PATH

def save_result(page, data, out_dir=RESULT_DIR):
    path = os.path.join(out_dir, host_of(page.url))
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, f"{page.key}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def link_extract_data(page, model, tokenizer):
    compress = False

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
    # content = "# Blue Mug\n\nCeramic, 350 ml. **Price: 12.90 EUR**"

    # content = "#\n\n  * English\n  * Hilfe\n  * Login\n\n  * Lehrangebot\n    * Lehrveranstaltungen\n    * Studienangebot\n    * Abschlussarbeiten\n  * Vorregistrierung\n    * Meine Vorregistrierungen\n  * Mobility Services\n    * Mobility Services\n  * roomTUlearn\n    * roomTUlearn Übersicht\n  * Raumverwaltung\n    * Belegungsplan\n\nLehre Forschung Organisation\n\n#  120.033  Seminar in Photogrammetry and Remote Sensing  2027S 2026W 2026S 2025W 2025S 2024W 2024S\n2023W 2023S 2022W 2022S 2021W 2021S 2020W 2020S 2019W 2019S 2018W 2018S 2017W 2017S 2016W 2016S\n2015W 2015S 2014W 2014S 2013W\n\n2026W, SE, 1.0h, 2.0EC\n\n  * TUWEL-Kurs\n\n## Merkmale\n\n  * Semesterwochenstunden: 1.0 \n  * ECTS: 2.0 \n  * Typ: SE Seminar \n  * Format der Abhaltung: Blended Learning\n\n## Lernergebnisse\n\nNach positiver Absolvierung der Lehrveranstaltung sind Studierende in der Lage...\n\n  * Artikel aus der wissenschaftlichen Literatur mit Hilfe von relevanten Suchmaschinen selbstständig zu finden.\n  * Wissenschaftliche Fachartikel effizent zu lesen und deren Kerninhalte zu erfassen.\n  * Die Qualität und Inhalte wissenschaftlicher Artikel zu beurteilen und mit Kolleg:innen zu diskutieren.\n\n## Inhalt der Lehrveranstaltung\n\nDie Lehrveranstaltung beinhaltet:\n\n  * Einführungen in die Verwendung von wissenschaftlichen Suchmaschinen und in effizientes und sinnerfassendes Lesen von wissenschaftlicher Literatur.\n  * Eigenständige Suche von einem wissenschaftlichen Artikel aus dem Bereich Photogrammetrie und Fernerkundung.\n  * Gruppendiskussion über die Qualität und Inhalte eines der von den Studierenden vorgeschlagenen Artikeln. \n\n## Methoden\n\n  * Kurzvorträge\n  * Eigenständige Suche wissenschaftlicher Literatur\n  * Selbststudium eines wissenschafltichen Artikels\n  * Gruppendiskussion\n\n## Prüfungsmodus\n\nPrüfungsimmanent\n\n## Weitere Informationen\n\n**Die erste Einheit findet am 21.10. um 12:00 statt.**\n\n**Die Anwesenheit bei dieser Einheit ist verpflichtend.**\n\nBeachten Sie beim Verfassen der Ausarbeitung bitte die Richtlinie der TU Wien zum Umgang mit\nPlagiaten:\n\n## Vortragende Personen\n\n  * Ressl, Camillo\n  * Pfeifer, Norbert\n  * Wagner, Wolfgang\n  * Dorigo, Wouter Arnoud\n  * Mandlburger, Gottfried\n  * Formanek, Maud\n  * Zotta, Ruxandra-Maria\n  * Bader, Nicolas Francois\n  * Bauer-Marschallinger, Bernhard\n  * Gruber, Alexander\n  * Hollaus, Markus\n  * Iglseder, Anna\n  * Lindorfer, Roland\n  * Otepka-Schremmer, Johannes\n  * Preimesberger, Wolfgang\n  * Vreugdenhil, Mariette\n\n## Institut\n\n  * E120 Department für Geodäsie und Geoinformation\n\n## LVA Termine  \n| Tag  | Zeit  | Datum  | Ort  | Beschreibung  |  \n| --- | --- | --- | --- | --- |  \n| Mi.  | 12:00 - 14:00  | 21.10.2026 - 27.01.2027  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n  * Einzeltermine anzeigen\n\nSeminar in Photogrammetry and Remote Sensing - Einzeltermine\n\nFP1NE  \n| Tag  | Datum  | Zeit  | Ort  | Beschreibung  |  \n| --- | --- | --- | --- | --- |  \n| Mi.  | 21.10.2026  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 28.10.2026  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 04.11.2026  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 11.11.2026  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 18.11.2026  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 25.11.2026  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 02.12.2026  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 09.12.2026  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 16.12.2026  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 13.01.2027  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 20.01.2027  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \n| Mi.  | 27.01.2027  | 12:00 - 14:00  |  Sem.R. DA grün 02 C - GEO  | Seminar in Photogrammetry and Remote Sensing  |  \nFP1NE\n\n## Leistungsnachweis\n\nDie Beurteilung basiert auf:\n\n  * Der Angemessenheit des vorgeschlagenen Artikels.\n  * Der Teilnahme an der Gruppendiskussion.\n  * Dem Inhaltsverständnis und der Argumentation über die Qualität des zu diskutierenden Artikels.\n\nDie Anwesenheit bei der ersten Einheit und bei der Gruppendiskussion ist verpflichtend. Bei\nNichterscheinen kann nur in Ausnahmefällen bei vorzeitiger Bekanntgabe eines akzeptablen\nAbwesenheitsgrundes ein Ersatztermin gefunden werden.\n\n## LVA-Anmeldung  \n| Von  | Bis  | Abmeldung bis  |  \n| --- | --- | --- |  \n| 01.09.2026 00:00   | 11.10.2026 23:59   | 06.11.2026 23:59   |  \n## Curricula  \n| Studienkennzahl  | Verbindlichkeit  | Semester  | Anm.Bed.  | Info  |  \n| --- | --- | --- | --- | --- |  \n|  **066 421 Geodesy and Geoinformation **  | Gebundenes Wahlfach  | 1. Semester  |   |   |  \n## Literatur\n\nDie Unterlagen zu dieser Lehrveranstaltung werden in TUWEL bereitgestellt.\n\n## Vorkenntnisse\n\nMindestens Grundkenntnisse, besser Spezialkenntnisse in dem gewählten Fachgebiet Photogrammetrie\noder Fernerkundung.\n\n## Weitere Informationen\n\n  * Anwesenheitspflicht! \n\n## Sprache\n\nEnglisch\n\nAchtung! Änderungen durch einen anderen Benutzer\n\nDie Synchronisierung ist fehlgeschlagen, weil dieselbe Entität von einer anderen Person geändert\nwurde.\n\n* * *\nIhre Änderungen konnten nicht gespeichert werden. Wenn Sie Ihre Änderungen behalten möchten,\nkopieren Sie Ihre Eingaben bevor Sie die Seite neuladen.\n\nOk\n\nSupport | Policies | Impressum | Datenschutz\nTechnische Universität Wien - Karlsplatz 13 | 1040 Wien, Österreich | Tel. +43-1-58801-0 | Fax +43-1-58801-41088   \n\nDiese Lehrveranstaltung ist in allen zugeordneten Curricula Teil der STEOP.\n\nDiese Lehrveranstaltung ist in mindestens einem zugeordneten Curriculum Teil der STEOP.\n\n"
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

    n_new = out.shape[-1] - inputs["input_ids"].shape[-1]
    dt = time.time() - t0
    print(f"--- {n_new} tokenów w {dt:.1f} s ({n_new / dt:.1f} tok/s)")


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
