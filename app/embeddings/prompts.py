import json
import logging

from app.paths import PROMPTS_FILE

logger = logging.getLogger(__name__)

TLD_TO_LANG = {
    "at": "de",
    "ch": "de",
    "uk": "en",
    "ie": "en",
    "gr": "el",
    "cy": "el",
    "lu": "fr",
    "cz": "cs",
    "se": "sv",
    "dk": "da",
    "ee": "et",
}

def load_prompts():
    '''Loads prompt for each language

    Returns:
        dict: language and the prompt for it
    '''    
    content_map = {}
    if PROMPTS_FILE.exists():
        try:
            with open(PROMPTS_FILE, "r", encoding = "utf-8") as f:
                data = json.load(f)
            for lang, item in data.items():
                if isinstance(item, dict):
                    content_map[lang] = item.get("content_prompt") or item.get("prompt", "")
                else:
                    content_map[lang] = str(item)
            return content_map
        except Exception as e:
            logger.warning(f"Could not load prompts.json: {e}")
    default_content = {
        "pl": "Karta przedmiotu i sylabus: nazwa przedmiotu, punkty ECTS, efekty uczenia się, treści programowe, wykłady, ćwiczenia, wymagania wstępne i formy zaliczenia.",
        "en": "Course syllabus and subject description: course title, ECTS credits, intended learning outcomes, course contents, syllabus topics, lectures, prerequisites, and examination methods.",
        "es": "Guía docente de la asignatura: programa de estudios, créditos ECTS, temario, competencias, resultados de aprendizaje, evaluación y bibliografía.",
        "de": "Lehrveranstaltung und Modulbeschreibung: Titel der Lehrveranstaltung, ECTS-Punkte, Lernergebnisse, Lehrinhalte, Vorlesungsthemen, Voraussetzungen und Prüfungsmethode.",
    }
    return default_content

PROMPTS_CONTENT = load_prompts()


def get_comparison_text(lang = "en"):
    '''Returns the prompt text for a language code

    Args:
        lang (str, optional): code of the language or country domain. Defaults to "en".

    Returns:
        str: text of the prompt
    '''    
    if not lang:
        return PROMPTS_CONTENT.get("en", "")
    code = lang.strip().lower()
    code = TLD_TO_LANG.get(code, code[:2])
    return PROMPTS_CONTENT.get(code, PROMPTS_CONTENT.get("en", ""))
