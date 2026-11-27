'''Course catalogue: one record per course card.'''
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Course:
    key: str
    host: str
    url: str
    title: str
    description: str
    ects: float | None
    term: str


def norm_title(title):
    """Normalise title for comparing."""
    title = re.sub(r"\s*\(\d+\s*(?:studiepoeng|ECTS|credits|stp)\)\s*$", "", title or "", flags = re.IGNORECASE)
    return re.sub(r"\s+", " ", title).lower().strip()

def parse_term(semester):
    """Return which semester is in text."""
    semester = semester or ""
    m = re.search(r"\b20\d\d([WS])\b", semester)
    if m:
        return {"W": "winter", "S": "summer"}[m.group(1)]
    low = semester.lower()
    if re.search(r"winter|wintersemester|autumn|fall|zimow|invierno|oto[ñn]o|güz|guz", low):
        return "winter"
    if re.search(r"summer|sommersemester|spring|letni|verano|primavera|bahar", low):
        return "summer"
    return "unknown"

def save(courses, path):
    """Save courses to a .jsonl file, one course per line."""
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("w", encoding = "utf-8") as f:
        for c in courses:
            f.write(json.dumps(asdict(c), ensure_ascii = False) + "\n")

def load(path):
    """Load courses from a .jsonl file."""
    return [Course(**json.loads(line)) for line in path.open(encoding = "utf-8")]


def from_results(folder):
    """Build courses from the extraction results of one host."""
    courses = {}
    files = 0
    errors = 0
    duplicates = 0
    for path in Path(folder).glob("*.json"):
        files += 1
        data = json.loads(path.read_text(encoding = "utf-8"))
        if "error" in data:
            errors += 1
            continue
        course = Course(key = path.stem, host = path.parent.name, url = data.get("url", ""), title = data.get("course_title", ""), description = data.get("course_description", ""), ects = data.get("ECTS"), term = parse_term(data.get("semester", "")))
        key = (norm_title(course.title), course.term)
        if key in courses:
            duplicates += 1
        if key not in courses or len(course.description) > len(courses[key].description):
            courses[key] = course
    logger.info("CATALOG %s files=%d errors=%d duplicates=%d courses=%d", Path(folder).name, files, errors, duplicates, len(courses))
    return list(courses.values())
