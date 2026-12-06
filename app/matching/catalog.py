'''Course catalogue: one record per course card.'''
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

MIN_DESCRIPTION = 5
SCHEMA_TEXT = re.compile(r"^\s*short summary in english of the course content\s*:?", re.IGNORECASE)
EMPTY_DESCRIPTION = re.compile(r"(no course (content|description)|course (content|description) (unspecified|not available))", re.IGNORECASE)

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
    '''Normalizes title for duplicate detection

    Args:
        title (str or None): title of the course

    Returns:
        str: normalized title
    '''    
    title = re.sub(r"\s*\(\d+\s*(?:studiepoeng|ECTS|credits|stp)\)\s*$", "", title or "", flags = re.IGNORECASE)
    return re.sub(r"\s+", " ", title).lower().strip()

def parse_term(semester):
    '''Changes term to one of 4 options

    Args:
        semester (str or None): semester text extracted from the course card

    Returns:
        str: "winter", "summer", "both" or "unknown"
    '''    
    semester = semester or ""
    codes = set(re.findall(r"\b20\d\d([WS])\b", semester))
    if codes == {"W", "S"}:
        return "both"
    if codes:
        return {"W": "winter", "S": "summer"}[codes.pop()]
    low = semester.lower()
    winter = re.search(r"winter|autumn|fall|zimow|zimsk|zimn|ziemas|žiem|invierno|inverno|hivern|hiver|iarn|oto[ñn]o|outono|tardor|automne|autunno|toamn|herbst|herfst|høst|\bhöst|efterår|rudens|podzim|jesen|syksy|talv|ősz|\btél\b|φθινοπ|χειμερ|зим|есен|g[ıüuiİ̇]{1,2}[zş]", low)
    summer = re.search(r"summer|sommer|sommar|zomer|spring|letn|ljetn|verano|ver[ãa]o|estiu|estiv|primavera|primăvară|printemps|var[ăa]\b|bahar|\bvår\b|forår|pavasar|vasar|jaro|tavasz|nyár|kesä|kevät|kevad|suvi|εαρ|θερ|лят|пролет", low)
    if low == "both" or (winter and summer):
        return "both"
    if winter:
        return "winter"
    if summer:
        return "summer"
    return "unknown"

def clean_description(description):
    '''Return the description without the schema text

    Args:
        description (str): description of the course

    Returns:
        str: cleaned description text or empty string
    '''    
    description = SCHEMA_TEXT.sub("", description or "").strip()
    if len(description) < MIN_DESCRIPTION or EMPTY_DESCRIPTION.match(description):
        return ""
    return description

def save(courses, path):
    '''Save a list of courses to jsonl file

    Args:
        courses (list): list of all courses to save
        path (Path): path to the .jsonl file
    '''    
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("w", encoding = "utf-8") as f:
        for c in courses:
            f.write(json.dumps(asdict(c), ensure_ascii = False) + "\n")

def load(path):
    '''Loads courses from a .jsonl file.

    Args:
        path (Path): path to the .jsonl file

    Returns:
        list: list of courses in catalog
    '''    
    with path.open(encoding = "utf-8") as f:
        return [Course(**json.loads(line)) for line in f]


def from_results(folder):
    '''Creates Course object from the extraction results

    Args:
        folder (str or Path): path to the folder with results

    Returns:
        list: list of the objects Course
    '''    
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
        course = Course(key = path.stem, host = path.parent.name, url = data.get("url", ""), title = data.get("course_title", ""), description = clean_description(data.get("course_description")), ects = data.get("ECTS"), term = parse_term(data.get("semester", "")))
        duplicate_key = (norm_title(course.title), course.term)
        if duplicate_key in courses:
            duplicates += 1
        if duplicate_key not in courses or len(course.description) > len(courses[duplicate_key].description):
            courses[duplicate_key] = course
    logger.info("CATALOG %s files=%d errors=%d duplicates=%d courses=%d", Path(folder).name, files, errors, duplicates, len(courses))
    return list(courses.values())
