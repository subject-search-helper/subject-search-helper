'''API for the frontend: starts the pipeline in the background and returns its status and results'''
#uv run uvicorn app.web.server:app --port 8001
import json
import logging
import threading
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import logging_config
from app.crawler.helpers import host_of
from app.paths import CATALOG_DIR, FRONTEND_DIR, NAMES_PATH, WEB_RESULTS_DIR

logger = logging.getLogger("app.web.server")

BEAM_RANGE = (1, 30)
THRESHOLD_RANGE = (0.3, 0.9)
MARGIN_RANGE = (0.1, 0.8)
MAX_DEPTH_RANGE = (1, 10)
RERUN_PAGES_RANGE = (50, 6000)

app = FastAPI(title = "Subject Search Helper")
jobs = {}
jobs_lock = threading.Lock()


class Course(BaseModel):
    title: str
    description: str


class RunRequest(BaseModel):
    mode: str = "pipeline"
    link: str = ""
    catalog: str = ""
    domain_config: str = "all"
    switch_language: bool = False
    beam: int = 20
    threshold: float = 0.8
    margin: float = 0.2
    max_depth: int = 5
    rerun_pages: int = 2000
    term: str = "winter"
    courses: list[Course]


def match_catalog(host, students, on_stage = None):
    """Match the student courses with a saved catalogue, without crawling and extraction."""
    from app.core.pipeline import match_all
    from app.matching import catalog
    if on_stage:
        on_stage("match")
    courses = catalog.load(CATALOG_DIR / f"{host}.jsonl")
    logger.info("Catalogue %s: %d courses", host, len(courses))
    results = match_all({host: courses}, students)
    if not results:
        raise RuntimeError("Matching failed, check the logs")
    return results


def university_name(domain):
    """Return the university name for a link or host, or the host when the name is unknown."""
    host = host_of(domain) or domain
    with open(NAMES_PATH, encoding = "utf-8") as f:
        names = json.load(f)
    return names.get(host, host)


def results_to_json(results):
    """Turn the pipeline results into plain dicts with university name, course title and url."""
    return {university_name(domain): {title: [{"title": c.title, "url": c.url} for c in best] for title, best in courses.items()}
            for domain, courses in results.items()}


def set_state(job_id, state):
    """Change the state of the job."""
    with jobs_lock:
        jobs[job_id]["state"] = state
    logger.info("Job %s: %s", job_id, state)


def run_job(job_id, request, students):
    """Run the pipeline or only the matching for one job and save its results."""
    on_stage = lambda stage: set_state(job_id, stage)
    try:
        if request.mode == "match":
            results = match_catalog(request.catalog, students, on_stage = on_stage)
        else:
            from app.core.pipeline import pipeline
            results = pipeline([request.link], students, domain_config = request.domain_config, switch_language = request.switch_language, beam = request.beam, threshold = request.threshold, margin = request.margin, max_depth = request.max_depth, rerun_pages = request.rerun_pages, on_stage = on_stage)
            if not results:
                raise RuntimeError("Pipeline returned no results, check the logs")
        results = results_to_json(results)
        WEB_RESULTS_DIR.mkdir(parents = True, exist_ok = True)
        with open(WEB_RESULTS_DIR / f"{job_id}.json", "w", encoding = "utf-8") as f:
            json.dump(results, f, ensure_ascii = False, indent = 2)
        with jobs_lock:
            jobs[job_id]["results"] = results
        set_state(job_id, "done")
    except Exception as e:
        logger.exception("Job %s failed: %s", job_id, e)
        with jobs_lock:
            jobs[job_id]["error"] = str(e)
        set_state(job_id, "error")


@app.post("/api/run")
def run(request: RunRequest):
    """Start the pipeline in the background and return the job id."""
    if request.mode not in ("pipeline", "match"):
        raise HTTPException(status_code = 400, detail = "Mode must be pipeline or match")
    if request.mode == "pipeline" and not request.link.startswith("http"):
        raise HTTPException(status_code = 400, detail = "Link must start with http:// or https://")
    if request.mode == "match" and request.catalog not in [c["host"] for c in catalogs()]:
        raise HTTPException(status_code = 400, detail = f"No saved catalogue {request.catalog}")
    if request.domain_config not in ("all", "same_host", "faculty_only"):
        raise HTTPException(status_code = 400, detail = "Wrong domain_config")
    if not BEAM_RANGE[0] <= request.beam <= BEAM_RANGE[1]:
        raise HTTPException(status_code = 400, detail = f"Beam must be between {BEAM_RANGE[0]} and {BEAM_RANGE[1]}")
    if not THRESHOLD_RANGE[0] <= request.threshold <= THRESHOLD_RANGE[1]:
        raise HTTPException(status_code = 400, detail = f"Threshold must be between {THRESHOLD_RANGE[0]} and {THRESHOLD_RANGE[1]}")
    if not MARGIN_RANGE[0] <= request.margin <= MARGIN_RANGE[1]:
        raise HTTPException(status_code = 400, detail = f"Margin must be between {MARGIN_RANGE[0]} and {MARGIN_RANGE[1]}")
    if not MAX_DEPTH_RANGE[0] <= request.max_depth <= MAX_DEPTH_RANGE[1]:
        raise HTTPException(status_code = 400, detail = f"Max depth must be between {MAX_DEPTH_RANGE[0]} and {MAX_DEPTH_RANGE[1]}")
    if not RERUN_PAGES_RANGE[0] <= request.rerun_pages <= RERUN_PAGES_RANGE[1]:
        raise HTTPException(status_code = 400, detail = f"Rerun pages must be between {RERUN_PAGES_RANGE[0]} and {RERUN_PAGES_RANGE[1]}")
    if request.term not in ("winter", "summer"):
        raise HTTPException(status_code = 400, detail = "Term must be winter or summer")
    if not request.courses:
        raise HTTPException(status_code = 400, detail = "No courses")
    with jobs_lock:
        if any(job["state"] not in ("done", "error") for job in jobs.values()):
            raise HTTPException(status_code = 409, detail = "Pipeline is already running")
        job_id = uuid.uuid4().hex[:8]
        jobs[job_id] = {"state": "queued", "results": None, "error": None}
    students = [{"title": c.title, "description": c.description, "term": request.term} for c in request.courses]
    logger.info("Job %s: %s, %s, %d course(s)", job_id, request.mode, request.catalog or request.link, len(students))
    threading.Thread(target = run_job, args = (job_id, request, students), daemon = True).start()
    return {"job_id": job_id}


@app.get("/api/catalogs")
def catalogs():
    """Return the hosts and university names of the saved catalogues."""
    hosts = [path.stem for path in CATALOG_DIR.glob("*.jsonl")]
    return sorted(({"host": host, "name": university_name(host)} for host in hosts), key = lambda c: c["name"])


@app.get("/api/status/{job_id}")
def status(job_id: str):
    """Return the state of the job and its results when it is done."""
    with jobs_lock:
        if job_id in jobs:
            return {"job_id": job_id, **jobs[job_id]}
    path = WEB_RESULTS_DIR / f"{job_id}.json"
    if path.exists():
        with open(path, encoding = "utf-8") as f:
            return {"job_id": job_id, "state": "done", "results": json.load(f), "error": None}
    raise HTTPException(status_code = 404, detail = "Job not found")


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory = FRONTEND_DIR, html = True))
else:
    logger.warning("Frontend not built, run npm run build in %s", FRONTEND_DIR.parent)
