'''API for the frontend: starts the pipeline in the background and returns its status and results'''
#uv run uvicorn app.web.server:app --port 8001
import json
import uuid
import logging
import threading
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from app import logging_config
import app.config as config
from app.crawler.helpers import host_of

logger = logging.getLogger("app.web.server")

RESULTS_DIR = config.ROOT / "app" / "data" / "results"
CATALOG_DIR = config.ROOT / "app" / "data" / "catalogs"
NAMES_PATH = config.ROOT / "app" / "web" / "universities.json"
FRONTEND_DIR = config.ROOT / "frontend" / "dist"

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
    term: str = "winter"
    courses: list[Course]


def match_catalog(host, students, on_stage = None):
    """Match the student courses with a saved catalogue, without crawling and extraction."""
    from app.matching import catalog
    from app.core.pipeline import match_all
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
            results = pipeline([request.link], students, domain_config = request.domain_config, on_stage = on_stage)
            if not results:
                raise RuntimeError("Pipeline returned no results, check the logs")
        results = results_to_json(results)
        RESULTS_DIR.mkdir(parents = True, exist_ok = True)
        with open(RESULTS_DIR / f"{job_id}.json", "w", encoding = "utf-8") as f:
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
    path = RESULTS_DIR / f"{job_id}.json"
    if path.exists():
        with open(path, encoding = "utf-8") as f:
            return {"job_id": job_id, "state": "done", "results": json.load(f), "error": None}
    raise HTTPException(status_code = 404, detail = "Job not found")


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory = FRONTEND_DIR, html = True))
else:
    logger.warning("Frontend not built, run npm run build in %s", FRONTEND_DIR.parent)
