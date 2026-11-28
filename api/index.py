"""EazApply web API: one short request per workflow step.

The browser holds the run's state and calls these in order:
  sources -> jd -> (draft -> score)* -> latex -> compile [-> repair -> compile]*
Nothing is stored server-side. Every step fits well inside a 300 s serverless limit.

Run locally:  uvicorn api.index:app --reload --port 8000
"""

import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

import openai  # noqa: E402
from fastapi import FastAPI, File, Request, UploadFile  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse, Response  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import core.nodes.ats_score as ats_score  # noqa: E402
import core.nodes.jd_extraction as jd_extraction  # noqa: E402
import core.nodes.jd_to_resume as jd_to_resume  # noqa: E402
import core.nodes.latex_to_pdf as latex_to_pdf  # noqa: E402
import core.nodes.resume_to_latex as resume_to_latex  # noqa: E402
from core.compiler import CompilerUnavailable, compile_latex, log_tail  # noqa: E402
from core.models import (  # noqa: E402
    PROVIDERS,
    Provider,
    create_model,
    default_model,
    default_provider_id,
    get_model,
    get_provider,
    model_config,
)
from core.nodes.webscrap import ScrapeError, fetch_page_text  # noqa: E402
from core.sources import SourceError, extract_pdf_text, format_sources  # noqa: E402

KEY_HEADER = "X-LLM-Key"
PROVIDER_HEADER = "X-LLM-Provider"

MAX_SOURCE_FILES = 5
MAX_SOURCE_BYTES = 4 * 1024 * 1024
MAX_URL_CHARS = 2_048
MAX_JD_CHARS = 20_000
MAX_TEXT_CHARS = 60_000
MAX_LATEX_CHARS = 100_000
MAX_LOG_CHARS = 50_000
MAX_FEEDBACK_ITEMS = 20
MAX_FEEDBACK_CHARS = 1_000

COMPILE_LIMIT = 10
COMPILE_WINDOW_SECONDS = 600

app = FastAPI(title="EazApply API", docs_url="/api/docs", openapi_url="/api/openapi.json")


# ---------------------------------------------------------------- errors


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, **extra: Any):
        super().__init__(message)
        self.status, self.code, self.message, self.extra = status, code, message, extra


def _error_response(status: int, code: str, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, **extra}})


@app.exception_handler(ApiError)
async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
    return _error_response(exc.status, exc.code, exc.message, **exc.extra)


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    too_long = any(err.get("type") in ("string_too_long", "too_long") for err in exc.errors())
    if too_long:
        return _error_response(413, "too_large", "Some input is longer than this tool accepts.")
    return _error_response(400, "invalid_request", "The request was missing or had invalid fields.")


# ---------------------------------------------------------------- LLM access


def _user_key(request: Request) -> str | None:
    key = request.headers.get(KEY_HEADER, "").strip()
    return key or None


def _provider(request: Request) -> Provider:
    try:
        return get_provider(request.headers.get(PROVIDER_HEADER, "").strip().lower() or None)
    except ValueError as exc:
        raise ApiError(400, "invalid_request", "Unknown AI provider.") from exc


def _llm_config(request: Request, provider: Provider):
    """Model for this request: the user's own key if sent, else the server's key."""
    key = _user_key(request)
    if key:
        return model_config(create_model(provider.id, key))
    try:
        return model_config(default_model(provider.id))
    except ValueError as exc:
        raise ApiError(
            503, "key_missing", f"This server has no shared {provider.label} key. Add your own key in settings or pick another provider."
        ) from exc


def _run_llm_step(request: Request, step, state: dict) -> dict:
    """Run one node, mapping LLM failures to API errors. Never echoes the key."""
    provider = _provider(request)
    config = _llm_config(request, provider)
    own_key = _user_key(request) is not None
    name = provider.label
    try:
        return step(state, config)
    except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
        if own_key:
            raise ApiError(401, "key_rejected", f"{name} rejected your API key. Check it in settings.") from exc
        raise ApiError(502, "llm_unavailable", f"{name} is unavailable right now. Try again soon or pick another provider.") from exc
    except openai.RateLimitError as exc:
        who = "your key" if own_key else "the shared key"
        raise ApiError(503, "llm_unavailable", f"{name} is rate-limiting {who}. Wait a minute and resume, or pick another provider.") from exc
    except openai.APIStatusError as exc:
        if exc.status_code == 503:
            raise ApiError(503, "llm_unavailable", f"{name} is overloaded right now. Resume in a minute, or pick another provider.") from exc
        raise ApiError(502, "llm_unavailable", f"{name} returned an error (HTTP {exc.status_code}). Try again.") from exc
    except (openai.APIConnectionError, openai.APITimeoutError) as exc:
        raise ApiError(502, "llm_unavailable", f"{name} didn't respond. Resume to try again.") from exc
    except ValueError as exc:
        # Nodes raise ValueError when the model's output is unusable (bad JSON, empty LaTeX, ...).
        raise ApiError(502, "llm_failed", f"The model returned unusable output; retry this step. ({exc})") from exc


# ---------------------------------------------------------------- compile rate limit


class SlidingWindowLimiter:
    """In-memory, per-instance limiter. Leaky across instances, but stops casual abuse."""

    def __init__(self, limit: int, window_seconds: float):
        self.limit, self.window = limit, window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > 10_000:
                self._hits = defaultdict(deque, {k: v for k, v in self._hits.items() if v and now - v[-1] < self.window})
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


compile_limiter = SlidingWindowLimiter(COMPILE_LIMIT, COMPILE_WINDOW_SECONDS)


def _client_ip(request: Request) -> str:
    # Vercel's edge overwrites these headers with the real client address.
    for header in ("x-vercel-forwarded-for", "x-real-ip", "x-forwarded-for"):
        value = request.headers.get(header)
        if value:
            return value.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------- request bodies

Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)]
JdText = Annotated[str, Field(min_length=1, max_length=MAX_JD_CHARS)]
Latex = Annotated[str, Field(min_length=1, max_length=MAX_LATEX_CHARS)]


class JdRequest(BaseModel):
    url: str = Field(min_length=1, max_length=MAX_URL_CHARS)


class DraftRequest(BaseModel):
    jd: JdText
    source_text: Text
    resume_text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    feedback: list[Annotated[str, Field(max_length=MAX_FEEDBACK_CHARS)]] = Field(
        default_factory=list, max_length=MAX_FEEDBACK_ITEMS
    )


class ScoreRequest(BaseModel):
    jd: JdText
    resume_text: Text
    score_history: list[Annotated[float, Field(ge=0, le=10)]] = Field(default_factory=list)


class LatexRequest(BaseModel):
    jd: JdText
    resume_text: Text


class CompileRequest(BaseModel):
    latex: Latex


class RepairRequest(BaseModel):
    latex: Latex
    log: str = Field(min_length=1)


# ---------------------------------------------------------------- endpoints


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/providers")
def providers():
    """Providers the page can offer, and whether each has a shared server key. Keys never leave the server."""
    return {
        "default": default_provider_id(),
        "providers": [
            {"id": p.id, "label": p.label, "model": p.model, "shared_key": p.server_key() is not None, "key_url": p.key_url}
            for p in PROVIDERS.values()
        ],
    }


@app.post("/api/sources")
async def sources(files: list[UploadFile] = File(...)):
    """Extract text from up to 5 resume PDFs. Nothing is kept after the response."""
    if not 1 <= len(files) <= MAX_SOURCE_FILES:
        raise ApiError(400, "invalid_request", f"Upload between 1 and {MAX_SOURCE_FILES} PDFs.")

    total = 0
    extracted: list[tuple[str, str]] = []
    for upload in files:
        data = await upload.read(MAX_SOURCE_BYTES + 1)
        total += len(data)
        if total > MAX_SOURCE_BYTES:
            raise ApiError(413, "too_large", "Uploads are limited to 4 MB in total.")
        name = Path(upload.filename or "resume.pdf").name
        try:
            extracted.append((name, extract_pdf_text(data, name)))
        except SourceError as exc:
            raise ApiError(400, "invalid_source", str(exc)) from exc

    source_text = format_sources(extracted)
    if not source_text:
        raise ApiError(400, "invalid_source", "No text could be read from these PDFs. Scanned images aren't supported.")
    if len(source_text) > MAX_TEXT_CHARS:
        raise ApiError(413, "too_large", "These PDFs contain more text than this tool accepts.")
    return {
        "source_text": source_text,
        "files": [{"name": name, "chars": len(text)} for name, text in extracted],
    }


@app.post("/api/jd")
def jd(body: JdRequest, request: Request):
    """Fetch the job posting and summarize its requirements."""
    try:
        page_text = fetch_page_text(body.url.strip())
    except ScrapeError as exc:
        raise ApiError(422, "scrape_failed", str(exc)) from exc
    result = _run_llm_step(request, jd_extraction.jd_extraction, {"raw_website_text": page_text[:MAX_TEXT_CHARS]})
    return {"jd": result["jd"]}


@app.post("/api/draft")
def draft(body: DraftRequest, request: Request):
    """Write a first draft, or revise `resume_text` using `feedback`."""
    result = _run_llm_step(
        request,
        jd_to_resume.jd_to_resume,
        {
            "jd": body.jd,
            "source_text": body.source_text,
            "resume_text": body.resume_text,
            "ats_feedback": body.feedback,
        },
    )
    return {"resume_text": result["resume_text"]}


@app.post("/api/score")
def score(body: ScoreRequest, request: Request):
    """Score a draft. `next` says whether to revise again or move on to formatting."""
    if len(body.score_history) >= ats_score.ATS_MAX_ITERATIONS:
        raise ApiError(400, "invalid_request", f"A run is limited to {ats_score.ATS_MAX_ITERATIONS} drafts.")
    result = _run_llm_step(
        request,
        ats_score.ats_score,
        {"jd": body.jd, "resume_text": body.resume_text, "ats_score_history": body.score_history},
    )
    history = result["ats_score_history"]
    route = ats_score.route_after_ats_score({"ats_score_history": history, "resume_iteration": len(history)})
    return {
        "score": result["ats_score"],
        "feedback": result["ats_feedback"],
        "score_history": history,
        "next": "revise" if route == "revise_resume" else "finish",
    }


@app.post("/api/latex")
def latex(body: LatexRequest, request: Request):
    """Lay out the chosen draft with the resume template."""
    result = _run_llm_step(
        request, resume_to_latex.resume_to_latex, {"jd": body.jd, "best_resume_text": body.resume_text}
    )
    return {"latex": result["latex"], "filename": result["filename_stem"]}


@app.post("/api/compile")
def compile_pdf(body: CompileRequest, request: Request):
    """Render LaTeX to PDF via the remote compiler (never locally: TeX can read server files)."""
    if not compile_limiter.allow(_client_ip(request)):
        raise ApiError(429, "rate_limited", "Too many PDF renders from your network. Wait a few minutes and retry.")
    try:
        result = compile_latex(body.latex, backend="remote")
    except CompilerUnavailable as exc:
        raise ApiError(503, "compiler_unavailable", "The PDF service is busy. Your resume is safe; retry the compile.") from exc
    if result.pdf is None:
        raise ApiError(422, "compile_failed", "LaTeX compilation failed.", log=log_tail(result.log))
    return Response(result.pdf, media_type="application/pdf")


@app.post("/api/repair")
def repair(body: RepairRequest, request: Request):
    """Ask the model to fix LaTeX that failed to compile, given the compiler log."""

    def step(state: dict, config) -> dict:
        return {"latex": latex_to_pdf.repair_latex(state["latex"], state["log"], get_model(config))}

    result = _run_llm_step(request, step, {"latex": body.latex, "log": log_tail(body.log[-MAX_LOG_CHARS:])})
    return {"latex": result["latex"]}
