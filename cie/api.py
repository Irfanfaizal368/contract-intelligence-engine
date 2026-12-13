"""HTTP API and web UI."""

import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException

from . import __version__
from .config import get_settings
from .errors import CIEError, RateLimited
from .service import Engine
from .store import Store

log = logging.getLogger("cie")
STATIC = Path(__file__).parent / "static"
SAMPLES = Path(__file__).parent.parent / "samples"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] | None = Field(default=None, max_length=50)
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 3:
            raise ValueError("question must contain at least 3 non-space characters")
        return v


class SearchRequest(AskRequest):
    mode: str = Field(default="hybrid_rerank", pattern="^(bm25|dense|hybrid|hybrid_rerank)$")


def error(status: int, code: str, message: str, request_id: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
    )


def create_app(engine: Engine | None = None) -> FastAPI:
    settings = engine.settings if engine is not None else get_settings()
    writes = APIRouter()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.samples_only:
            app.state.engine = Engine(settings, store=Store(":memory:"))
        elif app.state.engine is None:
            app.state.engine = Engine(settings)
        if settings.preload_samples or settings.samples_only:
            for f in sorted(SAMPLES.glob("*")):
                if f.suffix in (".pdf", ".docx", ".txt"):
                    app.state.engine.ingest(f.name, f.read_bytes())
        yield

    app = FastAPI(title="Contract Intelligence Engine", version=__version__, lifespan=lifespan)
    app.state.engine = engine

    def eng(request: Request) -> Engine:
        return request.app.state.engine

    hits: dict[str, deque] = defaultdict(deque)
    limited = {("POST", "/ask"), ("POST", "/documents"), ("GET", "report")}

    def over_limit(request: Request) -> bool:
        limit = eng(request).settings.rate_limit_per_min
        key = (request.method, "report" if request.url.path.endswith("/report") else request.url.path)
        if not limit or key not in limited:
            return False
        # Behind a trusted proxy, the last X-Forwarded-For entry is the one the proxy added.
        fwd = request.headers.get("x-forwarded-for", "") if eng(request).settings.trust_proxy else ""
        ip = fwd.split(",")[-1].strip() or (request.client.host if request.client else "?")
        now, q = time.monotonic(), hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= limit:
            return True
        q.append(now)
        return False

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        t = time.perf_counter()
        try:
            if over_limit(request):
                exc = RateLimited("Too many requests. Please wait a minute and try again.")
                response = error(exc.status_code, exc.code, exc.message, rid)
            else:
                response = await call_next(request)
        except Exception:
            log.exception("unhandled error request_id=%s", rid)
            response = error(500, "internal_error", "Unexpected server error.", rid)
        response.headers["x-request-id"] = rid
        log.info(
            "%s %s %s %.0fms rid=%s",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - t) * 1000,
            rid,
        )
        return response

    @app.exception_handler(CIEError)
    async def cie_error(request: Request, exc: CIEError):
        return error(exc.status_code, exc.code, exc.message, request.state.request_id)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        field = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return error(422, "validation_error", f"{field}: {first.get('msg')}", request.state.request_id)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        response = error(exc.status_code, "http_error", str(exc.detail), request.state.request_id)
        response.headers.update(exc.headers or {})
        return response

    @app.get("/health")
    def health(request: Request):
        return {**eng(request).health(), "samples_only": settings.samples_only}

    @writes.post("/documents", status_code=201)
    async def upload(request: Request, file: UploadFile = File(...)):
        limit = eng(request).settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        doc, created = eng(request).ingest(file.filename or "upload", data)
        body = {**doc.to_dict(), "duplicate": not created}
        return JSONResponse(status_code=201 if created else 200, content=body)

    @app.get("/documents")
    def list_documents(request: Request):
        return [d.to_dict() for d in eng(request).store.list_documents()]

    @app.get("/documents/{doc_id}")
    def get_document(doc_id: str, request: Request, include_text: bool = False):
        e = eng(request)
        doc = e.store.get_document(doc_id)
        if not doc:
            return error(404, "not_found", f"Document '{doc_id}' not found.", request.state.request_id)
        body = doc.to_dict()
        if include_text:
            body["text"] = e.store.get_text(doc_id)
        return body

    @app.get("/documents/{doc_id}/chunks")
    def get_chunks(doc_id: str, request: Request):
        e = eng(request)
        if not e.store.get_document(doc_id):
            return error(404, "not_found", f"Document '{doc_id}' not found.", request.state.request_id)
        return [asdict(c) for c in e.store.chunks_for(doc_id)]

    @writes.delete("/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str, request: Request):
        eng(request).delete(doc_id)

    if not settings.samples_only:
        app.include_router(writes)

    @app.post("/search")
    def search(body: SearchRequest, request: Request):
        timings: dict = {}
        hits = eng(request).search(body.question, body.document_ids, body.top_k, body.mode, timings)
        return {
            "timings_ms": {k: round(v, 1) for k, v in timings.items()},
            "results": [{**asdict(h.chunk), "score": h.score, "scores": h.scores, "ranks": h.ranks} for h in hits],
        }

    @app.post("/ask")
    def ask(body: AskRequest, request: Request):
        return asdict(eng(request).ask(body.question, body.document_ids, body.top_k))

    @app.get("/documents/{doc_id}/report")
    def report(doc_id: str, request: Request):
        return eng(request).report(doc_id)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = create_app()
