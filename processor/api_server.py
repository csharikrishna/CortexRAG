from __future__ import annotations

import json
import os
import time
import sqlite3
import uuid
import subprocess
import threading
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from core.config import RetrievalSettings
from core.logger import log
from retrieval.engine import RetrievalEngine, RetrievalRequest
from retrieval.context_assembler import ContextAssembler

from core.config import get_settings
from indexing.chunking import load_template, chunk_document_file
from indexing.embedding import embed_chunks
from databases.weaviate_store import store_in_weaviate
from utils.chunk_classifier import apply_document_classification

try:
    try:
        from . import mcp_retrieval_tool
        mcp = mcp_retrieval_tool.mcp
    except (ImportError, ValueError, SystemError):
        import mcp_retrieval_tool
        mcp = mcp_retrieval_tool.mcp
    HAS_MCP = True
except ImportError:
    HAS_MCP = False

log.info("MCP Integration Status: %s", "ENABLED" if HAS_MCP else "DISABLED")


# ── Constants ────────────────────────────────────────────────────────────────

DOCKER_NETWORK = os.environ.get("DOCKER_NETWORK", "docnet")
_BASE_PATH     = Path(__file__).resolve().parent
_PROJECT_ROOT  = _BASE_PATH.parent
STREAMLIT_URL  = os.environ.get("STREAMLIT_URL", "http://127.0.0.1:8501")


def _resolve_runtime_path(env_key: str, docker_default: str, local_relative: str) -> str:
    explicit = os.environ.get(env_key)
    if explicit:
        return explicit

    docker_path = Path(docker_default)
    if docker_path.exists():
        return str(docker_path)

    return str((_PROJECT_ROOT / local_relative).resolve())


UPLOAD_DIR     = _resolve_runtime_path("UPLOAD_DIR", "/app/documents", "documents")
REPORTS_DIR    = _resolve_runtime_path("REPORTS_DIR", "/app/reports", "reports")
TEMPLATES_DIR  = _resolve_runtime_path("TEMPLATES_DIR", "/app/templates", "templates")
DB             = os.environ.get("DB_PATH", str((_BASE_PATH / "data" / "jobs.db").resolve()))
os.makedirs(UPLOAD_DIR,  exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


# ── Retrieval engine singleton ───────────────────────────────────────────────

_settings  = RetrievalSettings()
_engine    = RetrievalEngine(_settings)
_assembler = ContextAssembler(
    max_tokens=3072,
    snippet_sentences=5,
    dedup_threshold=0.72,
    inject_graph=True,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting retrieval engine…")
    await _engine.startup()
    log.info("Retrieval engine ready.")
    yield
    await _engine.shutdown()
    log.info("Retrieval engine shut down.")


# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="CogniSearch API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/mcp-status")
async def mcp_status_endpoint():
    return JSONResponse({"mcp_enabled": HAS_MCP, "endpoint": "/mcp/sse" if HAS_MCP else None})


if HAS_MCP:
    try:
        mcp_app = mcp.sse_app()
        app.mount("/mcp", mcp_app)
        log.info("MCP Tool integrated and mounted at /mcp")
    except Exception as e:
        log.error(f"Failed to mount MCP app: {e}")

_STATIC_DIR = _BASE_PATH / "static"


class InMemoryRateLimiter:
    """Simple per-IP sliding-window limiter for API protection."""

    def __init__(self, max_requests: int = 120, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def is_allowed(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._events[key]
            while q and now - q[0] > self.window_seconds:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True


_rate_limiter = InMemoryRateLimiter(
    max_requests=int(os.getenv("RATE_LIMIT_REQUESTS", "120")),
    window_seconds=int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")),
)


# @app.middleware("http")
async def api_guardrails(request: Request, call_next):
    start = time.perf_counter()
    path = request.url.path
    if path not in {"/", "/health"}:
        client_ip = request.client.host if request.client else "unknown"
        limit_key = f"{client_ip}:{path}"
        if not _rate_limiter.is_allowed(limit_key):
            return JSONResponse(
                status_code=429,
                content={
                    "status": "error",
                    "error": "rate_limit_exceeded",
                    "message": "Too many requests. Please retry shortly.",
                },
            )

    try:
        response = await call_next(request)
        latency_ms = (time.perf_counter() - start) * 1000
        log.info("%s %s -> %d in %.1f ms", request.method, path, response.status_code, latency_ms)
        return response
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        log.exception("Unhandled request error %s %s in %.1f ms: %s", request.method, path, latency_ms, exc)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": "internal_error", "message": "Internal server error"},
        )


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed"
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "error": "http_error", "message": detail},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "error": "validation_error",
            "details": jsonable_encoder(exc.errors()),
        },
    )


# ── DB ───────────────────────────────────────────────────────────────────────

def get_conn():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    conn.execute('''CREATE TABLE IF NOT EXISTS jobs (
        job_id      TEXT PRIMARY KEY,
        batch_id    TEXT,
        filename    TEXT,
        status      TEXT DEFAULT 'QUEUED',
        report_file TEXT,
        created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.commit()
    conn.close()
    print("DB ready!")

init_db()

def db_update(job_id, status, report_file=None):
    conn = get_conn()
    conn.execute(
        "UPDATE jobs SET status=?, report_file=? WHERE job_id=?",
        (status, report_file, job_id)
    )
    conn.commit()
    conn.close()

# ── Synchronous In-Process Ingestion ─────────────────────────────────────────

def run_in_process_worker(job_id, doc_file):
    try:
        db_update(job_id, "RUNNING")
        settings = get_settings({})
        template = load_template(settings.template_path)
        doc_path = os.path.join(UPLOAD_DIR, doc_file)
        
        log.info(f"Worker {job_id} chunking {doc_file}...")
        chunks = chunk_document_file(
            fpath=doc_path,
            input_dir=UPLOAD_DIR,
            chunk_size=settings.chunk_size,
            min_content_words=settings.min_content_words,
            overlap_sentences=settings.chunk_overlap_sentences,
            template=template,
        )

        if chunks:
            apply_document_classification(chunks)
            log.info(f"Worker {job_id} embedding {len(chunks)} chunks...")
            embed_chunks(
                chunks,
                settings.model_name,
                rewrite_mode=settings.chunk_rewrite_mode,
                rewrite_workers=settings.chunk_rewrite_workers,
                rewrite_max_tokens=settings.chunk_rewrite_max_tokens,
                rewrite_timeout_seconds=settings.chunk_rewrite_timeout_seconds,
            )

            groups = {}
            for chunk in chunks:
                cat = chunk.category if chunk.category else "default"
                c_name = settings.collection_name if cat == "default" else f"{cat.title()}Chunk"
                groups.setdefault(c_name, []).append(chunk)

            for c_name, group_chunks in groups.items():
                log.info(f"Worker {job_id} storing {len(group_chunks)} chunks in Weaviate: {c_name}")
                store_in_weaviate(
                    group_chunks,
                    settings.weaviate_url,
                    c_name,
                    settings.weaviate_api_key,
                )
            
            db_update(job_id, "COMPLETED")
            log.info(f"Worker {job_id} completely indexed {doc_file}.")
        else:
            log.error(f"Worker {job_id} found no chunks for {doc_file}")
            db_update(job_id, "FAILED")

    except Exception as e:
        log.error(f"Worker {job_id} failed: {e}")
        db_update(job_id, "FAILED")

def worker_thread(job_id, doc_file):
    run_in_process_worker(job_id, doc_file)


# ════════════════════════════════════════════════════════════════════════════
#  EXISTING ROUTES
# ════════════════════════════════════════════════════════════════════════════




def _render_processing_dashboard() -> str:
    index_path = Path(TEMPLATES_DIR) / "index.html"
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return (
        "<html><body style='font-family:Segoe UI,sans-serif;padding:32px;'>"
        "<h2>Legacy Processing Dashboard Unavailable</h2>"
        "<p>The document-processing HTML template was not found.</p>"
        "<p>Use <a href='/'>the RAG home page</a> or <a href='/docs'>/docs</a>.</p>"
        "</body></html>"
    )


@app.get("/processing", response_class=HTMLResponse)
def processing_dashboard():
    return _render_processing_dashboard()


@app.get("/", response_class=HTMLResponse, tags=["UI"])
@app.get("/ui", response_class=HTMLResponse, tags=["UI"])
def rag_interactive_ui():
    """Serve the standalone RAG Retrieval UI at the root and /ui."""
    ui_path = _STATIC_DIR / "rag_ui.html"
    if ui_path.exists():
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))
    return HTMLResponse(
        "<html><body><h2>UI file not found</h2>"
        "<p>Place rag_ui.html in processor/static/</p></body></html>",
        status_code=404,
    )


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    """
    Real-time in-process document ingestion. Fast uploads are fully indexed before returning.
    Allows for immediate Q&A retrieval post-upload!
    """
    batch_id = str(uuid.uuid4())[:8]
    jobs_info = []

    for file in files:
        job_id   = str(uuid.uuid4())[:8]
        doc_file = f"{batch_id}_{file.filename}"
        doc_path = os.path.join(UPLOAD_DIR, doc_file)

        content = await file.read()
        with open(doc_path, "wb") as f_out:
            f_out.write(content)

        conn = get_conn()
        conn.execute(
            "INSERT INTO jobs (job_id, batch_id, filename, status) VALUES (?, ?, ?, 'QUEUED')",
            (job_id, batch_id, file.filename)
        )
        conn.commit()
        conn.close()

        # Run fully synchronously so retrieval is possible exactly upon response
        run_in_process_worker(job_id, doc_file)

        jobs_info.append({"job_id": job_id, "batch_id": batch_id, "filename": file.filename})

    return JSONResponse({"batch_id": batch_id, "jobs": jobs_info})


@app.get("/status")
def all_status():
    conn = get_conn()
    rows = conn.execute(
        "SELECT job_id, batch_id, filename, status, report_file, created_at "
        "FROM jobs ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return JSONResponse({"jobs": [
        {
            "job_id":      r["job_id"],
            "batch_id":    r["batch_id"],
            "filename":    r["filename"],
            "status":      r["status"],
            "report_file": r["report_file"],
            "created_at":  str(r["created_at"])
        }
        for r in rows
    ]})


@app.get("/report/{filename}")
def download_report(filename: str):
    path = os.path.join(REPORTS_DIR, filename)
    if os.path.exists(path):
        return FileResponse(
            path,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename=filename
        )
    return JSONResponse({"error": "Report not found"}, status_code=404)


@app.get("/health")
def health():
    return {"status": "ok", "retrieval_ready": _engine._ready}


# ════════════════════════════════════════════════════════════════════════════
#  RETRIEVAL SCHEMAS
# ════════════════════════════════════════════════════════════════════════════

class RetrieveRequest(BaseModel):
    text: str | None        = Field(default=None, min_length=1, max_length=2048)
    query: str | None       = Field(default=None, min_length=1, max_length=2048)
    query_text: str | None  = Field(default=None, min_length=1, max_length=2048,
                                    description="Spec alias for 'query'")
    domain_name: str        = Field(default="default", min_length=1, max_length=128)
    complexity_level: Literal["low", "high", "complex"] = "complex"
    search_mode: Literal["hybrid", "vector"] = "hybrid"
    top_k: int              = Field(default=10, ge=1, le=50)
    num_chunks: int | None  = Field(default=None, ge=1, le=10,
                                    description="Spec alias for 'top_k' (range 1-10)")
    min_score: float        = Field(default=0.0, ge=0.0, le=1.0)
    filters: dict[str, Any] = Field(default_factory=dict,
                                    description='e.g. {"doc_name": "Cleaning Procedure for Jacketed Glass Reactors.pdf"}')
    use_graph: bool | None  = None
    use_rerank: bool | None = None
    expand_query: bool | None = None
    explain: bool           = Field(default=False, description="Return per-stage latency breakdown")
    # Optional advanced parameters from spec
    top_k_dense: int | None  = Field(default=None, ge=1, le=100,
                                     description="Dense retrieval candidates before fusion")
    top_k_sparse: int | None = Field(default=None, ge=1, le=100,
                                     description="BM25 candidates before fusion")
    rerank_model: Literal["cross-encoder", "colbert"] | None = Field(
        default=None, description="Reranker model selection")
    latency_mode: Literal["speed", "accuracy"] | None = Field(
        default=None, description="'speed' = fewer stages, 'accuracy' = full pipeline")

    @model_validator(mode="after")
    def validate_query_text(self):
        if not self.text and not self.query and not self.query_text:
            raise ValueError("One of 'text', 'query', or 'query_text' is required.")
        return self

    @property
    def resolved_query(self) -> str:
        return (self.text or self.query or self.query_text or "").strip()

    @property
    def resolved_top_k(self) -> int:
        return self.num_chunks if self.num_chunks is not None else self.top_k


class ChunkOut(BaseModel):
    chunk_id: str = Field(description="Unique identifier for this chunk (spec: chunk_id)")
    id: str = Field(description="Internal chunk ID")
    text: str
    doc_name: str
    section_name: str
    page: int | None
    score: float
    source: str
    graph_context: list[str]
    highlight_spans: list[tuple[int, int]]
    metadata: dict[str, Any] = Field(default_factory=dict, description="Source metadata")
    grounding_score: float = 0.0
    quality_score: float = 0.0
    quality_flags: list[str] = Field(default_factory=list)
    hop: int = 0
    retrieval_signals: dict[str, float] = Field(default_factory=dict)


class RetrieveResponse(BaseModel):
    query: str
    domain: str = "default"
    complexity_level: str = "complex"
    expanded_queries: list[str]
    sub_queries: list[str]
    results: list[ChunkOut]
    total_candidates: int
    latency_ms: float
    pipeline_stages_executed: list[str] = Field(default_factory=list)
    pipeline_trace: dict[str, float] | None = None
    grounding_summary: dict[str, Any] | None = None
    quality_summary: dict[str, Any] | None = None


class RAGRequest(BaseModel):
    query: str              = Field(..., min_length=1, max_length=2048)
    domain_name: str        = Field(default="default", min_length=1, max_length=128)
    complexity_level: Literal["low", "high", "complex"] = "complex"
    search_mode: Literal["hybrid", "vector"] = "hybrid"
    top_k: int              = Field(default=8, ge=1, le=30)
    min_score: float        = Field(default=0.0, ge=0.0, le=1.0)
    filters: dict           = Field(default_factory=dict)
    use_graph: bool | None  = None
    use_rerank: bool | None = None
    expand_query: bool | None = None
    max_tokens: int         = Field(default=1024, ge=64, le=4096)
    system_prompt: str | None = None


class CitationOut(BaseModel):
    index: int
    doc_name: str
    section_name: str
    page: int | None


class RAGResponse(BaseModel):
    query: str
    answer: str
    citations: list[CitationOut]
    retrieval_latency_ms: float
    total_latency_ms: float
    chunks_used: int
    grounding_summary: dict[str, Any] | None = None


class DomainInfo(BaseModel):
    collection_name: str
    graph_database: str


class DomainsResponse(BaseModel):
    domains: dict[str, DomainInfo]


class RetrievalMetricsResponse(BaseModel):
    ready: bool
    request_count: int
    cache_hits: int
    cache_misses: int
    error_count: int
    last_latency_ms: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    cache_hit_rate: float
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    cache_backends: dict[str, Any] = Field(default_factory=dict)
    domain_request_counts: dict[str, int] = Field(default_factory=dict)
    startup_warm_stats: dict[str, Any] = Field(default_factory=dict)
    executor_workers: dict[str, int] = Field(default_factory=dict)
    configured_domains: dict[str, DomainInfo]


class ApiContractResponse(BaseModel):
    contract_version: str
    retrieve_fields: list[str]
    rag_fields: list[str]
    metrics_fields: list[str]


# ════════════════════════════════════════════════════════════════════════════
#  POST /retrieve
# ════════════════════════════════════════════════════════════════════════════

def _effective_bool(value: bool | None, default: bool) -> bool:
    return default if value is None else value


def _compute_pipeline_stages(complexity: str) -> list[str]:
    """Derive which pipeline stages were executed based on the complexity tier."""
    if complexity == "low":
        return ["dense"]
    if complexity == "high":
        return ["dense", "sparse", "rerank"]
    return ["dense", "sparse", "fusion", "query_expansion", "multi_hop", "rerank"]


@app.post("/retrieve", response_model=RetrieveResponse, tags=["Retrieval"])
@app.post("/v1/retrieve", response_model=RetrieveResponse, tags=["Retrieval"])
async def retrieve(body: RetrieveRequest):
    """
    Hybrid semantic search over all ingested documents.
    Combines Weaviate vector + BM25 with Neo4j graph traversal,
    fused via RRF and reranked by BGE cross-encoder.

    Accepts spec-compliant fields: query_text, num_chunks, top_k_dense,
    top_k_sparse, rerank_model, latency_mode.
    """
    # Apply latency_mode override: speed → low, accuracy → complex
    effective_complexity = body.complexity_level
    if body.latency_mode == "speed" and body.complexity_level == "complex":
        effective_complexity = "high"
    elif body.latency_mode == "accuracy" and body.complexity_level == "low":
        effective_complexity = "complex"

    req = RetrievalRequest(
        query=body.resolved_query,
        domain_name=body.domain_name,
        complexity_level=effective_complexity,
        search_mode=body.search_mode,
        top_k=body.resolved_top_k,
        min_score=body.min_score,
        filters=body.filters,
        use_graph=_effective_bool(body.use_graph, True),
        use_rerank=_effective_bool(body.use_rerank, True),
        expand_query=_effective_bool(body.expand_query, True),
        explain=body.explain,
    )
    try:
        result = await _engine.retrieve(req)
    except Exception as exc:
        log.error("Retrieval failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return RetrieveResponse(
        query=result.query,
        domain=body.domain_name,
        complexity_level=effective_complexity,
        expanded_queries=result.expanded_queries,
        sub_queries=result.sub_queries,
        results=[
            ChunkOut(
                chunk_id=c.id,
                id=c.id,
                text=c.text,
                doc_name=c.doc_name,
                section_name=c.section_name,
                page=c.page,
                score=round(c.score, 4),
                source=c.source,
                graph_context=c.graph_context,
                highlight_spans=c.highlight_spans,
                metadata={"source": c.doc_name, "section": c.section_name, "page": c.page},
                grounding_score=round(c.grounding_score, 4),
                quality_score=round(c.quality_score, 4),
                quality_flags=c.quality_flags,
                hop=c.hop,
                retrieval_signals={k: round(v, 4) for k, v in c.retrieval_signals.items()},
            )
            for c in result.chunks
        ],
        total_candidates=result.total_candidates,
        latency_ms=round(result.latency_ms, 1),
        pipeline_stages_executed=_compute_pipeline_stages(effective_complexity),
        pipeline_trace=result.pipeline_trace,
        grounding_summary=result.grounding_summary,
        quality_summary=result.quality_summary,
    )


@app.get("/v1/retrieve/domains", response_model=DomainsResponse, tags=["Retrieval"])
def retrieval_domains():
    return DomainsResponse(domains=_engine.available_domains())


@app.get("/v1/retrieve/metrics", response_model=RetrievalMetricsResponse, tags=["Retrieval"])
def retrieval_metrics():
    return RetrievalMetricsResponse(**_engine.get_metrics_snapshot())


@app.get("/v1/retrieve/contract", response_model=ApiContractResponse, tags=["Retrieval"])
def retrieval_contract():
    return ApiContractResponse(
        contract_version=_settings.api_contract_version,
        retrieve_fields=sorted(RetrieveResponse.model_fields.keys()),
        rag_fields=sorted(RAGResponse.model_fields.keys()),
        metrics_fields=sorted(RetrievalMetricsResponse.model_fields.keys()),
    )


# ── LLM Helpers ──────────────────────────────────────────────────────────────

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_FALLBACK_MODELS = [
    model.strip()
    for model in [
        GROQ_MODEL,
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    ]
    if model and model.strip()
]

def _get_api_key(provider: str) -> str:
    if provider == "groq":
        return GROQ_API_KEY
    return ""


async def _call_groq_chat(http: httpx.AsyncClient, system: str, prompt: str, max_tokens: int) -> str:
    last_error: Exception | None = None
    tried: list[str] = []

    for model_name in GROQ_FALLBACK_MODELS:
        if model_name in tried:
            continue
        tried.append(model_name)
        try:
            resp = await http.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()
            log.warning("Groq chat failed for model %s: %s", model_name, detail or exc)
            last_error = HTTPException(
                502,
                f"Groq request failed for model {model_name}: {detail or str(exc)}",
            )
            continue
        except Exception as exc:
            log.warning("Groq chat failed for model %s: %s", model_name, exc)
            last_error = exc
            continue

    if isinstance(last_error, HTTPException):
        raise last_error
    raise HTTPException(502, f"Groq request failed: {last_error}")

async def _call_llm(system: str, prompt: str, max_tokens: int) -> str:
    async with httpx.AsyncClient(timeout=60.0) as http:
        if LLM_PROVIDER == "groq":
            api_key = _get_api_key("groq")
            if not api_key: raise HTTPException(503, "GROQ_API_KEY not set")
            return await _call_groq_chat(http, system, prompt, max_tokens)
        else: # ollama
            try:
                resp = await http.post(f"{OLLAMA_URL}/api/chat", json={
                    "model": OLLAMA_MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}], "stream": False, "options": {"num_predict": max_tokens}
                })
                resp.raise_for_status()
                return resp.json()["message"]["content"]
            except Exception as exc:
                if GROQ_API_KEY:
                    log.warning("Ollama unavailable for /v1/rag (%s). Falling back to Groq.", exc)
                    return await _call_groq_chat(http, system, prompt, max_tokens)
                raise HTTPException(502, f"Ollama connection failed: {exc}") from exc

async def _stream_llm(system: str, prompt: str, max_tokens: int):
    async with httpx.AsyncClient(timeout=90.0) as http:
        if LLM_PROVIDER == "groq":
            api_key = _get_api_key("groq")
            if not api_key: raise HTTPException(503, "GROQ_API_KEY not set")
            async with http.stream("POST", "https://api.groq.com/openai/v1/chat/completions", headers={
                "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"
            }, json={
                "model": GROQ_MODEL, "max_tokens": max_tokens, "stream": True, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            }) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        raw = line[5:].strip()
                        if raw == "[DONE]": break
                        try: event = json.loads(raw)
                        except: continue
                        if event.get("choices") and event["choices"][0].get("delta", {}).get("content"):
                            yield event["choices"][0]["delta"]["content"]
        else: # ollama
            try:
                async with http.stream("POST", f"{OLLAMA_URL}/api/chat", json={
                    "model": OLLAMA_MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}], "stream": True
                }) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if line:
                            event = json.loads(line)
                            if event.get("message", {}).get("content"):
                                yield event["message"]["content"]
            except Exception as exc:
                if not GROQ_API_KEY:
                    raise HTTPException(502, f"Ollama streaming connection failed: {exc}") from exc
                log.warning("Ollama unavailable for /rag/stream (%s). Falling back to Groq streaming.", exc)
                async with http.stream("POST", "https://api.groq.com/openai/v1/chat/completions", headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"
                }, json={
                    "model": GROQ_MODEL, "max_tokens": max_tokens, "stream": True, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
                }) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if line.startswith("data:"):
                            raw = line[5:].strip()
                            if raw == "[DONE]":
                                break
                            try:
                                event = json.loads(raw)
                            except Exception:
                                continue
                            if event.get("choices") and event["choices"][0].get("delta", {}).get("content"):
                                yield event["choices"][0]["delta"]["content"]


# ════════════════════════════════════════════════════════════════════════════
#  POST /rag
# ════════════════════════════════════════════════════════════════════════════

@app.post("/rag", response_model=RAGResponse, tags=["Retrieval"])
@app.post("/v1/rag", response_model=RAGResponse, tags=["Retrieval"])
async def rag(body: RAGRequest):
    """
    Retrieve relevant document sections and generate a cited answer.
    """
    t0 = time.perf_counter()
    try:
        result = await _engine.retrieve(RetrievalRequest(
            query=body.query,
            domain_name=body.domain_name,
            complexity_level=body.complexity_level,
            search_mode=body.search_mode,
            top_k=body.top_k,
            min_score=body.min_score,
            filters=body.filters,
            use_graph=_effective_bool(body.use_graph, True),
            use_rerank=_effective_bool(body.use_rerank, True),
            expand_query=_effective_bool(body.expand_query, True),
        ))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}")

    retrieval_ms = (time.perf_counter() - t0) * 1000

    if not result.chunks:
        return RAGResponse(
            query=body.query, answer="No relevant content found in documents.",
            citations=[], retrieval_latency_ms=round(retrieval_ms, 1),
            total_latency_ms=round(retrieval_ms, 1), chunks_used=0,
            grounding_summary=result.grounding_summary,
        )

    payload = _assembler.assemble(body.query, result.chunks)
    system  = body.system_prompt or "You are a precise document assistant. Answer using ONLY the provided context. Cite facts with [N]."
    prompt  = f"Context:\n{payload.context_text}\n\nQuestion: {body.query}"

    try:
        answer = await _call_llm(system, prompt, body.max_tokens)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return RAGResponse(
        query=body.query,
        answer=answer,
        citations=[
            CitationOut(
                index=c.index,
                doc_name=c.doc_name,
                section_name=c.section_name,
                page=c.page,
            )
            for c in payload.citations
        ],
        retrieval_latency_ms=round(retrieval_ms, 1),
        total_latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        chunks_used=payload.chunks_used,
        grounding_summary=result.grounding_summary,
    )


# ════════════════════════════════════════════════════════════════════════════
#  GET /rag/stream  — SSE streaming answer
# ════════════════════════════════════════════════════════════════════════════

@app.get("/rag/stream", tags=["Retrieval"])
async def rag_stream(
    query: str,
    top_k: int = 8,
    max_tokens: int = 1024,
    doc_name: str | None = None,
):
    """
    Streaming version of /rag via Server-Sent Events.
    Events: retrieval_done → token (×N) → citations → done
    """
    filters = {"doc_name": doc_name} if doc_name else {}

    async def event_stream():
        t0 = time.perf_counter()

        result = await _engine.retrieve(RetrievalRequest(
            query=query, top_k=top_k, filters=filters,
            use_graph=True, use_rerank=True,
        ))
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)
        yield _sse({"type": "retrieval_done", "chunks": len(result.chunks), "latency_ms": retrieval_ms})

        if not result.chunks:
            yield _sse({"type": "token", "text": "No relevant content found."})
            yield _sse({"type": "done"})
            return

        payload = _assembler.assemble(query, result.chunks)
        system  = "You are a precise document assistant. Answer using only the provided context. Cite facts with [N]."
        prompt  = f"Context:\n{payload.context_text}\n\nQuestion: {query}"

        try:
            async for token in _stream_llm(system, prompt, max_tokens):
                yield _sse({"type": "token", "text": token})
        except Exception as exc:
            yield _sse({"type": "error", "message": str(exc)})
            return

        yield _sse({
            "type": "citations",
            "data": [
                {"index": c.index, "doc_name": c.doc_name,
                 "section_name": c.section_name, "page": c.page}
                for c in payload.citations
            ],
        })
        yield _sse({"type": "done"})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"
