"""FastAPI backend (section 10 of the PRD)."""

from __future__ import annotations

import json
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.config import (
    MissingConfigError,
    PipelineConfig,
    Settings,
    deep_merge,
    get_settings,
    list_configs,
    load_pipeline_config,
)
from app.core.cost import BudgetExceeded
from app.core.logging import get_logger, setup_logging
from app.pipeline import QueryResult, RAGPipeline

log = get_logger("api")
_state: dict[str, Any] = {"pipeline": None, "jobs": {}}
_lock = threading.Lock()

app = FastAPI(
    title="DocMind", version="1.0.0", description="Gemini-powered RAG system with embedding and model benchmarking"
)


def get_pipeline() -> RAGPipeline:
    with _lock:
        if _state["pipeline"] is None:
            settings = get_settings()
            setup_logging(settings.log_level)
            _state["pipeline"] = RAGPipeline(settings)
        return _state["pipeline"]


def get_settings_dep() -> Settings:
    return get_settings()


@app.exception_handler(MissingConfigError)
async def _missing_cfg(_, exc: MissingConfigError):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(BudgetExceeded)
async def _budget(_, exc: BudgetExceeded):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=402, content={"detail": str(exc)})


# ---------------------------------------------------------------- request models
class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    config_id: str = "default"  # name of configs/<name>.yaml
    config_overrides: dict[str, Any] | None = None  # deep-merged into the named config
    doc_ids: list[str] | None = None


class CompareRequest(BaseModel):
    question: str = Field(min_length=1)
    config_ids: list[str] = Field(min_length=2)
    doc_ids: list[str] | None = None


class BenchmarkRequest(BaseModel):
    sweep: str  # path to a sweep YAML, e.g. configs/sweeps/e1_chunking.yaml
    questions: str = "eval/datasets/questions.jsonl"
    budget_usd: float = 5.0
    k: int = 5
    skip_judge: bool = False


def resolve_config(req_id: str, overrides: dict | None, settings: Settings) -> PipelineConfig:
    try:
        cfg = load_pipeline_config(req_id, settings)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    if overrides:
        cfg = PipelineConfig.model_validate(deep_merge(cfg.model_dump(), overrides))
    return cfg


# ---------------------------------------------------------------- routes
@app.get("/health")
def health(settings: Settings = Depends(get_settings_dep)) -> dict:
    deps = {
        "gemini_api_key": bool(settings.gemini_api_key and settings.gemini_api_key != "your_key_here"),
        "gemini_fast_model": bool(settings.gemini_fast_model),
        "gemini_pro_model": bool(settings.gemini_pro_model),
    }
    qdrant = None
    if settings.qdrant_url:
        try:
            import requests

            qdrant = requests.get(f"{settings.qdrant_url}/healthz", timeout=2).ok
        except Exception:  # noqa: BLE001
            qdrant = False
    return {"status": "ok", "dependencies": deps, "qdrant": qdrant, "configs": list_configs(settings)}


@app.get("/configs")
def configs(settings: Settings = Depends(get_settings_dep)) -> dict:
    return {"configs": list_configs(settings)}


@app.post("/documents")
async def upload_document(
    file: UploadFile = File(...), title: str | None = Form(None), pipeline: RAGPipeline = Depends(get_pipeline)
) -> dict:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / Path(file.filename).name  # strip any client-supplied directories
        tmp.write_bytes(await file.read())
        doc = pipeline.ingest_pdf(tmp, title=title)
    return {"doc_id": doc.doc_id, "title": doc.title, "num_pages": doc.num_pages}


@app.get("/documents")
def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)) -> list[dict]:
    return [d.__dict__ for d in pipeline.documents()]


@app.post("/query", response_model=QueryResult)
def query(
    req: QueryRequest, pipeline: RAGPipeline = Depends(get_pipeline), settings: Settings = Depends(get_settings_dep)
) -> QueryResult:
    cfg = resolve_config(req.config_id, req.config_overrides, settings)
    try:
        return pipeline.query(req.question, cfg, req.doc_ids)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/query/stream")
def query_stream(
    req: QueryRequest, pipeline: RAGPipeline = Depends(get_pipeline), settings: Settings = Depends(get_settings_dep)
) -> StreamingResponse:
    cfg = resolve_config(req.config_id, req.config_overrides, settings)

    def events():
        try:
            for ev in pipeline.stream_query(req.question, cfg, req.doc_ids):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as exc:  # noqa: BLE001 - surface as a graceful SSE error event
            log.exception("stream_failed")
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/compare")
def compare(
    req: CompareRequest, pipeline: RAGPipeline = Depends(get_pipeline), settings: Settings = Depends(get_settings_dep)
) -> dict:
    results = {}
    for cid in req.config_ids:
        cfg = resolve_config(cid, None, settings)
        try:
            results[cid] = pipeline.query(req.question, cfg, req.doc_ids).model_dump()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    return {"question": req.question, "results": results}


def _run_job(run_key: str, req: BenchmarkRequest) -> None:
    from eval.run_benchmark import run

    jobs = _state["jobs"]
    jobs[run_key] = {"status": "running"}
    try:
        out = run(Path(req.sweep), Path(req.questions), req.budget_usd, req.k, req.skip_judge)
        jobs[run_key] = {"status": "complete", "run_id": out.name}
    except BaseException as exc:  # noqa: BLE001
        log.exception("benchmark_failed")
        jobs[run_key] = {"status": "failed", "error": str(exc)}


@app.post("/benchmark/run", status_code=202)
def benchmark_run(req: BenchmarkRequest, background: BackgroundTasks) -> dict:
    if not Path(req.sweep).exists():
        raise HTTPException(404, f"Sweep file not found: {req.sweep}")
    job_id = uuid.uuid4().hex[:10]
    _state["jobs"][job_id] = {"status": "queued"}
    background.add_task(_run_job, job_id, req)
    return {"job_id": job_id, "status": "queued", "poll": f"/benchmark/{job_id}"}


@app.get("/benchmark")
def benchmark_list(settings: Settings = Depends(get_settings_dep)) -> dict:
    d = settings.results_dir
    runs = sorted((p.name for p in d.iterdir() if (p / "results.json").exists()), reverse=True) if d.exists() else []
    return {"runs": runs}


@app.get("/benchmark/{run_id}")
def benchmark_get(run_id: str, settings: Settings = Depends(get_settings_dep)) -> dict:
    job = _state["jobs"].get(run_id)
    if job and job["status"] != "complete":
        return job
    real_id = job["run_id"] if job else run_id
    if "/" in real_id or ".." in real_id:
        raise HTTPException(400, "Invalid run id")
    path = settings.results_dir / real_id
    if not (path / "results.json").exists():
        raise HTTPException(404, f"Run not found: {run_id}")
    payload = json.loads((path / "results.json").read_text())
    if (path / "results.csv").exists():
        df = pd.read_csv(path / "results.csv")
        payload["rows"] = json.loads(df.drop(columns=["context_text"], errors="ignore").to_json(orient="records"))
    return payload
