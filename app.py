import hmac
import os
from dataclasses import asdict
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app

from evaluation import evaluate_suite
from rag import answer

app = FastAPI(title="RAG Evaluation and Observability")
app.mount("/metrics", make_asgi_app())
REQUESTS = Counter("rag_requests", "RAG requests", ["status"])
LATENCY = Histogram("rag_request_duration_seconds", "RAG request duration")
TOKENS = Counter("rag_tokens", "Reported generator tokens", ["direction"])
EVAL = Histogram("rag_evaluation_score", "Observed judge scores",
                 ["framework", "metric"], buckets=(0, .2, .4, .6, .8, .9, 1))
EVAL_RUNS = Counter("rag_evaluation_runs", "Evaluation runs", ["status"])
LAST_SCORE = Gauge("rag_evaluation_latest_score", "Latest successful case score", ["framework", "metric"])
EVAL_LOCK = Lock()
for status in ("ok", "error"):
    REQUESTS.labels(status)
for status in ("ok", "partial", "error"):
    EVAL_RUNS.labels(status)


def observe_score(framework, metric, score):
    EVAL.labels(framework, metric).observe(score)
    LAST_SCORE.labels(framework, metric).set(score)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def enabled(name):
    return os.getenv(name, "0") == "1"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question):
    started = perf_counter()
    status = "error"
    try:
        result = answer(body.question, generate=enabled("ENABLE_GENERATION"))
        for direction, count in (("input", result.input_tokens), ("output", result.output_tokens)):
            if count is not None:
                TOKENS.labels(direction).inc(count)
        status = "ok"
        return asdict(result)
    except Exception:
        raise HTTPException(502, "Generation failed") from None
    finally:
        REQUESTS.labels(status).inc()
        LATENCY.observe(perf_counter() - started)


@app.post("/evaluate")
def evaluate(authorization: str = Header(default="")):
    if not enabled("ENABLE_EVALUATION"):
        raise HTTPException(403, "Evaluation disabled")
    key = os.getenv("EVAL_KEY", "")
    if len(key) < 24 or not hmac.compare_digest(authorization.encode(), ("Bearer " + key).encode()):
        raise HTTPException(401, "Unauthorized")
    if not EVAL_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Evaluation already running")
    status = "error"
    try:
        report = evaluate_suite(observe_score,
                                generate=enabled("ENABLE_GENERATION"))
        status = "partial" if any("error" in row for row in report) else "ok"
        return {"status": status, "results": report}
    except Exception:
        raise HTTPException(502, "Evaluation failed") from None
    finally:
        EVAL_RUNS.labels(status).inc()
        EVAL_LOCK.release()
