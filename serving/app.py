"""Online path: FastAPI service with /health, /predict (+ /stats for monitoring).

Run from the repo root:
    uvicorn serving.app:app --host 127.0.0.1 --port 8000 --no-access-log
"""
import json
import logging
import threading
import time
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src import config as C

from .inference import Scorer
from .schemas import HealthResponse, PredictionResponse, Transaction

log = logging.getLogger("serving")


class Stats:
    """In-process counters exposed on /stats (a stand-in for Prometheus metrics)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.started = time.time()
        self.requests = self.rejected = self.fallbacks = self.errors = 0
        self.latencies = deque(maxlen=5000)

    def record(self, latency_ms, fallback):
        with self.lock:
            self.requests += 1
            self.fallbacks += int(fallback)
            self.latencies.append(latency_ms)

    def bump(self, field):
        with self.lock:
            setattr(self, field, getattr(self, field) + 1)

    def snapshot(self):
        with self.lock:
            lat = np.array(self.latencies) if self.latencies else np.array([0.0])
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "requests_scored": self.requests,
                "requests_rejected_422": self.rejected,
                "server_errors": self.errors,
                "fallback_responses": self.fallbacks,
                "fallback_rate": round(self.fallbacks / max(self.requests, 1), 5),
                "latency_ms_last5000": {k: round(float(np.percentile(lat, q)), 3) for k, q in (("p50", 50), ("p95", 95), ("p99", 99))},
            }


state = {"scorer": None, "load_error": None}
stats = Stats()


def _setup_logging():
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        fh = logging.FileHandler(C.LOG_DIR / "api.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        root.addHandler(fh)
    root.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _setup_logging()
    try:
        state["scorer"] = Scorer(n_jobs=1)
        state["load_error"] = None
        log.info("model loaded, artifact_version=%s", state["scorer"].version)
    except Exception as exc:
        state["scorer"], state["load_error"] = None, str(exc)
        log.exception("could not load artifacts - service starts in 'unavailable' mode")
    yield


app = FastAPI(title="Fraud scoring service", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def on_validation_error(request, exc: RequestValidationError):
    stats.bump("rejected")
    detail = [{"loc": [str(x) for x in e["loc"]], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health", response_model=HealthResponse)
def health():
    s = state["scorer"]
    if s is None:
        return JSONResponse(status_code=503, content={"status": "unavailable", "model_loaded": False, "artifact_version": None, "detail": state["load_error"]})
    return HealthResponse(status="ok", model_loaded=True, artifact_version=s.version)


@app.get("/stats")
def get_stats():
    return stats.snapshot()


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    scorer = state["scorer"]
    if scorer is None:
        stats.bump("errors")
        raise HTTPException(status_code=503, detail="model artifacts not loaded")

    t0 = time.perf_counter()
    try:
        row = pd.DataFrame([txn.model_dump(exclude={"transaction_id"})]).rename(columns={"amount": "Amount"})
        res = scorer.score_dataframe(row).iloc[0]
        prob, path = float(res["fraud_probability"]), str(res["scoring_path"])
        flag, n_imp = bool(res["is_fraud"]), int(res["n_imputed"])
    except Exception:  # last line of defence: never return a 500 for a valid payload
        log.exception("unexpected scoring error for %s - answering with prior", txn.transaction_id)
        stats.bump("errors")
        prob, path, flag, n_imp = scorer.prior, "fallback_prior", False, 0

    thr = scorer.thresholds[path]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    degraded = path != "primary"
    stats.record(latency_ms, degraded)
    log.info(json.dumps({"id": txn.transaction_id, "p": round(prob, 6), "flag": flag, "path": path, "imputed": n_imp, "ms": round(latency_ms, 3)}))
    return PredictionResponse(
        transaction_id=txn.transaction_id,
        fraud_probability=prob,
        is_fraud=flag,
        threshold=thr if np.isfinite(thr) else None,
        scoring_path=path,
        degraded=degraded,
        n_imputed=n_imp,
        artifact_version=scorer.version,
        latency_ms=round(latency_ms, 3),
    )
