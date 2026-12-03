"""Phase 4: empirical latency / throughput profiling.

    python -m serving.benchmark --mode inproc      # model + preprocessing only (no HTTP)
    python -m serving.benchmark --mode batch       # records / second
    python -m serving.benchmark --mode api         # needs the server running on --url
    python -m serving.benchmark --mode all         # everything (api is skipped if server is down)

Use 127.0.0.1, not 'localhost': on Windows 'localhost' can add ~200 ms of IPv6 fallback per call.
"""
import argparse
import json
import os
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

from .schemas import to_payload


def _lat_stats(lat_ms, wall_s=None):
    a = np.asarray(lat_ms, dtype=float)
    out = {
        "n": int(len(a)),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(a.mean()),
        "max_ms": float(a.max()),
    }
    if wall_s:
        out["throughput_rps"] = float(len(a) / wall_s)
    return out


def _test_frame():
    return pd.read_csv(C.PROC_DIR / "test.csv")


def bench_inproc(n):
    from .inference import Scorer

    scorer = Scorer(n_jobs=1)
    rows = _test_frame().sample(n, random_state=C.SEED, replace=True)[C.RAW_INPUT_COLS]
    frames = [rows.iloc[[i]] for i in range(n)]
    for f in frames[:50]:  # warm-up
        scorer.score_dataframe(f)
    lat = []
    for f in frames:
        t = time.perf_counter()
        scorer.score_dataframe(f)
        lat.append((time.perf_counter() - t) * 1000)
    return _stats_with_lat(lat)


def _stats_with_lat(lat, wall=None):
    s = _lat_stats(lat, wall)
    s["_raw"] = lat
    return s


def bench_batch(sizes, repeats=3):
    from .inference import Scorer, validate_frame

    scorer = Scorer(n_jobs=-1)
    base = _test_frame()[C.RAW_INPUT_COLS]
    results = []
    for n in sizes:
        df = pd.concat([base] * (n // len(base) + 1), ignore_index=True).iloc[:n]
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            ok = validate_frame(df) == ""
            scorer.score_dataframe(df[ok])
            times.append(time.perf_counter() - t)
        med = statistics.median(times)
        results.append({"rows": n, "median_seconds": med, "records_per_sec": n / med})
        print(f"  batch {n:>9,} rows: {med:7.3f}s  -> {n / med:,.0f} records/s")
    return results


def _payloads(n):
    rows = _test_frame().sample(n, random_state=C.SEED, replace=True)
    return [to_payload(r, f"bench-{i}") for i, (_, r) in enumerate(rows.iterrows())]


def bench_api(url, n, warmup, concurrency):
    import requests

    payloads = _payloads(n + warmup)
    endpoint = url.rstrip("/") + "/predict"
    out = {}

    s = requests.Session()
    for p in payloads[:warmup]:
        s.post(endpoint, json=p, timeout=10)
    lat, errors, t_all = [], 0, time.perf_counter()
    for p in payloads[warmup:]:
        t = time.perf_counter()
        r = s.post(endpoint, json=p, timeout=10)
        lat.append((time.perf_counter() - t) * 1000)
        errors += r.status_code != 200
    out["api_sequential"] = _stats_with_lat(lat, time.perf_counter() - t_all)
    out["api_sequential"]["errors"] = int(errors)

    import threading

    local = threading.local()

    def call(p):
        if not hasattr(local, "s"):
            local.s = requests.Session()
        t = time.perf_counter()
        r = local.s.post(endpoint, json=p, timeout=30)
        return (time.perf_counter() - t) * 1000, r.status_code != 200

    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        res = list(ex.map(call, payloads[warmup:]))
    wall = time.perf_counter() - t_all
    out["api_concurrent"] = _stats_with_lat([r[0] for r in res], wall)
    out["api_concurrent"]["errors"] = int(sum(r[1] for r in res))
    out["api_concurrent"]["concurrency"] = concurrency
    return out


def _server_up(url):
    import requests

    try:
        return requests.get(url.rstrip("/") + "/health", timeout=3).status_code == 200
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["inproc", "batch", "api", "all"], default="all")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=1000, help="measured requests for latency tests")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    results = {"environment": {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(), "processor": platform.processor()}}
    if args.mode in ("inproc", "all"):
        print("In-process single-row scoring ...")
        results["inproc_single_row"] = bench_inproc(args.n)
    if args.mode in ("batch", "all"):
        print("Batch throughput ...")
        results["batch"] = bench_batch([1_000, 10_000, 100_000, 500_000])
    if args.mode in ("api", "all"):
        if _server_up(args.url):
            print(f"HTTP API at {args.url} ...")
            results.update(bench_api(args.url, args.n, args.warmup, args.concurrency))
        else:
            print(f"!! server not reachable at {args.url} - start it first; skipping API benchmark")

    # histogram for the report
    series = {k: v["_raw"] for k, v in results.items() if isinstance(v, dict) and "_raw" in v}
    if series:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        hi = max(np.percentile(v, 99.5) for v in series.values())
        for k, v in series.items():
            ax.hist(np.clip(v, 0, hi), bins=60, alpha=0.6, label=k)
        ax.set(xlabel="latency (ms)", ylabel="requests", title="Latency distribution")
        ax.legend(fontsize=8)
        fig.tight_layout()
        C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(C.OUTPUT_DIR / "latency_hist.png", dpi=160)
        plt.close(fig)
    for v in results.values():
        if isinstance(v, dict):
            v.pop("_raw", None)

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = C.OUTPUT_DIR / "benchmark_results.json"
    if path.exists() and args.mode != "all":  # merge partial runs
        old = json.loads(path.read_text())
        old.update(results)
        results = old
    path.write_text(json.dumps(results, indent=2))
    for k in ("inproc_single_row", "api_sequential", "api_concurrent"):
        if k in results:
            r = results[k]
            print(f"{k:18s} p50={r['p50_ms']:.2f} ms  p95={r['p95_ms']:.2f} ms  p99={r['p99_ms']:.2f} ms  max={r['max_ms']:.1f} ms" + (f"  {r['throughput_rps']:.0f} req/s" if "throughput_rps" in r else ""))
    print("saved outputs/benchmark_results.json and outputs/latency_hist.png")


if __name__ == "__main__":
    main()
