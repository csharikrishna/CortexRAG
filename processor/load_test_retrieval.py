from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from core.config import PROJECT_ROOT
from retrieval.evaluator import sample_eval_path


@dataclass
class LoadTestResult:
    generated_at_epoch: float
    total_requests: int
    successful_requests: int
    failed_requests: int
    concurrency: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    throughput_rps: float
    error_rate: float
    host: str


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    if len(values) == 1:
        return float(values[0])
    rank = max(0, min(len(values) - 1, round((pct / 100.0) * (len(values) - 1))))
    return float(values[rank])


async def _worker(
    client: httpx.AsyncClient,
    host: str,
    requests_to_send: int,
    query_cases: list[dict],
    latencies: list[float],
    failures: list[str],
) -> None:
    endpoint = host.rstrip("/") + "/v1/retrieve"
    for idx in range(requests_to_send):
        case = query_cases[idx % len(query_cases)]
        payload = {
            "query": case["query"],
            "domain_name": case.get("domain_name", "default"),
            "complexity_level": case.get("complexity_level", "complex"),
            "search_mode": case.get("search_mode", "hybrid"),
            "top_k": int(case.get("top_k", 5)),
        }
        t0 = time.perf_counter()
        try:
            response = await client.post(endpoint, json=payload)
            latency_ms = (time.perf_counter() - t0) * 1000
            if response.status_code == 200:
                latencies.append(latency_ms)
            else:
                failures.append(f"{response.status_code}:{response.text[:120]}")
        except Exception as exc:
            failures.append(str(exc))


async def _run_load_test(host: str, total_requests: int, concurrency: int, query_file: str | None) -> LoadTestResult:
    query_source = Path(query_file) if query_file else sample_eval_path()
    query_cases = json.loads(query_source.read_text(encoding="utf-8"))
    if not query_cases:
        raise ValueError("No load-test queries found.")

    per_worker = total_requests // concurrency
    remainder = total_requests % concurrency
    latencies: list[float] = []
    failures: list[str] = []

    async with httpx.AsyncClient(timeout=30.0) as client:
        started = time.perf_counter()
        tasks = []
        for worker_index in range(concurrency):
            request_count = per_worker + (1 if worker_index < remainder else 0)
            if request_count <= 0:
                continue
            tasks.append(
                _worker(client, host, request_count, query_cases, latencies, failures)
            )
        await asyncio.gather(*tasks)
        elapsed = max(0.001, time.perf_counter() - started)

    successful = len(latencies)
    failed = len(failures)
    avg_latency = (sum(latencies) / successful) if successful else 0.0
    return LoadTestResult(
        generated_at_epoch=time.time(),
        total_requests=total_requests,
        successful_requests=successful,
        failed_requests=failed,
        concurrency=concurrency,
        avg_latency_ms=round(avg_latency, 2),
        p50_latency_ms=round(_percentile(latencies, 50.0), 2),
        p95_latency_ms=round(_percentile(latencies, 95.0), 2),
        throughput_rps=round(successful / elapsed, 2),
        error_rate=round(failed / max(1, total_requests), 4),
        host=host,
    )


async def _run_inprocess_load_test(total_requests: int, concurrency: int, query_file: str | None) -> LoadTestResult:
    import api_server

    query_source = Path(query_file) if query_file else sample_eval_path()
    query_cases = json.loads(query_source.read_text(encoding="utf-8"))
    if not query_cases:
        raise ValueError("No load-test queries found.")

    await api_server._engine.startup()
    latencies: list[float] = []
    failures: list[str] = []
    per_worker = total_requests // concurrency
    remainder = total_requests % concurrency

    transport = httpx.ASGITransport(app=api_server.app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=30.0) as client:
            started = time.perf_counter()
            tasks = []
            for worker_index in range(concurrency):
                request_count = per_worker + (1 if worker_index < remainder else 0)
                if request_count <= 0:
                    continue
                tasks.append(
                    _worker(client, "http://testserver", request_count, query_cases, latencies, failures)
                )
            await asyncio.gather(*tasks)
            elapsed = max(0.001, time.perf_counter() - started)
    finally:
        await api_server._engine.shutdown()

    successful = len(latencies)
    failed = len(failures)
    avg_latency = (sum(latencies) / successful) if successful else 0.0
    return LoadTestResult(
        generated_at_epoch=time.time(),
        total_requests=total_requests,
        successful_requests=successful,
        failed_requests=failed,
        concurrency=concurrency,
        avg_latency_ms=round(avg_latency, 2),
        p50_latency_ms=round(_percentile(latencies, 50.0), 2),
        p95_latency_ms=round(_percentile(latencies, 95.0), 2),
        throughput_rps=round(successful / elapsed, 2),
        error_rate=round(failed / max(1, total_requests), 4),
        host="in-process",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a concurrent load test against the retrieval API.")
    parser.add_argument("--host", default="http://localhost:8000", help="API base URL, e.g. http://localhost:8000")
    parser.add_argument("--requests", type=int, default=100, help="Total requests to send.")
    parser.add_argument("--concurrency", type=int, default=10, help="Concurrent workers.")
    parser.add_argument("--query-file", default=None, help="Optional JSON file of retrieval queries.")
    parser.add_argument("--in-process", action="store_true", help="Run against the local FastAPI app in-process.")
    parser.add_argument(
        "--output-file",
        default=str(PROJECT_ROOT / "reports" / "retrieval_load_test_report.json"),
        help="Path to JSON report output.",
    )
    args = parser.parse_args()

    result = asyncio.run(
        _run_inprocess_load_test(
            total_requests=max(1, args.requests),
            concurrency=max(1, args.concurrency),
            query_file=args.query_file,
        )
        if args.in_process else _run_load_test(
            host=args.host,
            total_requests=max(1, args.requests),
            concurrency=max(1, args.concurrency),
            query_file=args.query_file,
        )
    )
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
