from __future__ import annotations

import json
from pathlib import Path

from locust import HttpUser, between, task


def _load_queries() -> list[dict]:
    source = Path(__file__).resolve().parents[1] / "retrieval" / "sample_eval_queries.json"
    return json.loads(source.read_text(encoding="utf-8"))


class RetrievalUser(HttpUser):
    wait_time = between(0.2, 1.0)
    _queries = _load_queries()
    _cursor = 0

    @task(4)
    def retrieve(self):
        case = self._queries[self._cursor % len(self._queries)]
        self._cursor += 1
        payload = {
            "query": case["query"],
            "domain_name": case.get("domain_name", "default"),
            "complexity_level": case.get("complexity_level", "complex"),
            "search_mode": case.get("search_mode", "hybrid"),
            "top_k": case.get("top_k", 5),
        }
        self.client.post("/v1/retrieve", json=payload, name="/v1/retrieve")

    @task(1)
    def metrics(self):
        self.client.get("/v1/retrieve/metrics", name="/v1/retrieve/metrics")
