**Retrieval API Contract**
`Contract Version`: `2026-03-phase3`

**Stable Endpoints**
- `POST /v1/retrieve`
- `POST /v1/rag`
- `GET /v1/retrieve/domains`
- `GET /v1/retrieve/metrics`
- `GET /v1/retrieve/contract`

**Retrieve Response Stability**
- Query identity fields: `query`, `expanded_queries`, `sub_queries`
- Result payload: `results[*].id`, `text`, `doc_name`, `section_name`, `page`, `score`, `source`
- Quality payload: `results[*].grounding_score`, `quality_score`, `quality_flags`, `hop`, `retrieval_signals`
- Observability payload: `total_candidates`, `latency_ms`, `pipeline_trace`, `grounding_summary`, `quality_summary`

**RAG Response Stability**
- `query`
- `answer`
- `citations`
- `retrieval_latency_ms`
- `total_latency_ms`
- `chunks_used`
- `grounding_summary`

**Metrics Response Stability**
- core latency: `last_latency_ms`, `avg_latency_ms`, `p50_latency_ms`, `p95_latency_ms`
- cache: `cache_hits`, `cache_misses`, `cache_hit_rate`, `cache_backends`
- stage timings: `stage_timings_ms`
- scaling: `domain_request_counts`, `executor_workers`
- startup state: `ready`, `startup_warm_stats`, `configured_domains`

**Notes**
- New fields may be added, but the listed fields are the frozen contract for UI and future MCP consumers.
- `GET /v1/retrieve/contract` returns the current contract version and top-level field lists programmatically.
