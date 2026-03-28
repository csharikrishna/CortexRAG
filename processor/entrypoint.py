"""
entrypoint.py
─────────────
Entry point for the ephemeral doc-processor container.

Routes to:
- main.py   → if DOC_FILE is set (single file worker)
- merger.py → if MERGER=true is set (batch merger)
"""

from __future__ import annotations

import os
import sys
import time
import logging

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger("entrypoint")


# ─────────────────────────────────────────────────────────────────────────────
# SERVICE HEALTH CHECKS
# ─────────────────────────────────────────────────────────────────────────────

def wait_for_weaviate(url: str, retries: int = 30, delay: int = 3) -> None:
    import urllib.request
    ready = url.rstrip("/") + "/v1/.well-known/ready"
    for i in range(1, retries + 1):
        try:
            with urllib.request.urlopen(ready, timeout=5) as r:
                if r.status == 200:
                    log.info("Weaviate ready  ✓")
                    return
        except Exception:
            pass
        log.info("Waiting for Weaviate ... (%d/%d)", i, retries)
        time.sleep(delay)
    raise RuntimeError(f"Weaviate not reachable at {url} after {retries} attempts")


def wait_for_neo4j(uri: str, user: str, password: str,
                   retries: int = 30, delay: int = 3) -> None:
    try:
        from neo4j import GraphDatabase
    except ImportError:
        log.warning("neo4j driver not installed — skipping Neo4j check")
        return
    for i in range(1, retries + 1):
        try:
            d = GraphDatabase.driver(uri, auth=(user, password))
            with d.session() as s:
                s.run("RETURN 1")
            d.close()
            log.info("Neo4j ready  ✓")
            return
        except Exception:
            pass
        log.info("Waiting for Neo4j ... (%d/%d)", i, retries)
        time.sleep(delay)
    raise RuntimeError(f"Neo4j not reachable at {uri} after {retries} attempts")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    from core.config import get_settings

    settings = get_settings()

    log.info("Checking infrastructure dependencies...")
    try:
        wait_for_weaviate(settings.weaviate_url)
    except Exception as e:
        log.error(str(e))
        sys.exit(1)

    if not settings.skip_neo4j:
        try:
            wait_for_neo4j(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        except Exception as e:
            log.error(str(e))
            sys.exit(1)
    else:
        log.info("Neo4j check skipped.")

    log.info("Infrastructure ready.")

    # ── Route based on env vars ──────────────────────────────────────────────
    if os.environ.get("MERGER") == "true":
        log.info("Mode: MERGER")
        from merger import main as run_merger
        run_merger()
    elif os.environ.get("DOC_FILE"):
        log.info("Mode: WORKER — file: %s", os.environ.get("DOC_FILE"))
        from main import main as run_worker
        run_worker()
    else:
        log.error("Neither DOC_FILE nor MERGER=true set. Exiting.")
        sys.exit(1)


if __name__ == "__main__":
    main()