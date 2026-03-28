"""
graphdb.py
==========
Pushes extracted document metadata into Neo4j as a knowledge graph.

Graph Schema
------------
Nodes:
  (:Document   {name, source_file, template_id, total_pages, total_blocks})
  (:Section    {name, doc_name})
  (:Field      {name, value, doc_name})
  (:Entry      {doc_name, section_name, _index, _key, ...entry properties})
  (:Heading    {text, level_name, doc_name, section_name, _key})
  (:Reference  {document_id, document_name, doc_name})

Relationships:
  (Document)-[:HAS_SECTION]  ->(Section)
  (Section) -[:HAS_FIELD]    ->(Field)
  (Section) -[:HAS_ENTRY]    ->(Entry)
  (Section) -[:HAS_HEADING]  ->(Heading)
  (Heading) -[:HAS_CHILD]    ->(Heading)
  (Document)-[:REFERENCES]   ->(Reference)
  (Document)-[:SIMILAR_TO {score, section}]->(Document)

Usage
-----
    from databases.graphdb import Neo4jGraph

    graph = Neo4jGraph(uri="bolt://localhost:7687", user="neo4j", password="yourpassword")
    graph.clear()
    graph.push_document(result)
    graph.close()

Install
-------
    pip install neo4j
"""

from __future__ import annotations

import re
from typing import Any

from core.logger import log

try:
    from neo4j import GraphDatabase, Driver, Session
    HAS_NEO4J = True
except ImportError:
    HAS_NEO4J = False
    log.warning("neo4j package not installed. Run: pip install neo4j")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, int, float)):
        return value
    return str(value)


def _slug(text: str) -> str:
    return re.sub(r"[^\w]", "_", text.strip().lower())


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS
# ─────────────────────────────────────────────────────────────────────────────

class Neo4jGraph:
    """
    Manages the Neo4j connection and all graph write operations.
    Use as a context manager or call .close() explicitly.
    """

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        if not HAS_NEO4J:
            raise RuntimeError("neo4j package not installed. Run: pip install neo4j")

        self._driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
        self._database = database
        log.info("Connected to Neo4j at %s (db=%s)", uri, database)
        self._create_indexes()

    def close(self) -> None:
        self._driver.close()
        log.info("Neo4j connection closed.")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ── Indexes ───────────────────────────────────────────────────────────────

    def _create_indexes(self) -> None:
        queries = [
            "CREATE CONSTRAINT doc_name_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.name IS UNIQUE",
            "CREATE INDEX section_idx IF NOT EXISTS FOR (s:Section) ON (s.doc_name, s.name)",
            "CREATE INDEX field_idx   IF NOT EXISTS FOR (f:Field)   ON (f.doc_name, f.name)",
            "CREATE INDEX ref_idx     IF NOT EXISTS FOR (r:Reference) ON (r.doc_name, r.document_id)",
        ]
        with self._driver.session(database=self._database) as session:
            for q in queries:
                try:
                    session.run(q)
                except Exception as exc:
                    log.debug("Index/constraint note: %s", exc)

    # ── Clear ─────────────────────────────────────────────────────────────────

    def clear(self) -> None:
        with self._driver.session(database=self._database) as session:
            session.run("MATCH (n) DETACH DELETE n")
        log.info("Neo4j graph cleared.")

    # ── Push document ─────────────────────────────────────────────────────────

    def push_document(self, result: dict) -> None:
        meta = result.get("_meta", {})
        if not meta and isinstance(result.get("document_info"), dict):
            doc_info = result["document_info"]
            meta = {
                "source_file": doc_info.get("document_name", "unknown"),
                "template_id": doc_info.get("template_id"),
                "template_ver": doc_info.get("template_ver"),
                "total_pages": doc_info.get("total_pages"),
                "total_blocks": doc_info.get("total_blocks"),
                "category": doc_info.get("category"),
                "category_confidence": doc_info.get("category_confidence"),
                "category_keywords": doc_info.get("category_keywords"),
                "category_summary": doc_info.get("category_summary"),
            }

        doc_name = meta.get("source_file", "unknown")
        sections = result.get("sections", {})
        if not isinstance(sections, dict):
            sections = {}

        top_level_refs = result.get("references")
        if "references" not in sections and isinstance(top_level_refs, list):
            sections = dict(sections)
            sections["references"] = top_level_refs

        log.info("  Neo4j ← pushing: %s", doc_name)

        with self._driver.session(database=self._database) as session:

            # 1. Document node
            session.run("""
                MERGE (d:Document {name: $name})
                SET   d.source_file  = $source_file,
                      d.template_id  = $template_id,
                      d.template_ver = $template_ver,
                      d.total_pages  = $total_pages,
                      d.total_blocks = $total_blocks,
                      d.category = $category,
                      d.category_confidence = $category_confidence,
                      d.category_keywords = $category_keywords,
                      d.category_summary = $category_summary
            """,
                name         = doc_name,
                source_file  = _safe(meta.get("source_file")),
                template_id  = _safe(meta.get("template_id")),
                template_ver = _safe(meta.get("template_ver")),
                total_pages  = _safe(meta.get("total_pages")),
                total_blocks = _safe(meta.get("total_blocks")),
                category = _safe(meta.get("category")),
                category_confidence = _safe(meta.get("category_confidence")),
                category_keywords = [_safe(v) for v in (meta.get("category_keywords") or [])],
                category_summary = _safe(meta.get("category_summary")),
            )

            # 2. Sections
            for sec_name, sec_data in sections.items():
                if sec_name == "references":
                    continue
                self._push_section(session, doc_name, sec_name, sec_data)

            # 3. References
            refs = sections.get("references") or []
            if isinstance(refs, list):
                self._push_references(session, doc_name, refs)

        log.info("  Neo4j ✓ pushed: %s", doc_name)

    # ── Section ───────────────────────────────────────────────────────────────

    def _push_section(
        self,
        session: Session,
        doc_name: str,
        sec_name: str,
        sec_data: Any,
    ) -> None:

        session.run("""
            MERGE (s:Section {doc_name: $doc_name, name: $name})
            WITH s
            MATCH (d:Document {name: $doc_name})
            MERGE (d)-[:HAS_SECTION]->(s)
        """,
            doc_name = doc_name,
            name     = sec_name,
        )

        if sec_data is None:
            return

        # key_value → Field nodes
        if isinstance(sec_data, dict):
            for field_name, field_value in sec_data.items():
                if field_value is None:
                    continue
                session.run("""
                    MERGE (f:Field {doc_name: $doc_name, name: $name, section: $section})
                    SET   f.value = $value
                    WITH  f
                    MATCH (s:Section {doc_name: $doc_name, name: $section})
                    MERGE (s)-[:HAS_FIELD]->(f)
                """,
                    doc_name = doc_name,
                    section  = sec_name,
                    name     = field_name,
                    value    = _safe(field_value),
                )

        # list → could be heading_tree or entry_list
        elif isinstance(sec_data, list):
            # Detect heading_tree: list of dicts where at least one has "children"
            if sec_data and isinstance(sec_data[0], dict) and any(
                "children" in node for node in sec_data
            ):
                self._push_heading_tree(session, doc_name, sec_name, sec_data)
            else:
                # entry_list → Entry nodes
                for i, entry in enumerate(sec_data):
                    if not isinstance(entry, dict):
                        continue
                    props = {k: _safe(v) for k, v in entry.items() if v is not None}
                    props["doc_name"]     = doc_name
                    props["section_name"] = sec_name
                    props["_index"]       = i
                    entry_key             = f"{doc_name}|{sec_name}|{i}"
                    props["_key"]         = entry_key

                    session.run("""
                        MERGE (e:Entry {_key: $_key})
                        SET   e += $props
                        WITH  e
                        MATCH (s:Section {doc_name: $doc_name, name: $section})
                        MERGE (s)-[:HAS_ENTRY]->(e)
                    """,
                        _key     = entry_key,
                        props    = props,
                        doc_name = doc_name,
                        section  = sec_name,
                    )
        elif isinstance(sec_data, str):
            session.run("""
                MATCH (s:Section {doc_name: $doc_name, name: $name})
                SET   s.raw_text = $text
            """,
                doc_name = doc_name,
                name     = sec_name,
                text     = sec_data[:5000],
            )

    # ── Heading tree ──────────────────────────────────────────────────────────

    def _push_heading_tree(
        self,
        session: Session,
        doc_name: str,
        sec_name: str,
        nodes: list[dict],
        parent_key: str | None = None,
    ) -> None:
        for i, node in enumerate(nodes):
            heading_text       = ""
            heading_level_name = ""
            for k, v in node.items():
                if k != "children":
                    heading_text       = str(v)
                    heading_level_name = k
                    break

            h_key = f"{doc_name}|{sec_name}|{parent_key or 'root'}|{i}"

            session.run("""
                MERGE (h:Heading {_key: $_key})
                SET   h.text         = $text,
                      h.level_name   = $level_name,
                      h.doc_name     = $doc_name,
                      h.section_name = $section_name
                WITH  h
                MATCH (s:Section {doc_name: $doc_name, name: $section_name})
                MERGE (s)-[:HAS_HEADING]->(h)
            """,
                _key         = h_key,
                text         = heading_text,
                level_name   = heading_level_name,
                doc_name     = doc_name,
                section_name = sec_name,
            )

            if parent_key:
                session.run("""
                    MATCH (parent:Heading {_key: $parent_key})
                    MATCH (child:Heading  {_key: $child_key})
                    MERGE (parent)-[:HAS_CHILD]->(child)
                """,
                    parent_key = parent_key,
                    child_key  = h_key,
                )

            children = node.get("children", [])
            if children:
                self._push_heading_tree(session, doc_name, sec_name, children, h_key)

    # ── References ────────────────────────────────────────────────────────────

    def _push_references(
        self,
        session: Session,
        doc_name: str,
        refs: list[dict],
    ) -> None:
        for ref in refs:
            doc_id   = _safe(ref.get("document_id"))
            ref_name = _safe(ref.get("document_name"))

            if not doc_id and not ref_name:
                continue

            ref_key = f"{doc_name}|{doc_id or ref_name}"

            session.run("""
                MERGE (r:Reference {_key: $ref_key})
                SET   r.document_id   = $doc_id,
                      r.document_name = $ref_name,
                      r.doc_name      = $doc_name
                WITH  r
                MATCH (d:Document {name: $doc_name})
                MERGE (d)-[:REFERENCES]->(r)
            """,
                ref_key  = ref_key,
                doc_id   = doc_id,
                ref_name = ref_name,
                doc_name = doc_name,
            )

    # ── Similarity ────────────────────────────────────────────────────────────

    def push_similarity(self, pair_results: list) -> None:
        if not pair_results:
            return

        log.info("  Neo4j ← pushing %d similarity pair(s)", len(pair_results))

        with self._driver.session(database=self._database) as session:
            for pr in pair_results:
                src_doc     = pr.src_doc     if hasattr(pr, "src_doc")     else pr["src_doc"]
                tgt_doc     = pr.tgt_doc     if hasattr(pr, "tgt_doc")     else pr["tgt_doc"]
                overall     = pr.overall_sim if hasattr(pr, "overall_sim") else pr["overall_sim"]
                sec_results = pr.section_results if hasattr(pr, "section_results") else pr.get("section_results", [])

                session.run("""
                    MATCH (a:Document {name: $src})
                    MATCH (b:Document {name: $tgt})
                    MERGE (a)-[r:SIMILAR_TO {type: 'overall'}]->(b)
                    SET   r.score = $score
                """,
                    src   = src_doc,
                    tgt   = tgt_doc,
                    score = round(float(overall) * 100, 2),
                )

                for sr in sec_results:
                    sec_name = sr.section_name if hasattr(sr, "section_name") else sr["section_name"]
                    w_sim    = sr.weighted_sim  if hasattr(sr, "weighted_sim")  else sr.get("weighted_sim", 0)
                    sec_pct  = round(float(w_sim) * 100, 2)
                    if sec_pct <= 0:
                        continue
                    session.run("""
                        MATCH (a:Document {name: $src})
                        MATCH (b:Document {name: $tgt})
                        MERGE (a)-[r:SIMILAR_TO {type: 'section', section: $section}]->(b)
                        SET   r.score = $score
                    """,
                        src     = src_doc,
                        tgt     = tgt_doc,
                        section = sec_name,
                        score   = sec_pct,
                    )

        log.info("  Neo4j ✓ similarity pushed.")

    # ── Read helpers ──────────────────────────────────────────────────────────

    def get_similar_documents(self, doc_name: str, min_score: float = 70.0) -> list[dict]:
        with self._driver.session(database=self._database) as session:
            result = session.run("""
                MATCH (a:Document {name: $name})-[r:SIMILAR_TO {type: 'overall'}]->(b:Document)
                WHERE r.score >= $min_score
                RETURN b.name AS document, r.score AS similarity
                ORDER BY r.score DESC
            """, name=doc_name, min_score=min_score)
            return [dict(record) for record in result]

    def get_section_similarity(self, doc_a: str, doc_b: str) -> list[dict]:
        with self._driver.session(database=self._database) as session:
            result = session.run("""
                MATCH (a:Document {name: $doc_a})-[r:SIMILAR_TO]->(b:Document {name: $doc_b})
                RETURN r.type AS type, r.section AS section, r.score AS score
                ORDER BY r.score DESC
            """, doc_a=doc_a, doc_b=doc_b)
            return [dict(record) for record in result]

    def get_document_summary(self, doc_name: str) -> dict:
        with self._driver.session(database=self._database) as session:
            doc = session.run(
                "MATCH (d:Document {name: $name}) RETURN d", name=doc_name
            ).single()
            sections = session.run(
                "MATCH (:Document {name: $name})-[:HAS_SECTION]->(s) RETURN s.name AS name",
                name=doc_name,
            ).data()
            refs = session.run(
                "MATCH (:Document {name: $name})-[:REFERENCES]->(r) RETURN r.document_id AS id, r.document_name AS name",
                name=doc_name,
            ).data()
        return {
            "document":   dict(doc["d"]) if doc else {},
            "sections":   [r["name"] for r in sections],
            "references": refs,
        }
