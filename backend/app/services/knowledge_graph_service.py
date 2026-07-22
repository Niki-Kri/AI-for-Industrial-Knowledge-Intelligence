"""
Knowledge Graph service — builds and queries a Neo4j graph of industrial
entities (equipment, parameters, regulations, people, dates, locations,
organizations) extracted from ingested document chunks.

Pipeline: ingested chunk JSON (see app/services/ingestion_service.py) ->
EntityExtractionService pulls structured entities/relationships out of each
chunk's text via the local LLM -> this service upserts them into Neo4j as a
connected graph, linked back to their source Document/Chunk for citation.

Kept separate from the embedding/vector-store service (app/services/
embedding_service.py) — the graph and the vector index are two independent
representations of the same source chunks, built and queried separately.

IDEMPOTENCY
-----------
Each Chunk node is marked `processed: true` once its entities have been
extracted and written. Re-running build_from_directory() only processes
chunks that aren't marked yet, so ingesting new documents and re-running
build never re-extracts (and re-calls the LLM for) chunks already in the
graph.

GRAPH SCHEMA
------------
(:Document {doc_id, source_file, doc_type})
(:Chunk {chunk_id, doc_id, text, page_number, processed})-[:PART_OF]->(:Document)
(:Entity {key, name, type})-[:MENTIONED_IN]->(:Chunk)
(:Entity)-[:RELATES_TO {relation, source_chunk_id}]->(:Entity)

`Entity.key` is `"<TYPE>::<lowercased name>"`, used as the single-property
uniqueness constraint key (Neo4j Community Edition only supports
single-property uniqueness constraints, not composite ones) — `name`/`type`
remain as separate readable properties, set once on first creation so
entities keep their first-seen canonical casing.
"""

import json
from pathlib import Path
from typing import Optional

from neo4j import GraphDatabase

from app.models.knowledge_graph_schemas import (
    BuildGraphResponse,
    EntityDetailResponse,
    ExtractedEntities,
    GraphSearchResultItem,
    GraphStatsResponse,
    NeighborRelationship,
    SourceDocumentRef,
)
from app.services.entity_extraction_service import EntityExtractionError, EntityExtractionService

SNIPPET_MAX_CHARS = 400


def _entity_key(name: str, etype: str) -> str:
    return f"{etype}::{name.strip().lower()}"


class KnowledgeGraphService:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self._ensure_constraints()

    def close(self) -> None:
        self.driver.close()

    # -- Schema setup ----------------------------------------------------
    def _ensure_constraints(self) -> None:
        with self.driver.session() as session:
            session.run("CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE")
            session.run("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE")
            session.run("CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE")

    # -- Building ----------------------------------------------------------
    def _is_chunk_processed(self, session, chunk_id: str) -> bool:
        record = session.run(
            "MATCH (c:Chunk {chunk_id: $chunk_id}) RETURN c.processed AS processed", chunk_id=chunk_id
        ).single()
        return bool(record and record["processed"])

    def _upsert_document_and_chunk(self, session, chunk: dict) -> None:
        session.run(
            """
            MERGE (d:Document {doc_id: $doc_id})
            SET d.source_file = $source_file, d.doc_type = $doc_type
            MERGE (c:Chunk {chunk_id: $chunk_id})
            SET c.doc_id = $doc_id, c.text = $text, c.page_number = $page_number
            MERGE (c)-[:PART_OF]->(d)
            """,
            doc_id=chunk["doc_id"],
            source_file=chunk["source_file"],
            doc_type=chunk["doc_type"],
            chunk_id=chunk["chunk_id"],
            text=chunk["text"][:SNIPPET_MAX_CHARS],
            page_number=chunk.get("page_number"),
        )

    def _mark_chunk_processed(self, session, chunk_id: str) -> None:
        session.run("MATCH (c:Chunk {chunk_id: $chunk_id}) SET c.processed = true", chunk_id=chunk_id)

    def _upsert_extraction(self, session, chunk_id: str, extracted: ExtractedEntities) -> tuple:
        name_type_by_lower = {e.name.lower(): e.type for e in extracted.entities}

        entities_written = 0
        for entity in extracted.entities:
            session.run(
                """
                MERGE (e:Entity {key: $key})
                ON CREATE SET e.name = $name, e.type = $type
                WITH e
                MATCH (c:Chunk {chunk_id: $chunk_id})
                MERGE (e)-[:MENTIONED_IN]->(c)
                """,
                key=_entity_key(entity.name, entity.type),
                name=entity.name,
                type=entity.type,
                chunk_id=chunk_id,
            )
            entities_written += 1

        relationships_written = 0
        for rel in extracted.relationships:
            source_type = name_type_by_lower.get(rel.source.lower())
            target_type = name_type_by_lower.get(rel.target.lower())
            if not source_type or not target_type:
                continue  # defensive — should already be guaranteed by extraction service
            session.run(
                """
                MATCH (s:Entity {key: $source_key})
                MATCH (t:Entity {key: $target_key})
                MERGE (s)-[r:RELATES_TO {relation: $relation}]->(t)
                SET r.source_chunk_id = $chunk_id
                """,
                source_key=_entity_key(rel.source, source_type),
                target_key=_entity_key(rel.target, target_type),
                relation=rel.relation,
                chunk_id=chunk_id,
            )
            relationships_written += 1

        return entities_written, relationships_written

    def build_from_directory(
        self, ingested_chunks_dir: Path, extraction_service: EntityExtractionService
    ) -> BuildGraphResponse:
        if not ingested_chunks_dir.exists():
            raise FileNotFoundError(f"Directory not found: {ingested_chunks_dir}")

        chunks_processed = 0
        chunks_skipped = 0
        total_entities = 0
        total_relationships = 0

        for doc_type_dir in sorted(ingested_chunks_dir.iterdir()):
            if not doc_type_dir.is_dir():
                continue
            for chunk_file in sorted(doc_type_dir.glob("*.json")):
                with open(chunk_file, encoding="utf-8") as f:
                    chunks = json.load(f)

                for chunk in chunks:
                    with self.driver.session() as session:
                        if self._is_chunk_processed(session, chunk["chunk_id"]):
                            chunks_skipped += 1
                            continue
                        self._upsert_document_and_chunk(session, chunk)

                    try:
                        extracted = extraction_service.extract(chunk["text"])
                    except EntityExtractionError:
                        # Document/Chunk nodes are already written above, so
                        # this chunk isn't marked processed and a future
                        # re-run will retry extraction rather than the whole
                        # build aborting on one persistent LLM failure.
                        continue

                    with self.driver.session() as session:
                        e_count, r_count = self._upsert_extraction(session, chunk["chunk_id"], extracted)
                        self._mark_chunk_processed(session, chunk["chunk_id"])

                    total_entities += e_count
                    total_relationships += r_count
                    chunks_processed += 1

        return BuildGraphResponse(
            chunks_processed=chunks_processed,
            chunks_skipped=chunks_skipped,
            entities_upserted=total_entities,
            relationships_upserted=total_relationships,
        )

    # -- Querying ------------------------------------------------------
    def search_entities(self, query: str, entity_type: Optional[str], limit: int) -> list:
        cypher = """
            MATCH (e:Entity)
            WHERE toLower(e.name) CONTAINS toLower($search_term)
            AND ($entity_type IS NULL OR e.type = $entity_type)
            OPTIONAL MATCH (e)-[:MENTIONED_IN]->(c:Chunk)
            RETURN e.name AS name, e.type AS type, count(c) AS mention_count
            ORDER BY mention_count DESC
            LIMIT $limit
        """
        with self.driver.session() as session:
            results = session.run(cypher, search_term=query, entity_type=entity_type, limit=limit)
            return [
                GraphSearchResultItem(name=r["name"], type=r["type"], mention_count=r["mention_count"])
                for r in results
            ]   
        
       

    def get_entity_detail(self, name: str) -> Optional[EntityDetailResponse]:
        with self.driver.session() as session:
            entity_row = session.run(
                "MATCH (e:Entity {name: $name}) RETURN e.name AS name, e.type AS type LIMIT 1", name=name
            ).single()
            if not entity_row:
                return None

            outgoing = session.run(
                """
                MATCH (e:Entity {name: $name})-[r:RELATES_TO]->(other:Entity)
                RETURN r.relation AS relation, other.name AS other_name, other.type AS other_type
                """,
                name=name,
            )
            incoming = session.run(
                """
                MATCH (other:Entity)-[r:RELATES_TO]->(e:Entity {name: $name})
                RETURN r.relation AS relation, other.name AS other_name, other.type AS other_type
                """,
                name=name,
            )

            relationships = [
                NeighborRelationship(
                    relation=r["relation"], direction="outgoing", other_entity=r["other_name"], other_entity_type=r["other_type"]
                )
                for r in outgoing
            ] + [
                NeighborRelationship(
                    relation=r["relation"], direction="incoming", other_entity=r["other_name"], other_entity_type=r["other_type"]
                )
                for r in incoming
            ]

            source_rows = session.run(
                """
                MATCH (e:Entity {name: $name})-[:MENTIONED_IN]->(c:Chunk)-[:PART_OF]->(d:Document)
                RETURN d.doc_id AS doc_id, d.source_file AS source_file, d.doc_type AS doc_type,
                       c.chunk_id AS chunk_id, c.page_number AS page_number, c.text AS text
                LIMIT 20
                """,
                name=name,
            )
            source_documents = [
                SourceDocumentRef(
                    doc_id=r["doc_id"],
                    source_file=r["source_file"],
                    doc_type=r["doc_type"],
                    chunk_id=r["chunk_id"],
                    page_number=r["page_number"],
                    snippet=r["text"],
                )
                for r in source_rows
            ]

            return EntityDetailResponse(
                name=entity_row["name"],
                type=entity_row["type"],
                relationships=relationships,
                source_documents=source_documents,
            )

    def stats(self) -> GraphStatsResponse:
        with self.driver.session() as session:
            entity_count = session.run("MATCH (e:Entity) RETURN count(e) AS c").single()["c"]
            rel_count = session.run("MATCH ()-[r:RELATES_TO]->() RETURN count(r) AS c").single()["c"]
            doc_count = session.run("MATCH (d:Document) RETURN count(d) AS c").single()["c"]
            chunk_count = session.run("MATCH (c:Chunk) RETURN count(c) AS c").single()["c"]
            by_type_rows = session.run("MATCH (e:Entity) RETURN e.type AS type, count(e) AS c")
            entities_by_type = {r["type"]: r["c"] for r in by_type_rows}

        return GraphStatsResponse(
            total_entities=entity_count,
            total_relationships=rel_count,
            total_documents=doc_count,
            total_chunks=chunk_count,
            entities_by_type=entities_by_type,
        )


_service_instance: Optional[KnowledgeGraphService] = None


def get_knowledge_graph_service() -> KnowledgeGraphService:
    """Return a process-wide singleton KnowledgeGraphService, opening the
    Neo4j driver connection pool only on first call. FastAPI route handlers
    depend on this via Depends(get_knowledge_graph_service) (see
    app/routers/knowledge_graph.py). Not an @lru_cache like the other
    services, since the Neo4j driver needs an explicit close() on shutdown
    (see close_knowledge_graph_service(), called from app/main.py)."""
    global _service_instance
    if _service_instance is None:
        from app.core.config import get_settings

        settings = get_settings()
        _service_instance = KnowledgeGraphService(
            uri=settings.neo4j_uri, user=settings.neo4j_user, password=settings.neo4j_password
        )
    return _service_instance


def close_knowledge_graph_service() -> None:
    """Closes the singleton's Neo4j driver connection pool, if it was ever
    created during this process's lifetime. Call from the app's shutdown
    event so connections aren't left dangling."""
    global _service_instance
    if _service_instance is not None:
        _service_instance.close()
        _service_instance = None