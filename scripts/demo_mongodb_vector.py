#!/usr/bin/env python3
"""Demo: upsert a few chunks into MongoDB Atlas Vector Search and query them.

Requires atlas-local or Atlas (see docs/mongodb.md):

  docker compose up -d mongodb
  export MONGODB_URI='mongodb://citadel:citadel-dev-only@127.0.0.1:27017/?directConnection=true'
  export MONGODB_DB=citadel
  export CITADEL_GENERATION_ID=demo-generation
  python scripts/demo_mongodb_vector.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from uuid import uuid4

from kb.mongodb_adapter import CitadelMongoAdapter, IndexSchema, mongodb_scope


class _EmbeddingEngine:
    async def embed_text(self, values: list[str]) -> list[list[float]]:
        return [self._vector(value) for value in values]

    @staticmethod
    def _vector(value: str) -> list[float]:
        lowered = value.lower()
        if "alice" in lowered:
            return [1.0, 0.0, 0.0]
        if "bob" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def get_vector_size(self) -> int:
        return 3

    def get_batch_size(self) -> int:
        return 16


async def main() -> int:
    uri = (os.getenv("MONGODB_URI") or os.getenv("VECTOR_DB_URL") or "").strip()
    if not uri:
        print("Set MONGODB_URI first (see docs/mongodb.md).", file=sys.stderr)
        return 2
    generation = os.getenv("CITADEL_GENERATION_ID", "demo-generation").strip()
    dataset = os.getenv("CITADEL_DEMO_DATASET", "seat:demo").strip()
    logical = "DocumentChunk_text"
    adapter = CitadelMongoAdapter(
        url=uri,
        api_key="",
        embedding_engine=_EmbeddingEngine(),
        database_name=generation,
        mongo_db_name=os.getenv("MONGODB_DB", "citadel"),
        wait_for_index=True,
        index_ready_timeout_s=120.0,
    )
    docs = [
        IndexSchema(
            id=uuid4(),
            text="alice notes: MongoDB vector search provenance demo",
            document_id="doc-alice",
            document_name="alice.md",
            source_pipeline="demo",
            source_user="seat:demo",
            source_content_hash="sha256:alice",
            metadata={"source_uri": "demo://alice.md"},
        ),
        IndexSchema(
            id=uuid4(),
            text="bob notes: dataset isolation must hold across tenants",
            document_id="doc-bob",
            document_name="bob.md",
            source_pipeline="demo",
            source_user="seat:demo",
            source_content_hash="sha256:bob",
            metadata={"source_uri": "demo://bob.md"},
        ),
    ]

    with mongodb_scope(mode="write", generation_id=generation, dataset=dataset):
        await adapter.create_data_points(logical, docs)
        count = await adapter.count_data_points(logical)
    print(f"upserted {count} points into generation={generation!r} dataset={dataset!r}")

    with mongodb_scope(mode="read", generation_id=generation, dataset=dataset):
        hits = await adapter.search(
            logical,
            query_text="alice provenance",
            limit=5,
            include_payload=True,
        )
    for hit in hits:
        payload = hit.payload or {}
        print(
            f"score={hit.score:.4f} text={payload.get('text')!r} "
            f"document_id={payload.get('document_id')!r} "
            f"source_pipeline={payload.get('source_pipeline')!r} "
            f"source_uri={(payload.get('metadata') or {}).get('source_uri')!r}"
        )

    with mongodb_scope(mode="admin", generation_id=generation, dataset=dataset):
        await adapter.prune()
    print("pruned demo dataset scope")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
