from __future__ import annotations

import os
from uuid import uuid4

import pytest

from kb.mongodb_adapter import CitadelMongoAdapter, IndexSchema, mongodb_scope


class _EmbeddingEngine:
    async def embed_text(self, values: list[str]) -> list[list[float]]:
        return [self._vector(value) for value in values]

    @staticmethod
    def _vector(value: str) -> list[float]:
        return [1.0, 0.0, 0.0] if "alice" in value.lower() else [0.0, 1.0, 0.0]

    def get_vector_size(self) -> int:
        return 3

    def get_batch_size(self) -> int:
        return 16


def _live_uri() -> str | None:
    return (
        os.getenv("CITADEL_MONGODB_LIVE_URI")
        or os.getenv("MONGODB_URI")
        or ""
    ).strip() or None


@pytest.mark.live
@pytest.mark.asyncio
async def test_atlas_local_keeps_same_raw_id_isolated_by_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uri = _live_uri()
    if not uri:
        pytest.skip(
            "set CITADEL_MONGODB_LIVE_URI (or MONGODB_URI) to run atlas-local contract"
        )
    # Probe connectivity; skip cleanly when atlas-local is not up.
    try:
        from pymongo import AsyncMongoClient

        probe = AsyncMongoClient(uri, serverSelectionTimeoutMS=2000)
        await probe.admin.command("ping")
        await probe.close()
    except Exception as exc:  # noqa: BLE001 - skip when local Mongo is down
        pytest.skip(f"MongoDB atlas-local unavailable: {exc}")

    monkeypatch.delenv("CITADEL_GENERATION_ID", raising=False)
    generation = f"live-{uuid4()}"
    alice = "seat:alice"
    bob = "seat:bob"
    raw_id = uuid4()
    logical_collection = "DocumentChunk_text"
    adapter = CitadelMongoAdapter(
        url=uri,
        api_key="",
        embedding_engine=_EmbeddingEngine(),
        database_name=generation,
        mongo_db_name=os.getenv("MONGODB_DB", "citadel_live_test"),
        wait_for_index=True,
        index_ready_timeout_s=120.0,
    )
    with mongodb_scope(mode="write", generation_id=generation, dataset=alice):
        await adapter.create_data_points(
            logical_collection,
            [IndexSchema(id=raw_id, text="alice private marker")],
        )
    with mongodb_scope(mode="write", generation_id=generation, dataset=bob):
        await adapter.create_data_points(
            logical_collection,
            [IndexSchema(id=raw_id, text="bob private marker")],
        )

    with mongodb_scope(mode="read", generation_id=generation, dataset=alice):
        alice_count = await adapter.count_data_points(logical_collection)
        alice_rows = await adapter.retrieve(logical_collection, [str(raw_id)])
        alice_hits = await adapter.search(
            logical_collection,
            query_vector=[1.0, 0.0, 0.0],
            limit=5,
            include_payload=True,
        )
    with mongodb_scope(mode="read", generation_id=generation, dataset=bob):
        bob_count = await adapter.count_data_points(logical_collection)
        bob_rows = await adapter.retrieve(logical_collection, [str(raw_id)])
        bob_hits = await adapter.search(
            logical_collection,
            query_vector=[0.0, 1.0, 0.0],
            limit=5,
            include_payload=True,
        )

    assert alice_count == bob_count == 1
    assert alice_rows[0].payload["text"] == "alice private marker"
    assert bob_rows[0].payload["text"] == "bob private marker"
    assert [hit.payload["text"] for hit in alice_hits] == ["alice private marker"]
    assert [hit.payload["text"] for hit in bob_hits] == ["bob private marker"]

    with mongodb_scope(mode="write", generation_id=generation, dataset=alice):
        await adapter.delete_data_points(logical_collection, [raw_id])
    with mongodb_scope(mode="read", generation_id=generation, dataset=alice):
        assert await adapter.count_data_points(logical_collection) == 0
    with mongodb_scope(mode="read", generation_id=generation, dataset=bob):
        assert await adapter.count_data_points(logical_collection) == 1
    with mongodb_scope(mode="admin", generation_id=generation, dataset=bob):
        await adapter.prune()
