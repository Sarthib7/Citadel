from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from kb.mongodb_adapter import (
    CitadelMongoAdapter,
    CitadelMongoDatasetDatabaseHandler,
    MongoConfigurationError,
    MongoProviderError,
    MongoScopeError,
    mongodb_document_scope,
    mongodb_scope,
    register_mongodb_adapter,
)
from kb.qdrant_adapter import IndexSchema, physical_collection_name

GENERATION = "generation-test"
LOGICAL_COLLECTION = "DocumentChunk_text"
ALICE = "seat:alice"
BOB = "seat:bob"


class _EmbeddingEngine:
    async def embed_text(self, values: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in values]

    def get_vector_size(self) -> int:
        return 3

    def get_batch_size(self) -> int:
        return 16


class _FakeCursor:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def sort(self, *_args: object, **_kwargs: object) -> _FakeCursor:
        return self

    def limit(self, *_args: object, **_kwargs: object) -> _FakeCursor:
        return self

    def __aiter__(self) -> _FakeCursor:
        self._iter = iter(self._rows)
        return self

    async def __anext__(self) -> dict[str, object]:
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _FakeCollection:
    def __init__(self, name: str, parent: _FakeClient) -> None:
        self.name = name
        self.parent = parent
        self.documents: dict[str, dict[str, object]] = {}
        self.search_indexes: list[dict[str, object]] = []

    def _record(self, method: str, **kwargs: object) -> None:
        self.parent.calls.append((method, {"collection": self.name, **kwargs}))
        if method in self.parent.fail_on:
            raise RuntimeError(f"provider {method} failed")

    async def create_search_index(self, *, model: object) -> str:
        self._record("create_search_index", model=model)
        self.search_indexes.append(
            {"name": "citadel_vector_index", "queryable": True, "model": model}
        )
        return "citadel_vector_index"

    def list_search_indexes(self, name: str | None = None) -> _FakeCursor:
        self._record("list_search_indexes", name=name)
        rows = self.search_indexes
        if name is not None:
            rows = [row for row in rows if row.get("name") == name]
        return _FakeCursor([dict(row) for row in rows])

    async def bulk_write(self, operations: list[object], ordered: bool = False) -> None:
        self._record("bulk_write", operations=operations, ordered=ordered)
        for operation in operations:
            filt = getattr(operation, "_filter", None) or getattr(operation, "filter", {})
            doc_id = str(filt.get("_id"))
            update = getattr(operation, "_doc", None) or getattr(operation, "doc", {})
            payload = dict(update.get("$set") or update)
            self.documents[doc_id] = payload

    def find(self, query: dict[str, object] | None = None) -> _FakeCursor:
        self._record("find", query=query or {})
        rows = []
        for doc in self.documents.values():
            if _matches(doc, query or {}):
                rows.append(dict(doc))
        return _FakeCursor(rows)

    async def count_documents(self, query: dict[str, object]) -> int:
        self._record("count_documents", query=query)
        return sum(1 for doc in self.documents.values() if _matches(doc, query))

    async def delete_many(self, query: dict[str, object]) -> object:
        self._record("delete_many", query=query)
        to_delete = [key for key, doc in self.documents.items() if _matches(doc, query)]
        for key in to_delete:
            del self.documents[key]
        return SimpleNamespace(deleted_count=len(to_delete))

    async def update_one(self, query: dict[str, object], update: dict[str, object]) -> None:
        self._record("update_one", query=query, update=update)
        for doc in self.documents.values():
            if _matches(doc, query):
                doc.update(update.get("$set") or {})
                return

    def aggregate(self, pipeline: list[dict[str, object]]) -> _FakeCursor:
        self._record("aggregate", pipeline=pipeline)
        vector_stage = pipeline[0]["$vectorSearch"]
        filt = dict(vector_stage.get("filter") or {})
        limit = int(vector_stage.get("limit") or 15)
        rows = []
        for doc in self.documents.values():
            if not _matches_vector_filter(doc, filt):
                continue
            row = dict(doc)
            row["score"] = 0.9
            rows.append(row)
            if len(rows) >= limit:
                break
        return _FakeCursor(rows)


class _FakeDB:
    def __init__(self, parent: _FakeClient) -> None:
        self.parent = parent
        self.collections: dict[str, _FakeCollection] = {}

    async def list_collection_names(self) -> list[str]:
        self.parent.calls.append(("list_collection_names", {}))
        if "list_collection_names" in self.parent.fail_on:
            raise RuntimeError("provider list_collection_names failed")
        return sorted(self.collections)

    async def create_collection(self, name: str) -> None:
        self.parent.calls.append(("create_collection", {"name": name}))
        self.collections.setdefault(name, _FakeCollection(name, self.parent))

    def __getitem__(self, name: str) -> _FakeCollection:
        return self.collections.setdefault(name, _FakeCollection(name, self.parent))


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.fail_on: set[str] = set()
        self.db = _FakeDB(self)

    def kwargs_for(self, method: str) -> list[dict[str, object]]:
        return [kwargs for name, kwargs in self.calls if name == method]

    def __getitem__(self, _name: str) -> _FakeDB:
        return self.db

    async def close(self) -> None:
        self.calls.append(("close", {}))


def _matches(doc: dict[str, object], query: dict[str, object]) -> bool:
    if "$and" in query:
        return all(_matches(doc, part) for part in query["$and"])  # type: ignore[arg-type]
    for key, expected in query.items():
        actual = doc.get(key)
        if isinstance(expected, dict) and "$in" in expected:
            if actual not in expected["$in"] and not (
                isinstance(actual, list)
                and any(item in expected["$in"] for item in actual)
            ):
                return False
            continue
        if isinstance(expected, dict) and "$gt" in expected:
            if not (actual is not None and str(actual) > str(expected["$gt"])):
                return False
            continue
        if actual != expected:
            return False
    return True


def _matches_vector_filter(doc: dict[str, object], filt: dict[str, object]) -> bool:
    for key, expected in filt.items():
        actual = doc.get(key)
        if isinstance(expected, dict) and "$in" in expected:
            if key == "belongs_to_set":
                tags = actual if isinstance(actual, list) else []
                if not any(tag in expected["$in"] for tag in tags):
                    return False
            elif actual not in expected["$in"]:
                return False
            continue
        if actual != expected:
            return False
    return True


def _adapter(client: _FakeClient) -> CitadelMongoAdapter:
    return CitadelMongoAdapter(
        url="mongodb://127.0.0.1:27017/?directConnection=true",
        api_key="",
        embedding_engine=_EmbeddingEngine(),
        database_name=GENERATION,
        client_factory=lambda: client,
        mongo_db_name="citadel-test",
        wait_for_index=False,
    )


def _point(raw_id: UUID, *, text: str = "private text") -> IndexSchema:
    return IndexSchema(
        id=raw_id,
        text=text,
        document_id="document-17",
        document_name="design.md",
        chunk_index=4,
        source_chunk_id="source-chunk-4",
        importance_weight=0.75,
        metadata={
            "index_fields": ["text"],
            "source_uri": "github://org/repo/design.md",
            "revision": "commit-abc",
        },
        belongs_to_set=["github-central"],
        source_pipeline="github-sync",
        source_task="chunk",
        source_node_set="github-central",
        source_user=ALICE,
        source_content_hash="sha256:abc",
    )


@pytest.mark.asyncio
async def test_new_collection_creates_vector_search_index() -> None:
    client = _FakeClient()
    adapter = _adapter(client)

    with mongodb_scope(mode="write", generation_id=GENERATION, dataset=ALICE):
        await adapter.create_collection(LOGICAL_COLLECTION)

    assert client.kwargs_for("create_collection")
    assert client.kwargs_for("create_search_index")
    model = client.kwargs_for("create_search_index")[0]["model"]
    definition = model.document["definition"]
    paths = [field["path"] for field in definition["fields"]]
    assert paths == [
        "embedding",
        "citadel_generation_id",
        "citadel_dataset_scope",
        "document_id",
        "belongs_to_set",
    ]


def test_read_without_scope_fails_before_provider_request() -> None:
    client = _FakeClient()
    adapter = _adapter(client)

    with pytest.raises(MongoScopeError, match="scope"):
        adapter.scoped_collection(LOGICAL_COLLECTION, required_mode="read")

    assert client.calls == []


def test_conflicting_nested_scope_fails_closed() -> None:
    with mongodb_scope(mode="read", generation_id=GENERATION, dataset=ALICE):  # noqa: SIM117
        with pytest.raises(MongoScopeError, match="conflict"):
            with mongodb_scope(mode="read", generation_id=GENERATION, dataset=BOB):
                pass


@pytest.mark.asyncio
async def test_upsert_search_delete_and_dataset_isolation() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    raw_id = uuid4()

    with mongodb_scope(mode="write", generation_id=GENERATION, dataset=ALICE):
        await adapter.create_data_points(
            LOGICAL_COLLECTION, [_point(raw_id, text="alice private marker")]
        )
    with mongodb_scope(mode="write", generation_id=GENERATION, dataset=BOB):
        await adapter.create_data_points(
            LOGICAL_COLLECTION, [_point(raw_id, text="bob private marker")]
        )

    physical = physical_collection_name(GENERATION, ALICE, LOGICAL_COLLECTION)
    collection = client.db[physical]
    assert len(collection.documents) == 2

    with mongodb_scope(mode="read", generation_id=GENERATION, dataset=ALICE):
        alice_hits = await adapter.search(
            LOGICAL_COLLECTION, query_vector=[1.0, 0.0, 0.0], limit=5
        )
        alice_rows = await adapter.retrieve(LOGICAL_COLLECTION, [str(raw_id)])
    with mongodb_scope(mode="read", generation_id=GENERATION, dataset=BOB):
        bob_hits = await adapter.search(
            LOGICAL_COLLECTION, query_vector=[1.0, 0.0, 0.0], limit=5
        )

    assert [hit.payload["text"] for hit in alice_hits] == ["alice private marker"]
    assert alice_rows[0].payload["text"] == "alice private marker"
    assert alice_rows[0].payload["source_pipeline"] == "github-sync"
    assert [hit.payload["text"] for hit in bob_hits] == ["bob private marker"]

    with mongodb_scope(mode="write", generation_id=GENERATION, dataset=ALICE):
        await adapter.delete_data_points(LOGICAL_COLLECTION, [raw_id])
    with mongodb_scope(mode="read", generation_id=GENERATION, dataset=ALICE):
        assert await adapter.count_data_points(LOGICAL_COLLECTION) == 0
    with mongodb_scope(mode="read", generation_id=GENERATION, dataset=BOB):
        assert await adapter.count_data_points(LOGICAL_COLLECTION) == 1


@pytest.mark.asyncio
async def test_search_filters_lifecycle_documents_before_ranking() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    raw_id = uuid4()
    with mongodb_scope(mode="write", generation_id=GENERATION, dataset=ALICE):
        await adapter.create_data_points(LOGICAL_COLLECTION, [_point(raw_id)])

    with (
        mongodb_scope(mode="read", generation_id=GENERATION, dataset=ALICE),
        mongodb_document_scope(["document-17"]),
    ):
        await adapter.search(LOGICAL_COLLECTION, query_vector=[1.0, 0.0, 0.0])

    pipeline = client.kwargs_for("aggregate")[-1]["pipeline"]
    filt = pipeline[0]["$vectorSearch"]["filter"]
    assert filt["document_id"] == {"$in": ["document-17"]}

    with (
        mongodb_scope(mode="read", generation_id=GENERATION, dataset=ALICE),
        mongodb_document_scope([]),
    ):
        assert (
            await adapter.search(LOGICAL_COLLECTION, query_vector=[1.0, 0.0, 0.0])
            == []
        )


@pytest.mark.asyncio
async def test_empty_document_scope_still_reports_a_dead_provider() -> None:
    client = _FakeClient()
    client.fail_on.add("list_collection_names")
    adapter = _adapter(client)

    with (
        mongodb_scope(mode="read", generation_id=GENERATION, dataset=ALICE),
        mongodb_document_scope([]),
        pytest.raises(MongoProviderError, match="collection check failed"),
    ):
        await adapter.search(LOGICAL_COLLECTION, query_vector=[1.0, 0.0, 0.0])


def test_registration_requires_ebac_handler_uri_and_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "true")
    monkeypatch.setenv("VECTOR_DATASET_DATABASE_HANDLER", "mongodb")
    monkeypatch.setenv("MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true")
    monkeypatch.setenv("MONGODB_DB", "citadel")
    monkeypatch.delenv("CITADEL_GENERATION_ID", raising=False)

    with pytest.raises(MongoScopeError, match="generation"):
        register_mongodb_adapter()


def test_registration_installs_citadel_adapter_and_dataset_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cognee.infrastructure.databases.dataset_database_handler as handler_module
    import cognee.infrastructure.databases.vector as vector_module

    import kb.mongodb_adapter as adapter_module

    registered: list[tuple[str, object]] = []
    registered_handlers: list[tuple[str, object, str]] = []
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "true")
    monkeypatch.setenv("VECTOR_DATASET_DATABASE_HANDLER", "mongodb")
    monkeypatch.setenv("CITADEL_GENERATION_ID", GENERATION)
    monkeypatch.setenv("MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true")
    monkeypatch.setenv("MONGODB_DB", "citadel")
    monkeypatch.setattr(adapter_module, "version", lambda _: "4.20.1")
    monkeypatch.setattr(
        vector_module,
        "use_vector_adapter",
        lambda name, adapter: registered.append((name, adapter)),
    )
    monkeypatch.setattr(
        handler_module,
        "use_dataset_database_handler",
        lambda name, handler, provider: registered_handlers.append(
            (name, handler, provider)
        ),
    )

    register_mongodb_adapter()

    assert registered == [("mongodb", CitadelMongoAdapter)]
    assert registered_handlers == [
        ("mongodb", CitadelMongoDatasetDatabaseHandler, "mongodb")
    ]


@pytest.mark.asyncio
async def test_dataset_handler_binds_mongodb_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kb.mongodb_adapter as adapter_module

    dataset_id = uuid4()
    monkeypatch.setenv("MONGODB_URI", "mongodb://mongo:27017/?directConnection=true")
    monkeypatch.setattr(
        adapter_module,
        "get_vectordb_config",
        lambda: SimpleNamespace(
            vector_db_provider="mongodb",
            vector_db_url="",
            vector_db_key="",
        ),
    )

    created = await CitadelMongoDatasetDatabaseHandler.create_dataset(dataset_id, None)

    assert created["vector_database_provider"] == "mongodb"
    assert created["vector_database_url"].startswith("mongodb://")
    assert created["vector_database_name"] == str(dataset_id)
    assert created["vector_dataset_database_handler"] == "mongodb"


@pytest.mark.asyncio
async def test_dataset_handler_rejects_wrong_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kb.mongodb_adapter as adapter_module

    monkeypatch.setattr(
        adapter_module,
        "get_vectordb_config",
        lambda: SimpleNamespace(vector_db_provider="qdrant"),
    )
    with pytest.raises(MongoConfigurationError, match="VECTOR_DB_PROVIDER"):
        await CitadelMongoDatasetDatabaseHandler.create_dataset(uuid4(), None)
