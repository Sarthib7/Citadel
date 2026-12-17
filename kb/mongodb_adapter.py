"""Citadel MongoDB Atlas Vector Search adapter for Cognee.

Registered the same way as ``kb.qdrant_adapter``: ``use_vector_adapter`` plus a
dataset handler against Cognee's private maps (ADR-0021). Default remains
Qdrant; set ``VECTOR_DB_PROVIDER=mongodb`` (and ``MONGODB_URI`` / ``MONGODB_DB``)
to select this backend.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import os
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any, Literal
from uuid import UUID

from cognee.infrastructure.databases.dataset_database_handler import (
    DatasetDatabaseHandlerInterface,
)
from cognee.infrastructure.databases.exceptions import MissingQueryParameterError
from cognee.infrastructure.databases.vector import VectorDBInterface, get_vectordb_config
from cognee.infrastructure.databases.vector.create_vector_engine import create_vector_engine
from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import EmbeddingEngine
from cognee.infrastructure.databases.vector.models.ScoredResult import ScoredResult
from cognee.infrastructure.engine import DataPoint
from cognee.infrastructure.engine.utils import parse_id
from cognee.modules.users.models import DatasetDatabase, User
from pymongo import AsyncMongoClient
from pymongo.operations import SearchIndexModel, UpdateOne

from kb.qdrant_adapter import (
    IndexSchema,
    _hash,
    _node_set_names,
    _serialize,
    physical_collection_name,
    stored_point_id,
)

# Exact pin mirrored in requirements.txt / pyproject [server].
PYMONGO_VERSION = "4.20.1"

_SCOPE_DATASET_FIELD = "citadel_dataset_scope"
_GENERATION_FIELD = "citadel_generation_id"
_LOGICAL_COLLECTION_FIELD = "citadel_logical_collection"
_EMBEDDING_FIELD = "embedding"
_VECTOR_INDEX_NAME = "citadel_vector_index"
_DEFAULT_MONGO_DB = "citadel"


class MongoScopeError(RuntimeError):
    pass


class MongoConfigurationError(RuntimeError):
    pass


class MongoProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class MongoOperationScope:
    mode: Literal["read", "write", "admin"]
    generation_id: str
    dataset: str


_MONGO_SCOPE: contextvars.ContextVar[MongoOperationScope | None] = contextvars.ContextVar(
    "citadel_mongo_scope", default=None
)
_MONGO_DOCUMENT_IDS: contextvars.ContextVar[frozenset[str] | None] = contextvars.ContextVar(
    "citadel_mongo_document_ids", default=None
)


def _required_text(value: str, field_name: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise MongoScopeError(f"MongoDB {field_name} must not be empty")
    return normalized


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


@contextlib.contextmanager
def mongodb_scope(
    *,
    mode: Literal["read", "write", "admin"],
    generation_id: str,
    dataset: str,
) -> Iterator[MongoOperationScope]:
    if mode not in {"read", "write", "admin"}:
        raise MongoScopeError(f"unsupported MongoDB scope mode: {mode}")
    requested = MongoOperationScope(
        mode=mode,
        generation_id=_required_text(generation_id, "generation scope"),
        dataset=_required_text(dataset, "dataset scope"),
    )
    current = _MONGO_SCOPE.get()
    if current is not None and current != requested:
        raise MongoScopeError(
            "MongoDB scope conflict: nested operation changed mode, generation, or dataset"
        )
    token = _MONGO_SCOPE.set(requested)
    try:
        yield requested
    finally:
        _MONGO_SCOPE.reset(token)


@contextlib.contextmanager
def mongodb_document_scope(document_ids: Sequence[str]) -> Iterator[frozenset[str]]:
    """Limit chunk search before ranking to lifecycle-authorized document ids."""
    allowed = frozenset(str(document_id) for document_id in document_ids)
    token = _MONGO_DOCUMENT_IDS.set(allowed)
    try:
        yield allowed
    finally:
        _MONGO_DOCUMENT_IDS.reset(token)


def resolve_mongodb_uri(*, url: str | None = None) -> str:
    """Prefer MONGODB_URI; fall back to VECTOR_DB_URL / constructor url."""
    for candidate in (
        os.getenv("MONGODB_URI", ""),
        url or "",
        os.getenv("VECTOR_DB_URL", ""),
    ):
        normalized = str(candidate).strip()
        if normalized:
            return normalized
    raise MongoConfigurationError(
        "MONGODB_URI (or VECTOR_DB_URL) must be set for VECTOR_DB_PROVIDER=mongodb"
    )


def resolve_mongodb_db_name() -> str:
    return _required_text(
        os.getenv("MONGODB_DB", _DEFAULT_MONGO_DB) or _DEFAULT_MONGO_DB,
        "MONGODB_DB",
    )


class CitadelMongoDatasetDatabaseHandler(DatasetDatabaseHandlerInterface):
    @classmethod
    async def create_dataset(cls, dataset_id: UUID | None, user: User | None) -> dict[str, Any]:
        del user
        if dataset_id is None:
            raise MongoConfigurationError("MongoDB dataset creation requires a dataset ID")
        vector_config = get_vectordb_config()
        if vector_config.vector_db_provider != "mongodb":
            raise MongoConfigurationError(
                "Citadel MongoDB dataset handler requires VECTOR_DB_PROVIDER=mongodb"
            )
        uri = resolve_mongodb_uri(url=vector_config.vector_db_url)
        return {
            "vector_database_provider": "mongodb",
            "vector_database_url": uri,
            # Auth lives in the URI; keep a non-secret placeholder for Cognee's
            # DatasetDatabase columns that expect a key field.
            "vector_database_key": vector_config.vector_db_key or "mongodb",
            "vector_database_name": str(dataset_id),
            "vector_dataset_database_handler": "mongodb",
        }

    @classmethod
    async def resolve_dataset_connection_info(
        cls,
        dataset_database: DatasetDatabase,
    ) -> DatasetDatabase:
        """Bind restored dataset rows to this process's MongoDB endpoint."""
        vector_config = get_vectordb_config()
        if vector_config.vector_db_provider != "mongodb":
            raise MongoConfigurationError(
                "Citadel MongoDB dataset handler requires VECTOR_DB_PROVIDER=mongodb"
            )
        dataset_database.vector_database_url = resolve_mongodb_uri(
            url=vector_config.vector_db_url
        )
        dataset_database.vector_database_key = vector_config.vector_db_key or "mongodb"
        return dataset_database

    @classmethod
    async def delete_dataset(cls, dataset_database: DatasetDatabase) -> None:
        dataset_database = await cls.resolve_dataset_connection_info(dataset_database)
        vector_engine = create_vector_engine(
            vector_db_provider=dataset_database.vector_database_provider,
            vector_db_url=dataset_database.vector_database_url,
            vector_db_key=dataset_database.vector_database_key,
            vector_db_name=dataset_database.vector_database_name,
        )
        await vector_engine.prune()


class CitadelMongoAdapter(VectorDBInterface):
    name = "CitadelMongo"

    def __init__(
        self,
        url: str,
        api_key: str,
        embedding_engine: EmbeddingEngine,
        database_name: str = "cognee_db",
        timeout: int = 120,
        client_factory: Callable[[], Any] | None = None,
        mongo_db_name: str | None = None,
        wait_for_index: bool = True,
        index_ready_timeout_s: float = 60.0,
    ) -> None:
        del api_key  # credentials belong in the MongoDB URI
        self.url = resolve_mongodb_uri(url=url)
        self.embedding_engine = embedding_engine
        self.mongo_db_name = (
            _required_text(mongo_db_name, "MONGODB_DB")
            if mongo_db_name
            else resolve_mongodb_db_name()
        )
        configured_generation = os.getenv("CITADEL_GENERATION_ID", "").strip()
        database_scope = str(database_name or "").strip()
        self.bound_dataset = database_scope or None if configured_generation else None
        self.generation_id = _required_text(
            configured_generation or database_name,
            "generation scope",
        )
        self.timeout = int(timeout)
        self._client_factory = client_factory
        self._collection_locks: dict[str, asyncio.Lock] = {}
        self.wait_for_index = wait_for_index
        self.index_ready_timeout_s = float(index_ready_timeout_s)

    def get_mongo_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory()
        return AsyncMongoClient(self.url, serverSelectionTimeoutMS=self.timeout * 1000)

    async def _close_client(self, client: Any) -> None:
        close = getattr(client, "close", None)
        if close is None:
            return
        result = close()
        if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
            await result

    def _db(self, client: Any) -> Any:
        return client[self.mongo_db_name]

    def _scope(self, required_modes: set[str]) -> MongoOperationScope:
        scope = _MONGO_SCOPE.get()
        if scope is None:
            if self.bound_dataset is None:
                raise MongoScopeError("MongoDB operation requires an explicit Citadel scope")
            mode = next(
                candidate
                for candidate in ("read", "write", "admin")
                if candidate in required_modes
            )
            return MongoOperationScope(
                mode=mode,
                generation_id=self.generation_id,
                dataset=self.bound_dataset,
            )
        if scope.mode not in required_modes:
            expected = ", ".join(sorted(required_modes))
            raise MongoScopeError(
                f"MongoDB scope mode {scope.mode!r} cannot perform operation requiring {expected}"
            )
        if scope.generation_id != self.generation_id:
            raise MongoScopeError(
                "MongoDB scope conflict: operation generation does not match adapter generation"
            )
        if self.bound_dataset is not None and scope.dataset != self.bound_dataset:
            raise MongoScopeError(
                "MongoDB scope conflict: operation dataset does not match adapter dataset"
            )
        return scope

    def current_dataset(self, *, required_mode: str) -> str:
        return self._scope({required_mode}).dataset

    def scoped_collection(self, logical_collection: str, *, required_mode: str) -> str:
        scope = self._scope({required_mode})
        return physical_collection_name(
            self.generation_id,
            scope.dataset,
            logical_collection,
        )

    def stored_id(self, raw_id: str | UUID, *, dataset: str) -> UUID:
        return stored_point_id(self.generation_id, dataset, raw_id)

    def _collection_lock(self, collection_name: str) -> asyncio.Lock:
        lock = self._collection_locks.get(collection_name)
        if lock is None:
            lock = asyncio.Lock()
            self._collection_locks[collection_name] = lock
        return lock

    def _scope_filter(
        self,
        dataset: str,
        *,
        node_names: Sequence[str] | None = None,
        node_name_filter_operator: str = "OR",
        point_ids: Sequence[str | UUID] | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        conditions: list[dict[str, Any]] = [
            {_GENERATION_FIELD: self.generation_id},
            {_SCOPE_DATASET_FIELD: dataset},
        ]
        if point_ids:
            conditions.append({"_id": {"$in": [str(point_id) for point_id in point_ids]}})
        if document_ids:
            conditions.append({"document_id": {"$in": list(document_ids)}})
        if node_names:
            names = [str(name) for name in node_names if str(name).strip()]
            if node_name_filter_operator == "AND":
                for name in names:
                    conditions.append({"belongs_to_set": name})
            elif names:
                conditions.append({"belongs_to_set": {"$in": names}})
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def _vector_search_filter(
        self,
        dataset: str,
        *,
        node_names: Sequence[str] | None = None,
        node_name_filter_operator: str = "OR",
        document_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Atlas ``$vectorSearch`` pre-filter (equality / ``$in`` only)."""
        filt: dict[str, Any] = {
            _GENERATION_FIELD: self.generation_id,
            _SCOPE_DATASET_FIELD: dataset,
        }
        if document_ids:
            filt["document_id"] = {"$in": list(document_ids)}
        if node_names:
            names = [str(name) for name in node_names if str(name).strip()]
            if node_name_filter_operator == "AND":
                # Atlas filter cannot AND the same path easily; fall back to $in
                # and post-filter in Python when AND is requested.
                filt["belongs_to_set"] = {"$in": names}
            elif names:
                filt["belongs_to_set"] = {"$in": names}
        return filt

    def _vector_index_definition(self) -> dict[str, Any]:
        return {
            "fields": [
                {
                    "type": "vector",
                    "path": _EMBEDDING_FIELD,
                    "numDimensions": int(self.embedding_engine.get_vector_size()),
                    "similarity": "cosine",
                },
                {"type": "filter", "path": _GENERATION_FIELD},
                {"type": "filter", "path": _SCOPE_DATASET_FIELD},
                {"type": "filter", "path": "document_id"},
                {"type": "filter", "path": "belongs_to_set"},
            ]
        }

    async def _collection_exists(self, collection_name: str) -> bool:
        client = self.get_mongo_client()
        try:
            names = await self._db(client).list_collection_names()
            return collection_name in set(names)
        except Exception as exc:
            raise MongoProviderError("MongoDB collection check failed") from exc
        finally:
            await self._close_client(client)

    async def _wait_index_queryable(self, collection: Any) -> None:
        if not self.wait_for_index:
            return
        deadline = time.monotonic() + self.index_ready_timeout_s
        while True:
            indexes = [
                index
                async for index in collection.list_search_indexes(_VECTOR_INDEX_NAME)
            ]
            if indexes and indexes[0].get("queryable") is True:
                return
            if time.monotonic() >= deadline:
                raise MongoProviderError(
                    f"MongoDB vector search index {_VECTOR_INDEX_NAME!r} not queryable "
                    f"within {self.index_ready_timeout_s}s"
                )
            await asyncio.sleep(1.0)

    async def _ensure_collection(self, collection_name: str) -> None:
        async with self._collection_lock(collection_name):
            client = self.get_mongo_client()
            try:
                db = self._db(client)
                existing = set(await db.list_collection_names())
                if collection_name not in existing:
                    await db.create_collection(collection_name)
                collection = db[collection_name]
                indexes = [
                    index async for index in collection.list_search_indexes()
                ]
                names = {str(index.get("name", "")) for index in indexes}
                if _VECTOR_INDEX_NAME not in names:
                    model = SearchIndexModel(
                        definition=self._vector_index_definition(),
                        name=_VECTOR_INDEX_NAME,
                        type="vectorSearch",
                    )
                    await collection.create_search_index(model=model)
                await self._wait_index_queryable(collection)
            except MongoProviderError:
                raise
            except Exception as exc:
                raise MongoProviderError("MongoDB collection creation failed") from exc
            finally:
                await self._close_client(client)

    async def has_collection(self, collection_name: str) -> bool:
        scope = self._scope({"read", "write", "admin"})
        physical = physical_collection_name(
            self.generation_id,
            scope.dataset,
            collection_name,
        )
        return await self._collection_exists(physical)

    async def create_collection(self, collection_name: str, payload_schema: Any = None) -> None:
        del payload_schema
        scope = self._scope({"write"})
        await self._ensure_collection(
            physical_collection_name(self.generation_id, scope.dataset, collection_name)
        )

    async def embed_data(self, data: list[str]) -> list[list[float]]:
        return await self.embedding_engine.embed_text(data)

    def _payload(
        self,
        data_point: DataPoint,
        *,
        logical_collection: str,
        dataset: str,
    ) -> dict[str, Any]:
        payload = _serialize(data_point.model_dump())
        payload.pop("id", None)
        payload["belongs_to_set"] = _node_set_names(payload.get("belongs_to_set"))
        payload[_GENERATION_FIELD] = self.generation_id
        payload[_SCOPE_DATASET_FIELD] = dataset
        payload[_LOGICAL_COLLECTION_FIELD] = logical_collection
        payload["citadel_original_id"] = str(data_point.id)
        return payload

    @staticmethod
    def _merge_belongs_to_set(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
        existing_names = _node_set_names(existing.get("belongs_to_set"))
        incoming_names = _node_set_names(incoming.get("belongs_to_set"))
        return {
            **incoming,
            "belongs_to_set": list(dict.fromkeys(existing_names + incoming_names)),
        }

    async def _upsert_collection(
        self,
        collection_name: str,
        points: list[tuple[str, dict[str, Any], list[float]]],
    ) -> None:
        if not points:
            return
        async with self._collection_lock(collection_name):
            client = self.get_mongo_client()
            try:
                collection = self._db(client)[collection_name]
                ids = [point_id for point_id, _, _ in points]
                existing: dict[str, dict[str, Any]] = {}
                async for row in collection.find({"_id": {"$in": ids}}):
                    existing[str(row["_id"])] = dict(row)
                operations = []
                for point_id, payload, vector in points:
                    prior = existing.get(point_id, {})
                    merged = self._merge_belongs_to_set(prior, payload)
                    document = {
                        **merged,
                        "_id": point_id,
                        _EMBEDDING_FIELD: [float(value) for value in vector],
                    }
                    operations.append(
                        UpdateOne({"_id": point_id}, {"$set": document}, upsert=True)
                    )
                if operations:
                    await collection.bulk_write(operations, ordered=False)
            except Exception as exc:
                raise MongoProviderError("MongoDB point upsert failed") from exc
            finally:
                await self._close_client(client)

    async def create_data_points(
        self,
        collection_name: str,
        data_points: list[DataPoint],
    ) -> None:
        scope = self._scope({"write"})
        if not data_points:
            return
        await self.create_collection(collection_name)
        vectors = await self.embed_data(
            [DataPoint.get_embeddable_data(point) for point in data_points]
        )
        scoped_points: list[tuple[str, dict[str, Any], list[float]]] = []
        for point, vector in zip(data_points, vectors, strict=True):
            point_id = str(self.stored_id(point.id, dataset=scope.dataset))
            scoped_points.append(
                (
                    point_id,
                    self._payload(
                        point,
                        logical_collection=collection_name,
                        dataset=scope.dataset,
                    ),
                    vector,
                )
            )
        await self._upsert_collection(
            physical_collection_name(self.generation_id, scope.dataset, collection_name),
            scoped_points,
        )

    async def create_vector_index(self, index_name: str, index_property_name: str) -> None:
        await self.create_collection(f"{index_name}_{index_property_name}")

    async def index_data_points(
        self,
        index_name: str,
        index_property_name: str,
        data_points: list[DataPoint],
    ) -> None:
        await self.create_data_points(
            f"{index_name}_{index_property_name}",
            [
                IndexSchema(
                    id=point.id,
                    text=DataPoint.get_embeddable_data(point),
                    document_id=getattr(point, "document_id", None),
                    document_name=getattr(point, "document_name", None),
                    chunk_index=getattr(point, "chunk_index", None),
                    source_chunk_id=getattr(point, "source_chunk_id", None),
                    importance_weight=getattr(point, "importance_weight", None),
                    metadata=dict(getattr(point, "metadata", {}) or {}),
                    belongs_to_set=_node_set_names(getattr(point, "belongs_to_set", None)),
                    source_pipeline=getattr(point, "source_pipeline", None),
                    source_task=getattr(point, "source_task", None),
                    source_node_set=getattr(point, "source_node_set", None),
                    source_user=getattr(point, "source_user", None),
                    source_content_hash=getattr(point, "source_content_hash", None),
                )
                for point in data_points
            ],
        )

    def _scored_results(self, documents: Sequence[dict[str, Any]]) -> list[ScoredResult]:
        results: list[ScoredResult] = []
        for document in documents:
            payload = dict(document)
            raw_id = str(payload.pop("_id", ""))
            similarity = payload.pop("score", None)
            payload.pop(_EMBEDDING_FIELD, None)
            original = str(payload.get("citadel_original_id") or raw_id)
            distance = 0.0 if similarity is None else 1.0 - float(similarity)
            base = {**payload, "id": original}
            if similarity is not None:
                base["distance"] = distance
            results.append(
                ScoredResult(
                    id=parse_id(original),
                    payload=_serialize(base),
                    score=distance,
                )
            )
        return results

    def _post_filter_and_node_names(
        self,
        documents: list[dict[str, Any]],
        *,
        node_names: Sequence[str] | None,
        node_name_filter_operator: str,
    ) -> list[dict[str, Any]]:
        if not node_names or node_name_filter_operator != "AND":
            return documents
        required = {str(name) for name in node_names if str(name).strip()}
        if not required:
            return documents
        kept: list[dict[str, Any]] = []
        for document in documents:
            tags = set(_node_set_names(document.get("belongs_to_set")))
            if required.issubset(tags):
                kept.append(document)
        return kept

    async def search(
        self,
        collection_name: str,
        query_text: str | None = None,
        query_vector: list[float] | None = None,
        limit: int | None = 15,
        with_vector: bool = False,
        include_payload: bool = False,
        node_name: list[str] | None = None,
        node_name_filter_operator: str = "OR",
    ) -> list[ScoredResult]:
        del include_payload  # Mongo documents always carry payload fields
        if query_text is None and query_vector is None:
            raise MissingQueryParameterError()
        scope = self._scope({"read"})
        allowed_document_ids = _MONGO_DOCUMENT_IDS.get()
        physical = physical_collection_name(
            self.generation_id, scope.dataset, collection_name
        )
        # Collection check first so a dead provider is not mistaken for empty.
        if not await self._collection_exists(physical):
            return []
        if allowed_document_ids == frozenset():
            return []
        if query_vector is None:
            query_vector = (await self.embed_data([str(query_text)]))[0]
        client = self.get_mongo_client()
        try:
            collection = self._db(client)[physical]
            if limit is None:
                limit = int(
                    await collection.count_documents(self._scope_filter(scope.dataset))
                )
            if limit <= 0:
                return []
            document_ids = (
                sorted(allowed_document_ids) if allowed_document_ids is not None else None
            )
            pipeline: list[dict[str, Any]] = [
                {
                    "$vectorSearch": {
                        "index": _VECTOR_INDEX_NAME,
                        "path": _EMBEDDING_FIELD,
                        "queryVector": [float(value) for value in query_vector],
                        "numCandidates": max(int(limit) * 10, 100),
                        "limit": int(limit),
                        "filter": self._vector_search_filter(
                            scope.dataset,
                            node_names=node_name,
                            node_name_filter_operator=node_name_filter_operator,
                            document_ids=document_ids,
                        ),
                    }
                },
                {
                    "$project": {
                        _EMBEDDING_FIELD: 1 if with_vector else 0,
                        "score": {"$meta": "vectorSearchScore"},
                        "citadel_original_id": 1,
                        _GENERATION_FIELD: 1,
                        _SCOPE_DATASET_FIELD: 1,
                        _LOGICAL_COLLECTION_FIELD: 1,
                        "text": 1,
                        "document_id": 1,
                        "document_name": 1,
                        "chunk_index": 1,
                        "source_chunk_id": 1,
                        "importance_weight": 1,
                        "source_pipeline": 1,
                        "source_task": 1,
                        "source_node_set": 1,
                        "source_user": 1,
                        "source_content_hash": 1,
                        "belongs_to_set": 1,
                        "metadata": 1,
                    }
                },
            ]
            rows = [row async for row in collection.aggregate(pipeline)]
            rows = self._post_filter_and_node_names(
                rows,
                node_names=node_name,
                node_name_filter_operator=node_name_filter_operator,
            )
            return self._scored_results(rows)
        except Exception as exc:
            raise MongoProviderError("MongoDB search failed") from exc
        finally:
            await self._close_client(client)

    async def batch_search(
        self,
        collection_name: str,
        query_texts: list[str],
        limit: int | None = None,
        with_vectors: bool = False,
        include_payload: bool = False,
        node_name: list[str] | None = None,
    ) -> list[list[ScoredResult]]:
        if not query_texts:
            return []
        results: list[list[ScoredResult]] = []
        for text in query_texts:
            results.append(
                await self.search(
                    collection_name,
                    query_text=text,
                    limit=limit,
                    with_vector=with_vectors,
                    include_payload=include_payload,
                    node_name=node_name,
                )
            )
        return results

    async def retrieve(
        self,
        collection_name: str,
        data_point_ids: list[str],
    ) -> list[ScoredResult]:
        scope = self._scope({"read"})
        if not data_point_ids:
            return []
        physical = physical_collection_name(
            self.generation_id, scope.dataset, collection_name
        )
        if not await self._collection_exists(physical):
            return []
        client = self.get_mongo_client()
        try:
            collection = self._db(client)[physical]
            stored_ids = [
                str(self.stored_id(point_id, dataset=scope.dataset))
                for point_id in data_point_ids
            ]
            by_id: dict[str, dict[str, Any]] = {}
            async for row in collection.find(
                self._scope_filter(scope.dataset, point_ids=stored_ids)
            ):
                by_id[str(row["_id"])] = dict(row)
            ordered = [by_id[point_id] for point_id in stored_ids if point_id in by_id]
            return self._scored_results(ordered)
        except Exception as exc:
            raise MongoProviderError("MongoDB retrieve failed") from exc
        finally:
            await self._close_client(client)

    async def delete_data_points(
        self,
        collection_name: str,
        data_point_ids: list[UUID],
    ) -> Any:
        scope = self._scope({"write"})
        if not data_point_ids:
            return None
        physical = physical_collection_name(
            self.generation_id, scope.dataset, collection_name
        )
        if not await self._collection_exists(physical):
            return None
        client = self.get_mongo_client()
        try:
            collection = self._db(client)[physical]
            stored_ids = [
                str(self.stored_id(point_id, dataset=scope.dataset))
                for point_id in data_point_ids
            ]
            return await collection.delete_many(
                self._scope_filter(scope.dataset, point_ids=stored_ids)
            )
        except Exception as exc:
            raise MongoProviderError("MongoDB delete failed") from exc
        finally:
            await self._close_client(client)

    async def count_data_points(self, collection_name: str, *, exact: bool = True) -> int:
        del exact
        scope = self._scope({"read", "admin"})
        physical = physical_collection_name(
            self.generation_id, scope.dataset, collection_name
        )
        if not await self._collection_exists(physical):
            return 0
        client = self.get_mongo_client()
        try:
            collection = self._db(client)[physical]
            return int(await collection.count_documents(self._scope_filter(scope.dataset)))
        except Exception as exc:
            raise MongoProviderError("MongoDB count failed") from exc
        finally:
            await self._close_client(client)

    async def scroll_data_points(
        self,
        collection_name: str,
        *,
        offset: str | int | UUID | None = None,
        limit: int = 256,
        with_vectors: bool = False,
        document_ids: Sequence[str] | None = None,
    ) -> tuple[list[ScoredResult], str | int | UUID | None]:
        scope = self._scope({"read", "admin"})
        if limit <= 0:
            raise ValueError("scroll limit must be positive")
        physical = physical_collection_name(
            self.generation_id, scope.dataset, collection_name
        )
        if not await self._collection_exists(physical):
            return [], None
        client = self.get_mongo_client()
        try:
            collection = self._db(client)[physical]
            query = self._scope_filter(scope.dataset, document_ids=document_ids)
            if offset is not None:
                query = {"$and": [query, {"_id": {"$gt": str(offset)}}]}
            cursor = collection.find(query).sort("_id", 1).limit(limit)
            rows = [dict(row) async for row in cursor]
            if not with_vectors:
                for row in rows:
                    row.pop(_EMBEDDING_FIELD, None)
            next_offset: str | None = str(rows[-1]["_id"]) if len(rows) == limit else None
            return self._scored_results(rows), next_offset
        except Exception as exc:
            raise MongoProviderError("MongoDB scroll failed") from exc
        finally:
            await self._close_client(client)

    async def get_collection_names(self) -> list[str]:
        self._scope({"read", "write", "admin"})
        prefix = f"citadel_g_{_hash(self.generation_id)}_"
        client = self.get_mongo_client()
        try:
            names = await self._db(client).list_collection_names()
            return sorted(name for name in names if str(name).startswith(prefix))
        except Exception as exc:
            raise MongoProviderError("MongoDB collection listing failed") from exc
        finally:
            await self._close_client(client)

    async def remove_belongs_to_set_tags(
        self,
        tags: list[str],
        node_ids: list[str] | None = None,
    ) -> None:
        scope = self._scope({"write"})
        target_tags = {str(tag) for tag in tags if str(tag).strip()}
        if not target_tags or node_ids == []:
            return
        id_scope = (
            {
                str(self.stored_id(node_id, dataset=scope.dataset))
                for node_id in node_ids
            }
            if node_ids is not None
            else None
        )
        for collection_name in await self.get_collection_names():
            client = self.get_mongo_client()
            try:
                collection = self._db(client)[collection_name]
                async for row in collection.find(self._scope_filter(scope.dataset)):
                    point_id = str(row["_id"])
                    if id_scope is not None and point_id not in id_scope:
                        continue
                    existing_tags = _node_set_names(row.get("belongs_to_set"))
                    if not target_tags.intersection(existing_tags):
                        continue
                    remaining = [tag for tag in existing_tags if tag not in target_tags]
                    if remaining:
                        await collection.update_one(
                            self._scope_filter(scope.dataset, point_ids=[point_id]),
                            {"$set": {"belongs_to_set": remaining}},
                        )
                    else:
                        await collection.delete_many(
                            self._scope_filter(scope.dataset, point_ids=[point_id])
                        )
            except Exception as exc:
                raise MongoProviderError("MongoDB NodeSet detag failed") from exc
            finally:
                await self._close_client(client)

    async def upsert_raw_vectors(
        self,
        collection_name: str,
        points: list[dict],
        payload_schema: Any = None,
    ) -> None:
        del payload_schema
        scope = self._scope({"write"})
        expected_dimension = self.embedding_engine.get_vector_size()
        normalized: list[tuple[str, dict[str, Any], list[float]]] = []
        for point in points:
            point_id = str(point.get("id", "")).strip()
            vector = point.get("vector")
            if not point_id or not isinstance(vector, list):
                raise ValueError("raw MongoDB point requires id and vector")
            if len(vector) != expected_dimension:
                raise ValueError(
                    f"raw MongoDB vector dimension {len(vector)} does not match "
                    f"{expected_dimension}"
                )
            payload = dict(point.get("payload") or {})
            normalized.append((point_id, payload, [float(value) for value in vector]))
        await self.create_collection(collection_name)

        def stamp(raw_id: str, payload: dict[str, Any]) -> dict[str, Any]:
            return {
                **_serialize(payload),
                _GENERATION_FIELD: self.generation_id,
                _SCOPE_DATASET_FIELD: scope.dataset,
                _LOGICAL_COLLECTION_FIELD: collection_name,
                "citadel_original_id": raw_id,
            }

        await self._upsert_collection(
            physical_collection_name(self.generation_id, scope.dataset, collection_name),
            [
                (
                    str(self.stored_id(point_id, dataset=scope.dataset)),
                    stamp(point_id, payload),
                    vector,
                )
                for point_id, payload, vector in normalized
            ],
        )

    async def prune(self) -> None:
        scope = self._scope({"write", "admin"})
        collection_names = await self.get_collection_names()
        client = self.get_mongo_client()
        try:
            db = self._db(client)
            for collection_name in collection_names:
                await db[collection_name].delete_many(self._scope_filter(scope.dataset))
        except Exception as exc:
            raise MongoProviderError("MongoDB dataset prune failed") from exc
        finally:
            await self._close_client(client)

    async def run_migrations(self) -> None:
        return None

    async def close(self) -> None:
        return None


def register_mongodb_adapter() -> None:
    installed = version("pymongo")
    if installed != PYMONGO_VERSION:
        raise MongoConfigurationError(
            f"pymongo {installed} is installed; Citadel requires {PYMONGO_VERSION}"
        )
    if not _truthy(os.getenv("ENABLE_BACKEND_ACCESS_CONTROL")):
        raise MongoConfigurationError(
            "Citadel MongoDB adapter requires ENABLE_BACKEND_ACCESS_CONTROL=true"
        )
    if os.getenv("VECTOR_DATASET_DATABASE_HANDLER", "").strip().lower() != "mongodb":
        raise MongoConfigurationError(
            "Citadel MongoDB adapter requires VECTOR_DATASET_DATABASE_HANDLER=mongodb"
        )
    _required_text(os.getenv("CITADEL_GENERATION_ID", ""), "generation scope")
    resolve_mongodb_uri()
    resolve_mongodb_db_name()
    # Map into Cognee's VECTOR_DB_* surface so DatasetDatabase rows and
    # create_vector_engine see a URI without requiring a second secret channel.
    if not os.getenv("VECTOR_DB_URL", "").strip():
        os.environ["VECTOR_DB_URL"] = resolve_mongodb_uri()
    if not os.getenv("VECTOR_DB_KEY", "").strip():
        os.environ["VECTOR_DB_KEY"] = "mongodb"
    from cognee.infrastructure.databases.dataset_database_handler import (
        use_dataset_database_handler,
    )
    from cognee.infrastructure.databases.vector import use_vector_adapter

    use_vector_adapter("mongodb", CitadelMongoAdapter)
    use_dataset_database_handler(
        "mongodb",
        CitadelMongoDatasetDatabaseHandler,
        "mongodb",
    )
