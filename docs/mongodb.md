# MongoDB Atlas Vector Search for Citadel

Opt-in vector backend. **Qdrant remains the default.** Nothing changes unless
`VECTOR_DB_PROVIDER=mongodb` is set.

## Design

Citadel registers a Cognee vector adapter the same way as the audited Qdrant
adapter (`kb/qdrant_adapter.py`):

1. `use_vector_adapter("mongodb", CitadelMongoAdapter)`
2. `use_dataset_database_handler("mongodb", …, "mongodb")`

Registration runs from `CogneePublicClient._ensure_mongodb_adapter_registered()`
only when the provider flag is `mongodb`. Dataset-scoped reads and provenance
fields (`citadel_generation_id`, `citadel_dataset_scope`, `citadel_original_id`,
chunk source metadata) match ADR-0021 expectations.

Search uses MongoDB `$vectorSearch`. Collections share generation-scoped
physical names with the Qdrant adapter so naming stays consistent across
backends. Isolation is by payload filter (dataset + generation), not by
physical collection.

## Local (atlas-local)

```bash
# Start only the MongoDB Atlas local image (supports $vectorSearch).
docker compose up -d mongodb

# Wait until healthy, then:
export MONGODB_URI='mongodb://citadel:citadel-dev-only@127.0.0.1:27017/?directConnection=true'
export MONGODB_DB=citadel
export VECTOR_DB_PROVIDER=mongodb
export VECTOR_DATASET_DATABASE_HANDLER=mongodb
export ENABLE_BACKEND_ACCESS_CONTROL=true
export CITADEL_GENERATION_ID=demo-generation

python scripts/demo_mongodb_vector.py
```

Default compose credentials are **dev-only** (`citadel` / `citadel-dev-only`).
Override with `MONGODB_USERNAME` / `MONGODB_PASSWORD` in `.env`.

## Pointing at a real Atlas cluster

1. Create a cluster (M10+ recommended for programmatic search-index creation).
2. Create a database user and allow your IP (or private endpoint).
3. Set:

```bash
export MONGODB_URI='mongodb+srv://USER:PASS@CLUSTER.mongodb.net/?retryWrites=true&w=majority'
export MONGODB_DB=citadel
export VECTOR_DB_PROVIDER=mongodb
export VECTOR_DATASET_DATABASE_HANDLER=mongodb
export ENABLE_BACKEND_ACCESS_CONTROL=true
export CITADEL_GENERATION_ID=<your-generation-id>
# Optional: VECTOR_DB_URL is filled from MONGODB_URI when unset.
```

4. Restart Citadel. The adapter creates the `citadel_vector_index` search index
   on first write and waits until it is `queryable`.

Free/M0 tiers may require creating the vector search index in the Atlas UI
instead of via the driver; see MongoDB's Vector Search troubleshooting docs.

## Evidence / ingestion documents (optional follow-up)

The vector adapter stores chunk payloads (including provenance) in the same
MongoDB collection as the embeddings. A separate `evidence` or `documents`
collection for raw **Source Snapshot** retention is not wired in this slice.
A clean follow-up:

- Collection `citadel_evidence` keyed by `document_id` + generation
- Write on ingest from the lifecycle / capture path
- Keep vectors as the Knowledge Index projection only (ADR-0010)

## Risks (Cognee private API)

- Registration uses Cognee's private `supported_databases` /
  `use_dataset_database_handler` maps, pinned to `cognee==1.4.1`.
- A Cognee bump can move those symbols; keep the exact pin and re-verify
  registration tests on upgrade.
- Lite profile now accepts `mongodb` as an alternative to `qdrant` when the
  handler and `MONGODB_URI` are set; default compose still uses Qdrant.
