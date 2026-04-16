"""
database.py — Async MongoDB client with full CRUD for all collections.

Design decisions
────────────────
• Single motor client shared across the entire service (module singleton).
• All public functions are async and raise clearly-typed exceptions.
• ObjectId ↔ str conversion is centralised in _serialize_doc().
• Indexes are created idempotently at startup via _ensure_indexes().
• Connection retry during startup: up to 3 attempts with 2-second back-off.
• Projection helpers avoid fetching large embedding vectors unless needed.

Collections
───────────
  members         One document per registered person.
  embeddings      One document per face embedding (3–5 per member).
  attendance_logs Immutable event log — never updated, only inserted.
  unknown_faces   Faces that didn't match; cleared after admin review.

Upgrade path → PostgreSQL + pgvector
  When the member count exceeds ~2 000, swap this module for a pg-based
  backend.  The function signatures here are the contract — callers
  (pipeline.py, main.py) must not change.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Optional

from bson import ObjectId
from bson.errors import InvalidId
from loguru import logger
from motor.motor_asyncio import (
    AsyncIOMotorClient,
    AsyncIOMotorCollection,
    AsyncIOMotorDatabase,
)
from pymongo import ASCENDING, DESCENDING, IndexModel
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.config import settings


# ─────────────────────────────────────────────────────────────────────────────
# Module-level state
# ─────────────────────────────────────────────────────────────────────────────
_client: Optional[AsyncIOMotorClient] = None
_db:     Optional[AsyncIOMotorDatabase] = None


# ─────────────────────────────────────────────────────────────────────────────
# Lifecycle
# ─────────────────────────────────────────────────────────────────────────────

async def connect_db(max_attempts: int = 3, retry_delay: float = 2.0) -> None:
    """
    Open the MongoDB connection pool with retry logic.
    Creates indexes on first connection.

    Parameters
    ──────────
    max_attempts  Number of connection attempts before raising.
    retry_delay   Seconds between retries.
    """
    global _client, _db

    for attempt in range(1, max_attempts + 1):
        try:
            logger.info(
                f"Connecting to MongoDB ({attempt}/{max_attempts}): {settings.mongo_uri}"
            )
            client = AsyncIOMotorClient(
                settings.mongo_uri,
                serverSelectionTimeoutMS=5_000,
                connectTimeoutMS=settings.mongo_connect_timeout_ms,
                socketTimeoutMS=settings.mongo_socket_timeout_ms,
                maxPoolSize=settings.mongo_max_pool_size,
                minPoolSize=1,
            )
            # Ping to verify the connection is live
            await client.admin.command("ping")
            _client = client
            _db = client[settings.mongo_db]
            logger.info(f"MongoDB connected: db='{settings.mongo_db}'")
            await _ensure_indexes()
            return
        except PyMongoError as exc:
            logger.warning(f"MongoDB connection attempt {attempt} failed: {exc}")
            if attempt < max_attempts:
                await asyncio.sleep(retry_delay)

    raise RuntimeError(
        f"Could not connect to MongoDB at {settings.mongo_uri} "
        f"after {max_attempts} attempts."
    )


async def disconnect_db() -> None:
    """Close the connection pool gracefully."""
    global _client, _db
    if _client is not None:
        _client.close()
        _client = None
        _db = None
        logger.info("MongoDB connection closed.")


async def ping_db() -> bool:
    """Health-check helper — returns True if MongoDB responds."""
    try:
        client = _require_client()
        await client.admin.command("ping")
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _require_db() -> AsyncIOMotorDatabase:
    if _db is None:
        raise RuntimeError("Database not connected. Call connect_db() first.")
    return _db


def _require_client() -> AsyncIOMotorClient:
    if _client is None:
        raise RuntimeError("Database not connected. Call connect_db() first.")
    return _client


def _col(name: str) -> AsyncIOMotorCollection:
    return _require_db()[name]


def _serialize_doc(doc: dict) -> dict:
    """Convert ObjectId fields to strings for JSON serialisation."""
    if doc is None:
        return doc
    if "_id" in doc:
        doc["_id"] = str(doc["_id"])
    return doc


def _to_object_id(id_str: str) -> ObjectId:
    try:
        return ObjectId(id_str)
    except InvalidId:
        raise ValueError(f"Invalid ObjectId: {id_str!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Collection shortcuts (also exported for use in attendance.py)
# ─────────────────────────────────────────────────────────────────────────────

def members_col()    -> AsyncIOMotorCollection: return _col(settings.col_members)
def embeddings_col() -> AsyncIOMotorCollection: return _col(settings.col_embeddings)
def attendance_col() -> AsyncIOMotorCollection: return _col(settings.col_attendance)
def unknown_col()    -> AsyncIOMotorCollection: return _col(settings.col_unknown)


# ─────────────────────────────────────────────────────────────────────────────
# Index definitions
# ─────────────────────────────────────────────────────────────────────────────

async def _ensure_indexes() -> None:
    """Create all required indexes. Idempotent — safe to call on every startup."""
    db = _require_db()

    # members ──────────────────────────────────────────────────────────────
    await db[settings.col_members].create_indexes([
        IndexModel([("member_id", ASCENDING)], unique=True, name="member_id_unique"),
        IndexModel([("name",      ASCENDING)], name="member_name"),
    ])

    # embeddings ───────────────────────────────────────────────────────────
    await db[settings.col_embeddings].create_indexes([
        IndexModel([("member_id",  ASCENDING)], name="emb_member_id"),
        IndexModel([("created_at", DESCENDING)], name="emb_created_at"),
    ])

    # attendance_logs ──────────────────────────────────────────────────────
    # Compound index for cooldown query: find latest log per member fast
    await db[settings.col_attendance].create_indexes([
        IndexModel(
            [("member_id", ASCENDING), ("timestamp", DESCENDING)],
            name="att_member_ts",
        ),
        IndexModel([("timestamp",  DESCENDING)], name="att_ts"),
        IndexModel([("camera_id",  ASCENDING)],  name="att_camera"),
    ])

    # unknown_faces ────────────────────────────────────────────────────────
    await db[settings.col_unknown].create_indexes([
        IndexModel(
            [("processed", ASCENDING), ("detected_at", DESCENDING)],
            name="unk_processed_ts",
        ),
    ])

    logger.info("MongoDB indexes ensured.")


# ─────────────────────────────────────────────────────────────────────────────
# Members
# ─────────────────────────────────────────────────────────────────────────────

async def get_member(member_id: str) -> Optional[dict[str, Any]]:
    """Return a member document or None."""
    doc = await members_col().find_one({"member_id": member_id}, {"_id": 0})
    return doc


async def get_all_members(
    skip: int = 0,
    limit: int = 500,
    search: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Return paginated member list, optionally filtered by name substring.

    Parameters
    ──────────
    skip    Number of records to skip (for pagination).
    limit   Maximum records to return.
    search  Case-insensitive name substring filter.
    """
    query: dict = {}
    if search:
        query["name"] = {"$regex": search, "$options": "i"}

    cursor = members_col().find(
        query,
        {"_id": 0},
        sort=[("name", ASCENDING)],
        skip=skip,
        limit=limit,
    )
    return await cursor.to_list(length=limit)


async def count_members() -> int:
    return await members_col().count_documents({})


async def insert_member(doc: dict[str, Any]) -> str:
    """
    Insert a new member.  Raises ValueError on duplicate member_id.
    Returns the inserted member_id.
    """
    try:
        await members_col().insert_one(doc)
        return doc["member_id"]
    except DuplicateKeyError:
        raise ValueError(f"Member '{doc.get('member_id')}' already exists.")


async def upsert_member(
    member_id: str,
    name: str,
    metadata: Optional[dict] = None,
) -> bool:
    """
    Insert or update a member document.
    Returns True if a new member was created, False if updated.
    """
    now = datetime.now(timezone.utc)
    result = await members_col().update_one(
        {"member_id": member_id},
        {
            "$set":         {"name": name, "metadata": metadata or {}, "updated_at": now},
            "$setOnInsert": {"member_id": member_id, "created_at": now},
        },
        upsert=True,
    )
    return result.upserted_id is not None


async def update_member_metadata(member_id: str, metadata: dict) -> bool:
    """Partial update of metadata fields. Returns True if found."""
    result = await members_col().update_one(
        {"member_id": member_id},
        {"$set": {"metadata": metadata, "updated_at": datetime.now(timezone.utc)}},
    )
    return result.matched_count > 0


async def delete_member(member_id: str) -> bool:
    """
    Delete a member AND all their embeddings.
    Returns True if a member was deleted.
    """
    result = await members_col().delete_one({"member_id": member_id})
    if result.deleted_count:
        await embeddings_col().delete_many({"member_id": member_id})
        logger.info(f"Deleted member '{member_id}' and their embeddings.")
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Embeddings
# ─────────────────────────────────────────────────────────────────────────────

async def get_all_embeddings() -> list[dict[str, Any]]:
    """
    Fetch all embeddings — member_id + vector only.
    Called on startup to populate EmbeddingIndex and after every registration.
    """
    cursor = embeddings_col().find(
        {},
        {"_id": 0, "member_id": 1, "embedding": 1},
    )
    return await cursor.to_list(length=None)


async def get_embeddings_for_member(member_id: str) -> list[dict[str, Any]]:
    """Return all embeddings for a single member (for admin review)."""
    cursor = embeddings_col().find(
        {"member_id": member_id},
        {"_id": 1, "member_id": 1, "created_at": 1},   # Exclude the vector
        sort=[("created_at", DESCENDING)],
    )
    docs = await cursor.to_list(length=100)
    return [_serialize_doc(d) for d in docs]


async def count_embeddings_for_member(member_id: str) -> int:
    return await embeddings_col().count_documents({"member_id": member_id})


async def insert_embedding(
    member_id: str,
    embedding: list[float],
    source: str = "registration",   # "registration" | "auto" | "manual"
) -> str:
    """
    Store a face embedding. Returns the new document's string _id.

    Parameters
    ──────────
    source  Label describing how this embedding was captured.
    """
    doc = {
        "member_id":  member_id,
        "embedding":  embedding,
        "source":     source,
        "created_at": datetime.now(timezone.utc),
    }
    result = await embeddings_col().insert_one(doc)
    return str(result.inserted_id)


async def delete_embedding(embedding_id: str) -> bool:
    """Delete a single embedding by its _id. Returns True if found."""
    result = await embeddings_col().delete_one(
        {"_id": _to_object_id(embedding_id)}
    )
    return result.deleted_count > 0


async def delete_embeddings_for_member(member_id: str) -> int:
    """Delete all embeddings for a member. Returns count deleted."""
    result = await embeddings_col().delete_many({"member_id": member_id})
    return result.deleted_count


# ─────────────────────────────────────────────────────────────────────────────
# Attendance logs
# ─────────────────────────────────────────────────────────────────────────────

async def log_attendance(
    member_id: str,
    camera_id: str = settings.camera_id,
    extra: Optional[dict] = None,
) -> dict[str, Any]:
    """
    Insert an attendance log record and return it (without _id).

    Parameters
    ──────────
    extra   Optional additional fields (e.g., track_id, similarity score).
    """
    doc: dict[str, Any] = {
        "member_id":  member_id,
        "timestamp":  datetime.now(timezone.utc),
        "camera_id":  camera_id,
    }
    if extra:
        doc.update(extra)

    await attendance_col().insert_one(doc)
    doc.pop("_id", None)   # remove the ObjectId added by motor
    return doc


async def get_last_attendance(member_id: str) -> Optional[datetime]:
    """Return the UTC timestamp of the member's most recent attendance log."""
    record = await attendance_col().find_one(
        {"member_id": member_id},
        sort=[("timestamp", DESCENDING)],
        projection={"timestamp": 1, "_id": 0},
    )
    return record["timestamp"] if record else None


async def get_attendance_logs(
    member_id:  Optional[str] = None,
    camera_id:  Optional[str] = None,
    since:      Optional[datetime] = None,
    until:      Optional[datetime] = None,
    skip:       int = 0,
    limit:      int = 100,
) -> list[dict[str, Any]]:
    """
    Flexible attendance log query with optional filters and pagination.

    All datetime parameters should be UTC-aware.
    """
    query: dict[str, Any] = {}
    if member_id:
        query["member_id"] = member_id
    if camera_id:
        query["camera_id"] = camera_id
    if since or until:
        ts_filter: dict = {}
        if since:
            ts_filter["$gte"] = since
        if until:
            ts_filter["$lte"] = until
        query["timestamp"] = ts_filter

    cursor = attendance_col().find(
        query,
        {"_id": 0},
        sort=[("timestamp", DESCENDING)],
        skip=skip,
        limit=limit,
    )
    return await cursor.to_list(length=limit)


async def count_attendance(
    member_id: Optional[str] = None,
    since:     Optional[datetime] = None,
) -> int:
    query: dict[str, Any] = {}
    if member_id:
        query["member_id"] = member_id
    if since:
        query["timestamp"] = {"$gte": since}
    return await attendance_col().count_documents(query)


# ─────────────────────────────────────────────────────────────────────────────
# Unknown faces
# ─────────────────────────────────────────────────────────────────────────────

async def insert_unknown_face(
    image_path: str,
    embedding:  list[float],
    camera_id:  str = settings.camera_id,
) -> str:
    """Store an unidentified face and return its string _id."""
    doc = {
        "image_path":  image_path,
        "embedding":   embedding,
        "camera_id":   camera_id,
        "detected_at": datetime.now(timezone.utc),
        "processed":   False,
    }
    result = await unknown_col().insert_one(doc)
    return str(result.inserted_id)


async def get_unknown_faces(
    limit:      int = 50,
    skip:       int = 0,
    processed:  Optional[bool] = False,
) -> list[dict[str, Any]]:
    """
    Return unknown face records.

    Parameters
    ──────────
    processed  None = all, False = pending only (default), True = reviewed only.
    """
    query: dict[str, Any] = {}
    if processed is not None:
        query["processed"] = processed

    cursor = unknown_col().find(
        query,
        # Exclude the raw embedding vector from list responses (saves bandwidth)
        {"embedding": 0},
        sort=[("detected_at", DESCENDING)],
        skip=skip,
        limit=limit,
    )
    docs = await cursor.to_list(length=limit)
    return [_serialize_doc(d) for d in docs]


async def count_unknown_faces(processed: Optional[bool] = False) -> int:
    query: dict[str, Any] = {}
    if processed is not None:
        query["processed"] = processed
    return await unknown_col().count_documents(query)


async def get_unknown_face_by_id(unknown_id: str) -> Optional[dict[str, Any]]:
    """Return a single unknown face document INCLUDING its embedding vector."""
    doc = await unknown_col().find_one({"_id": _to_object_id(unknown_id)})
    return _serialize_doc(doc) if doc else None


async def mark_unknown_processed(
    unknown_id: str,
    registered_as: Optional[str] = None,
) -> bool:
    """
    Mark an unknown face as reviewed.

    Parameters
    ──────────
    registered_as  member_id if the face was registered, else None.
    """
    update: dict = {
        "$set": {
            "processed":    True,
            "processed_at": datetime.now(timezone.utc),
        }
    }
    if registered_as:
        update["$set"]["registered_as"] = registered_as

    result = await unknown_col().update_one(
        {"_id": _to_object_id(unknown_id)},
        update,
    )
    return result.matched_count > 0


async def delete_unknown_face(unknown_id: str) -> bool:
    """Hard-delete an unknown face record."""
    result = await unknown_col().delete_one({"_id": _to_object_id(unknown_id)})
    return result.deleted_count > 0


async def purge_old_unknown_faces(keep_latest: int = settings.max_unknown_face_store) -> int:
    """
    Prune oldest unprocessed unknown face records to stay under the limit.
    Returns the number of documents deleted.
    """
    total = await count_unknown_faces(processed=False)
    excess = total - keep_latest
    if excess <= 0:
        return 0

    # Find IDs of the oldest `excess` unprocessed records
    cursor = unknown_col().find(
        {"processed": False},
        {"_id": 1},
        sort=[("detected_at", ASCENDING)],
        limit=excess,
    )
    old_docs = await cursor.to_list(length=excess)
    old_ids  = [d["_id"] for d in old_docs]

    result = await unknown_col().delete_many({"_id": {"$in": old_ids}})
    if result.deleted_count:
        logger.info(f"Purged {result.deleted_count} old unknown face records.")
    return result.deleted_count
