"""MongoDB Atlas access — with an in-memory fallback for mock mode.

Both backends expose the same Collection surface: insert/upsert/find/vector_search.
The Store binds collections to per-collection (index_name, embedding_field) pairs
so the recruiter UI works against the live `resumes`/`jobDescriptions` collections
read-only, while we own `ltm_memory`/`stm_session`/`lineage_log`.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional

logger = logging.getLogger(__name__)


# ---------- helpers ------------------------------------------------------
def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _matches_filters(doc: Mapping[str, Any], filters: Optional[Mapping[str, Any]]) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = _dotted(doc, key)
        if isinstance(expected, dict) and "$in" in expected:
            if actual is None:
                return False
            wanted = expected["$in"]
            if isinstance(actual, list):
                if not any(a in wanted for a in actual):
                    return False
            elif actual not in wanted:
                return False
            continue
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _dotted(doc: Mapping[str, Any], path: str) -> Any:
    cur: Any = doc
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


# ---------- in-memory backend (mock mode) --------------------------------
class InMemoryCollection:
    """A minimal MongoDB-like collection living in process memory."""

    def __init__(self, name: str, *, index_name: str, embedding_field: str) -> None:
        self.name = name
        self.index_name = index_name
        self.embedding_field = embedding_field
        self._docs: List[Dict[str, Any]] = []

    def insert_one(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        self._docs.append(dict(doc))
        return doc

    def insert_many(self, docs: Iterable[Dict[str, Any]]) -> None:
        for d in docs:
            self._docs.append(dict(d))

    def upsert(self, key: str, doc: Dict[str, Any]) -> None:
        for i, existing in enumerate(self._docs):
            if existing.get(key) == doc.get(key):
                self._docs[i] = dict(doc)
                return
        self._docs.append(dict(doc))

    def find(
        self,
        filters: Optional[Mapping[str, Any]] = None,
        *,
        sort: Optional[List[tuple]] = None,
        limit: Optional[int] = None,
        projection: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        out = [d for d in self._docs if _matches_filters(d, filters)]
        if sort:
            for field, direction in reversed(sort):
                out.sort(key=lambda d, f=field: d.get(f) or 0, reverse=direction < 0)
        if limit:
            out = out[:limit]
        result = []
        for d in out:
            if projection:
                proj = {k: v for k, v in d.items() if projection.get(k, 1)}
                result.append(proj)
            else:
                result.append({k: v for k, v in d.items() if k != self.embedding_field})
        return result

    def find_one(self, filters: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
        rows = self.find(filters, limit=1)
        return rows[0] if rows else None

    def vector_search(
        self,
        *,
        query_vector: List[float],
        top_k: int = 5,
        filters: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        scored = []
        for d in self._docs:
            if not _matches_filters(d, filters):
                continue
            vec = d.get(self.embedding_field) or []
            score = _cosine(query_vector, vec)
            doc = {k: v for k, v in d.items() if k != self.embedding_field}
            doc["search_score"] = score
            scored.append(doc)
        scored.sort(key=lambda d: d.get("search_score", 0.0), reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self._docs)

    def drop(self) -> None:
        self._docs.clear()

    def delete_many(self, filters: Optional[Mapping[str, Any]] = None) -> int:
        before = len(self._docs)
        self._docs = [d for d in self._docs if not _matches_filters(d, filters)]
        return before - len(self._docs)


# ---------- Atlas-backed wrapper -----------------------------------------
@dataclass
class AtlasCollection:
    """MongoDB Atlas collection that mirrors the InMemoryCollection surface."""

    pymongo_collection: Any
    name: str
    index_name: str
    embedding_field: str

    def insert_one(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        self.pymongo_collection.insert_one(dict(doc))
        return doc

    def insert_many(self, docs: Iterable[Dict[str, Any]]) -> None:
        batch = [dict(d) for d in docs]
        if batch:
            self.pymongo_collection.insert_many(batch)

    def upsert(self, key: str, doc: Dict[str, Any]) -> None:
        self.pymongo_collection.update_one(
            {key: doc.get(key)}, {"$set": dict(doc)}, upsert=True
        )

    def find(
        self,
        filters: Optional[Mapping[str, Any]] = None,
        *,
        sort: Optional[List[tuple]] = None,
        limit: Optional[int] = None,
        projection: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        proj = dict(projection) if projection else {"_id": 0, self.embedding_field: 0}
        cursor = self.pymongo_collection.find(filters or {}, proj)
        if sort:
            cursor = cursor.sort(sort)
        if limit:
            cursor = cursor.limit(limit)
        return list(cursor)

    def find_one(self, filters: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
        return self.pymongo_collection.find_one(
            filters or {}, {"_id": 0, self.embedding_field: 0}
        )

    def vector_search(
        self,
        *,
        query_vector: List[float],
        top_k: int = 5,
        filters: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        stage: Dict[str, Any] = {
            "$vectorSearch": {
                "index": self.index_name,
                "path": self.embedding_field,
                "queryVector": query_vector,
                "numCandidates": max(top_k * 10, 50),
                "limit": top_k,
            }
        }
        if filters:
            stage["$vectorSearch"]["filter"] = dict(filters)
        pipeline: List[Dict[str, Any]] = [
            stage,
            {"$set": {"search_score": {"$meta": "vectorSearchScore"}}},
            {"$project": {"_id": 0, self.embedding_field: 0}},
        ]
        return list(self.pymongo_collection.aggregate(pipeline))

    def count(self) -> int:
        return self.pymongo_collection.count_documents({})

    def drop(self) -> None:
        self.pymongo_collection.delete_many({})

    def delete_many(self, filters: Optional[Mapping[str, Any]] = None) -> int:
        result = self.pymongo_collection.delete_many(filters or {})
        return result.deleted_count


# ---------- top-level store ----------------------------------------------
class Store:
    """Holds collection handles, picks backend, bootstraps memory indexes."""

    def __init__(self, *, settings) -> None:
        self.settings = settings
        self.mode = "mock" if settings.use_mock else "atlas"
        if self.mode == "mock":
            self._build_mock()
        else:
            self._build_atlas()

    def _build_mock(self) -> None:
        s = self.settings
        self.resumes = InMemoryCollection(
            s.resumes.name,
            index_name=s.resumes.index_name,
            embedding_field=s.resumes.embedding_field,
        )
        self.jobs = InMemoryCollection(
            s.jobs.name,
            index_name=s.jobs.index_name,
            embedding_field=s.jobs.embedding_field,
        )
        self.ltm = InMemoryCollection(
            s.ltm.name, index_name=s.ltm.index_name, embedding_field=s.ltm.embedding_field
        )
        # STM and lineage hold no embeddings — dummy field name keeps the API uniform.
        self.stm = InMemoryCollection(s.stm_coll, index_name="", embedding_field="__none__")
        self.lineage = InMemoryCollection(s.lineage_coll, index_name="", embedding_field="__none__")
        logger.info("Store initialised in MOCK mode (in-memory).")

    def _build_atlas(self) -> None:
        from pymongo import MongoClient

        self._client = MongoClient(self.settings.mongo_uri)
        db = self._client[self.settings.db_name]
        s = self.settings

        def _atlas(spec_name: str, index: str, embedding_field: str) -> AtlasCollection:
            return AtlasCollection(
                pymongo_collection=db[spec_name],
                name=spec_name,
                index_name=index,
                embedding_field=embedding_field,
            )

        self.resumes = _atlas(s.resumes.name, s.resumes.index_name, s.resumes.embedding_field)
        self.jobs = _atlas(s.jobs.name, s.jobs.index_name, s.jobs.embedding_field)

        if s.memory_backend == "mock":
            # Hybrid mode: live resumes/jobs read access, in-memory writes for the
            # collections we own. Useful when the Atlas user is read-only.
            self.ltm = InMemoryCollection(
                s.ltm.name, index_name=s.ltm.index_name, embedding_field=s.ltm.embedding_field,
            )
            self.stm = InMemoryCollection(s.stm_coll, index_name="", embedding_field="__none__")
            self.lineage = InMemoryCollection(s.lineage_coll, index_name="", embedding_field="__none__")
            logger.info("HYBRID mode: resumes/jobs on Atlas, memory/lineage in-memory.")
        else:
            self.ltm = _atlas(s.ltm.name, s.ltm.index_name, s.ltm.embedding_field)
            self.stm = _atlas(s.stm_coll, "", "__none__")
            self.lineage = _atlas(s.lineage_coll, "", "__none__")
            logger.info("ATLAS mode: all collections on Atlas.")

        host = s.mongo_uri.split("@")[-1].split("/")[0] if "@" in s.mongo_uri else s.mongo_uri
        logger.info("Atlas connected: cluster=%s, db=%s.", host, s.db_name)

    def ensure_memory_index(self) -> None:
        """Create the LTM vector index if needed. Safe to call repeatedly."""
        if self.mode != "atlas" or self.settings.memory_backend != "atlas":
            return
        from pymongo.errors import OperationFailure

        s = self.settings
        db = self._client[s.db_name]

        command = {
            "createSearchIndexes": s.ltm.name,
            "indexes": [
                {
                    "name": s.ltm.index_name,
                    "type": "vectorSearch",
                    "definition": {
                        "fields": [
                            {
                                "type": "vector",
                                "path": s.ltm.embedding_field,
                                "numDimensions": s.embedding_dim,
                                "similarity": "cosine",
                            },
                            {"type": "filter", "path": "user_id"},
                            {"type": "filter", "path": "subject_id"},
                            {"type": "filter", "path": "actor"},
                            {"type": "filter", "path": "kind"},
                        ]
                    },
                }
            ],
        }
        try:
            db.command(command)
            logger.info("Created LTM vector index %s", s.ltm.index_name)
        except OperationFailure as exc:
            msg = str(exc).lower()
            if "already exists" in msg or "already defined" in msg:
                return
            if "not authorized" in msg or "unauthorized" in msg:
                logger.warning(
                    "Cannot create LTM vector index (user lacks createSearchIndexes). "
                    "Falling back to find()-based LTM recall — semantic_recall will "
                    "still work via the in-driver fallback."
                )
                return
            raise
