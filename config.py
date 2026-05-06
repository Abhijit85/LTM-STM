"""Centralised configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class CollectionSpec:
    name: str
    index_name: str
    embedding_field: str


@dataclass(frozen=True)
class Settings:
    use_mock: bool
    memory_backend: str  # 'atlas' | 'mock' — defaults to follow use_mock

    mongo_uri: str
    db_name: str

    resumes: CollectionSpec
    jobs: CollectionSpec
    ltm: CollectionSpec
    stm_coll: str
    lineage_coll: str
    embedding_dim: int

    aws_region: str
    aws_access_key_id: str | None
    aws_secret_access_key: str | None
    aws_session_token: str | None
    bedrock_model_id: str
    llm_max_tokens: int
    llm_temperature: float

    voyage_api_key: str | None
    voyage_model: str

    default_recruiter_id: str
    session_ttl_seconds: int
    top_k_candidates: int
    memory_recall_limit: int


def load_settings() -> Settings:
    use_mock = _bool(os.getenv("USE_MOCK"), default=True)
    # MEMORY_BACKEND defaults to mock when USE_MOCK=true, atlas otherwise — but can be
    # forced to 'mock' explicitly for hybrid mode (live resumes, in-memory writes).
    explicit_backend = (os.getenv("MEMORY_BACKEND") or "").strip().lower()
    memory_backend = explicit_backend or ("mock" if use_mock else "atlas")
    return Settings(
        use_mock=use_mock,
        memory_backend=memory_backend,
        mongo_uri=os.getenv("MONGODB_ATLAS_URI", ""),
        db_name=os.getenv("ATLAS_DB_NAME", "resumeDB"),
        resumes=CollectionSpec(
            name=os.getenv("ATLAS_RESUMES_COLLECTION", "resumes"),
            index_name=os.getenv("ATLAS_RESUMES_INDEX", "resumes_Voyage4Large"),
            embedding_field=os.getenv("ATLAS_RESUMES_EMBEDDING_FIELD", "embedding_voyage_4_large"),
        ),
        jobs=CollectionSpec(
            name=os.getenv("ATLAS_JOBS_COLLECTION", "jobDescriptions"),
            index_name=os.getenv("ATLAS_JOBS_INDEX", "JobDescriptions_Voyage4Large"),
            embedding_field=os.getenv("ATLAS_JOBS_EMBEDDING_FIELD", "embedding_voyage_4_large"),
        ),
        ltm=CollectionSpec(
            name=os.getenv("ATLAS_LTM_COLLECTION", "ltm_memory"),
            index_name=os.getenv("ATLAS_LTM_INDEX", "ltm_vector_index"),
            embedding_field="embedding",
        ),
        stm_coll=os.getenv("ATLAS_STM_COLLECTION", "stm_session"),
        lineage_coll=os.getenv("ATLAS_LINEAGE_COLLECTION", "lineage_log"),
        embedding_dim=int(os.getenv("ATLAS_EMBEDDING_DIM", "1024")),
        aws_region=os.getenv("AWS_REGION", "us-east-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID") or None,
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY") or None,
        aws_session_token=os.getenv("AWS_SESSION_TOKEN") or None,
        bedrock_model_id=os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0"),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "600")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
        voyage_api_key=os.getenv("VOYAGE_API_KEY") or None,
        voyage_model=os.getenv("VOYAGE_MODEL", "voyage-3-large"),
        default_recruiter_id=os.getenv("DEFAULT_RECRUITER_ID", "recruiter_42"),
        session_ttl_seconds=int(os.getenv("DEFAULT_SESSION_TTL_SECONDS", "3600")),
        top_k_candidates=int(os.getenv("TOP_K_CANDIDATES", "5")),
        memory_recall_limit=int(os.getenv("MEMORY_RECALL_LIMIT", "8")),
    )


SETTINGS = load_settings()
