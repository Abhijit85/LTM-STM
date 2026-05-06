"""Bootstrap helper.

In ATLAS mode against `resumeDB`, the `resumes` and `jobDescriptions` collections
already exist with vector indexes — we only need to ensure the LTM index. In MOCK
mode, we load the bundled candidate / job JSON into the in-memory store with
fresh embeddings so the search agent has something to retrieve.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import SETTINGS  # noqa: E402
from services.atlas_store import Store  # noqa: E402
from services.embedder import build_embedder  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s :: %(message)s")
log = logging.getLogger("seed_data")


def _load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def seed_mock(store: Store, embedder) -> None:
    """Load bundled candidate / job fixtures into a mock store."""
    candidates = _load_json(ROOT / "data" / "candidates.json")
    for c in candidates:
        c[SETTINGS.resumes.embedding_field] = embedder.embed(
            f"{c.get('resume_title','')}. {c.get('resume_text','')}. Skills: {', '.join(c.get('skills', []))}"
        )
    store.resumes.drop()
    store.resumes.insert_many(candidates)
    log.info("Loaded %s candidates into mock resumes.", len(candidates))

    jobs = _load_json(ROOT / "data" / "jobs.json")
    for j in jobs:
        j[SETTINGS.jobs.embedding_field] = embedder.embed(
            f"{j.get('title','')}. {j.get('description','')}. Skills: {', '.join(j.get('skills', []))}"
        )
    store.jobs.drop()
    store.jobs.insert_many(jobs)
    log.info("Loaded %s jobs into mock jobDescriptions.", len(jobs))


def seed_mock_memory(store: Store, embedder) -> None:
    """Pre-populate Job Seeker LTM so moment 3 has signal."""
    seed = json.loads((ROOT / "data" / "seed_memory.json").read_text())
    for i, entry in enumerate(seed.get("ltm", [])):
        memory_id = f"seed_{entry['actor']}_{entry['subject_id']}_{entry['kind']}_{i}"
        store.ltm.upsert("memory_id", {
            "memory_id": memory_id,
            "user_id": entry["user_id"],
            "subject_id": entry["subject_id"],
            "actor": entry["actor"],
            "kind": entry["kind"],
            "content": entry["content"],
            "structured": entry.get("structured", {}),
            "session_id": entry.get("session_id"),
            "embedding": embedder.embed(entry["content"]),
            "created_at": "2026-04-01T12:00:00+00:00",
        })


def main() -> None:
    store = Store(settings=SETTINGS)
    embedder = build_embedder(
        voyage_api_key=SETTINGS.voyage_api_key,
        voyage_model=SETTINGS.voyage_model,
        dim=SETTINGS.embedding_dim,
    )

    if store.mode == "atlas":
        log.info("ATLAS mode — assuming resumes/jobDescriptions exist. Bootstrapping LTM index only.")
        store.ensure_memory_index()
        log.info(
            "Live counts → resumes=%s jobs=%s ltm=%s",
            store.resumes.count(), store.jobs.count(), store.ltm.count(),
        )
        return

    log.info("MOCK mode — embedding bundled fixtures.")
    seed_mock(store, embedder)
    seed_mock_memory(store, embedder)
    log.info("Done.")


if __name__ == "__main__":
    main()
