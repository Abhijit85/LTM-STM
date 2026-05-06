"""Pre-load Job Seeker memory so moment 3 (cross-agent surface) has signal.

Idempotent: each seed memory has a deterministic memory_id, so re-running upserts
rather than duplicating.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import SETTINGS  # noqa: E402
from services.atlas_store import Store  # noqa: E402
from services.embedder import build_embedder  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s :: %(message)s")
log = logging.getLogger("seed_memory")


def main() -> None:
    store = Store(settings=SETTINGS)
    embedder = build_embedder(
        voyage_api_key=SETTINGS.voyage_api_key,
        voyage_model=SETTINGS.voyage_model,
        dim=SETTINGS.embedding_dim,
    )

    seed = json.loads((ROOT / "data" / "seed_memory.json").read_text())

    inserted = 0
    for entry in seed.get("ltm", []):
        memory_id = f"seed_{entry['actor']}_{entry['subject_id']}_{entry['kind']}_{inserted}"
        doc = {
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
        }
        store.ltm.upsert("memory_id", doc)
        inserted += 1

    log.info("Seeded %s LTM documents into %s.", inserted, store.ltm.name)


if __name__ == "__main__":
    main()
