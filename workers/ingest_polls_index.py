# workers/ingest_polls_index.py
from __future__ import annotations
from typing import List, Dict, Iterable, Optional, Tuple
import os
import json
import uuid
from pathlib import Path
from unicodedata import normalize as _u_normalize

from qdrant_client import models

from core.config import settings
from infra.qdrant import initialize_qdrant, upsert_points
from workers.embedder import embed_batch

# ----------------------------------------------------------
# ENV / 상수
# ----------------------------------------------------------
POLL_JSON_FILE = os.getenv(
    "POLL_JSON_FILE",
    "core/json/polls.json",
)
POLL_COLLECTION = os.getenv(
    "QDRANT_POLL_COLLECTION",
    "polls_index",
)

POLL_POINT_ID_NS = os.getenv("POLL_POINT_ID_NS", "poll_question")
BATCH = int(os.getenv("EMBED_BATCH", "128"))

TEXT_VERSION = "v1_polls_index"
MAX_EMBED_TEXT_CHARS = int(os.getenv("POLL_EMBED_TEXT_MAX_CHARS", "512"))

_UUID_NS = uuid.NAMESPACE_URL


# ----------------------------------------------------------
# 유틸
# ----------------------------------------------------------
def _normalize_text(s: str) -> str:
    s = _u_normalize("NFC", s or "")
    return " ".join(s.split())


def _truncate(text: str) -> str:
    if len(text) <= MAX_EMBED_TEXT_CHARS:
        return text
    return text[:MAX_EMBED_TEXT_CHARS] + " ..."


def _point_id(poll_id: int, text: str) -> str:
    """
    poll_id + 텍스트로 안정적인 uuid5 생성
    """
    seed = f"{POLL_POINT_ID_NS}|{poll_id}|{text}"
    return str(uuid.uuid5(_UUID_NS, seed))


def _build_embedding_text(poll: Dict) -> str:
    """
    질문 인덱스는 poll_title만 임베딩 텍스트로 사용해도 충분.
    필요하면 나중에 설명문 붙이는 식으로 확장 가능.
    """
    title = str(poll.get("poll_title", "")).strip()
    if not title:
        return ""
    return _truncate(_normalize_text(title))


def build_point_from_poll(poll: Dict) -> Tuple[str, str, Dict]:
    """
    polls.json 한 row → Qdrant Point
    """
    poll_id = int(poll["poll_id"])
    title = str(poll["poll_title"])

    text = _build_embedding_text(poll)
    pid = _point_id(poll_id, text)

    # DB에서 사용할 key (원하면 슬러그로 치환하는 것도 가능)
    poll_key_for_db = f"poll_responses.poll_{poll_id}"

    payload: Dict = {
        "poll_id": poll_id,
        "poll_title": title,
    }
    return pid, text, payload


# ----------------------------------------------------------
# 배치 업서트
# ----------------------------------------------------------
def _flush_batch(
    ids: List[str],
    texts: List[str],
    payloads: List[Dict],
    collection_name: str,
    total_counter: List[int],
) -> None:
    if not texts:
        return

    vecs = embed_batch(texts)

    points: List[models.PointStruct] = []
    for pid, pl, v in zip(ids, payloads, vecs):
        points.append(models.PointStruct(id=pid, vector=v, payload=pl))

    upsert_points(points, collection_name=collection_name)
    total_counter[0] += len(points)
    print(f"[polls_index] upserted {len(points)} (total={total_counter[0]})")

    ids.clear()
    texts.clear()
    payloads.clear()


def ingest_polls_from_items(
    items: Iterable[Dict],
    collection_name: Optional[str] = None,
    batch_size: Optional[int] = None,
) -> int:
    col = collection_name or POLL_COLLECTION
    bs = batch_size or BATCH

    initialize_qdrant(col)

    buffer_ids: List[str] = []
    buffer_texts: List[str] = []
    buffer_payloads: List[Dict] = []
    total = [0]

    for poll in items:
        pid, text, payload = build_point_from_poll(poll)
        buffer_ids.append(pid)
        buffer_texts.append(text)
        buffer_payloads.append(payload)

        if len(buffer_texts) >= bs:
            _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)

    _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)
    print(f"[polls_index] done. total={total[0]}")
    return total[0]


def run() -> None:
    path = Path(POLL_JSON_FILE)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    items: List[Dict] = data if isinstance(data, list) else [data]
    ingest_polls_from_items(items)


if __name__ == "__main__":
    run()
