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
PROFILE_OPTION_JSON_FILE = os.getenv(
    "PROFILE_OPTION_JSON_FILE",
    "core/json/profile_options.json",  # 프로필 옵션 JSON 파일 경로
)

PROFILE_OPTION_COLLECTION = os.getenv(
    "QDRANT_PROFILE_OPTION_COLLECTION",
    "profile_options_index",  # Qdrant 컬렉션 이름
)

PROFILE_OPTION_POINT_ID_NS = os.getenv("PROFILE_OPTION_POINT_ID_NS", "profile_option")
BATCH = int(os.getenv("EMBED_BATCH", "128"))

TEXT_VERSION = "v1_profile_options_index"
MAX_EMBED_TEXT_CHARS = int(os.getenv("PROFILE_OPTION_EMBED_TEXT_MAX_CHARS", "512"))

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


def _point_id(option_id: int, text: str) -> str:
    """
    option_id + 텍스트로 안정적인 uuid5 생성
    """
    seed = f"{PROFILE_OPTION_POINT_ID_NS}|{option_id}|{text}"
    return str(uuid.uuid5(_UUID_NS, seed))


def _build_embedding_text(option: Dict) -> str:
    """
    프로필 옵션 인덱스는 option_text만 임베딩 텍스트로 사용.
    필요하면 나중에 question 내용 등을 붙여서 확장 가능.
    """
    text = str(option.get("option_text", "")).strip()
    if not text:
        return ""
    return _truncate(_normalize_text(text))


def build_point_from_option(option: Dict) -> Tuple[str, str, Dict]:
    """
    profile_options.json 한 row → Qdrant Point
    기대 JSON 구조 예:
    {
        "option_id": 132,
        "question_id": "Q9_2",
        "option_code": "3005",
        "option_text": "LG Q 시리즈"
    }
    """
    option_id = int(option["option_id"])
    question_id = str(option.get("question_id", ""))
    option_code = str(option.get("option_code", ""))
    option_text = str(option.get("option_text", ""))

    text = _build_embedding_text(option)
    pid = _point_id(option_id, text)

    payload: Dict = {
        "option_id": option_id,
        "question_id": question_id,
        "option_code": option_code,
        "option_text": option_text,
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
    print(f"[profile_options_index] upserted {len(points)} (total={total_counter[0]})")

    ids.clear()
    texts.clear()
    payloads.clear()


def ingest_profile_options_from_items(
    items: Iterable[Dict],
    collection_name: Optional[str] = None,
    batch_size: Optional[int] = None,
) -> int:
    col = collection_name or PROFILE_OPTION_COLLECTION
    bs = batch_size or BATCH

    initialize_qdrant(col)

    buffer_ids: List[str] = []
    buffer_texts: List[str] = []
    buffer_payloads: List[Dict] = []
    total = [0]

    for opt in items:
        pid, text, payload = build_point_from_option(opt)
        buffer_ids.append(pid)
        buffer_texts.append(text)
        buffer_payloads.append(payload)

        if len(buffer_texts) >= bs:
            _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)

    _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)
    print(f"[profile_options_index] done. total={total[0]}")
    return total[0]


def run() -> None:
    path = Path(PROFILE_OPTION_JSON_FILE)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    items: List[Dict] = data if isinstance(data, list) else [data]
    ingest_profile_options_from_items(items)


if __name__ == "__main__":
    run()
