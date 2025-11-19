# workers/ingest_poll_options_index.py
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
POLL_OPTIONS_JSON_FILE = os.getenv(
    "POLL_OPTIONS_JSON_FILE",
    "core/json/poll_options.json",
)
POLL_JSON_FILE = os.getenv(
    "POLL_JSON_FILE",
    "core/json/polls.json",
)

POLL_OPTION_COLLECTION = os.getenv(
    "QDRANT_POLL_OPTION_COLLECTION",
    "poll_options_index",
)

POLL_OPTION_POINT_ID_NS = os.getenv("POLL_OPTION_POINT_ID_NS", "poll_option")
BATCH = int(os.getenv("EMBED_BATCH", "128"))

TEXT_VERSION = "v1_poll_options_index"
MAX_EMBED_TEXT_CHARS = int(os.getenv("POLL_OPTION_EMBED_TEXT_MAX_CHARS", "512"))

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


def _point_id(poll_id: int, option_id: int, text: str) -> str:
    seed = f"{POLL_OPTION_POINT_ID_NS}|{poll_id}|{option_id}|{text}"
    return str(uuid.uuid5(_UUID_NS, seed))


def _build_embedding_text(option: Dict, poll_title: str) -> str:
    """
    질문 컨텍스트 + 옵션 텍스트를 합쳐서 임베딩 텍스트 구성.
    """
    poll_id = option["poll_id"]
    option_text = str(option["option_text"])

    base = f"[{poll_id}] {poll_title} / 옵션: {option_text}"
    return _truncate(_normalize_text(base))


def build_point_from_option(
    option: Dict,
    poll_title_map: Dict[int, str],
) -> Tuple[str, str, Dict]:
    """
    poll_options.json row + poll_title 매핑 → Qdrant Point
    """
    poll_id = int(option["poll_id"])
    option_id = int(option["option_id"])
    option_text = str(option["option_text"])

    poll_title = poll_title_map.get(poll_id, "")
    poll_title_norm = _normalize_text(poll_title)

    text = _build_embedding_text(option, poll_title_norm)
    pid = _point_id(poll_id, option_id, text)

    poll_key_for_db = f"poll_responses.poll_{poll_id}"

    payload: Dict = {
        "poll_id": poll_id,
        "poll_title": poll_title,
        "option_id": option_id,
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
    print(f"[poll_options_index] upserted {len(points)} (total={total_counter[0]})")

    ids.clear()
    texts.clear()
    payloads.clear()


def ingest_poll_options_from_items(
    options: Iterable[Dict],
    poll_title_map: Dict[int, str],
    collection_name: Optional[str] = None,
    batch_size: Optional[int] = None,
) -> int:
    col = collection_name or POLL_OPTION_COLLECTION
    bs = batch_size or BATCH

    initialize_qdrant(col)

    buffer_ids: List[str] = []
    buffer_texts: List[str] = []
    buffer_payloads: List[Dict] = []
    total = [0]

    for opt in options:
        pid, text, payload = build_point_from_option(opt, poll_title_map)
        buffer_ids.append(pid)
        buffer_texts.append(text)
        buffer_payloads.append(payload)

        if len(buffer_texts) >= bs:
            _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)

    _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)
    print(f"[poll_options_index] done. total={total[0]}")
    return total[0]


def run() -> None:
    # 1) polls.json 로드해서 poll_id → poll_title 매핑 만들기
    poll_path = Path(POLL_JSON_FILE)
    with poll_path.open("r", encoding="utf-8") as f:
        polls_data = json.load(f)

    polls_list: List[Dict] = polls_data if isinstance(polls_data, list) else [polls_data]
    poll_title_map: Dict[int, str] = {
        int(p["poll_id"]): str(p["poll_title"])
        for p in polls_list
    }

    # 2) poll_options.json 로드
    opt_path = Path(POLL_OPTIONS_JSON_FILE)
    with opt_path.open("r", encoding="utf-8") as f:
        opt_data = json.load(f)

    options_list: List[Dict] = opt_data if isinstance(opt_data, list) else [opt_data]

    # 3) 인덱싱
    ingest_poll_options_from_items(options_list, poll_title_map)


if __name__ == "__main__":
    run()
