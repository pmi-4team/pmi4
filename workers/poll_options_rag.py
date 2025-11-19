# workers/poll_options_rag.py
from __future__ import annotations
from typing import List
import os

from qdrant_client import models

from core.config import settings
from infra.qdrant import search_points, initialize_qdrant
from workers.embedder import embed_one

POLL_OPTION_COLLECTION = os.getenv("POLL_OPTION_INDEX_COLLECTION", "poll_options_index_collection")


def search_options_for_poll(
    poll_id: int,
    query_text: str,
    top_k: int = 3,
) -> List[models.ScoredPoint]:
    """
    특정 poll_id 내부에서만 옵션을 semantic search 하는 RAG 함수.
    ex) poll_id=9 (가장 많이 사용하는 앱) 안에서 '카카오톡'과 가장 가까운 옵션 찾기
    """
    # 1) 질의 임베딩
    q_vec = embed_one(query_text)

    # 2) 필터: poll_id 고정
    flt = models.Filter(
        must=[
            models.FieldCondition(
                key="poll_id",
                match=models.MatchValue(value=poll_id),
            )
        ]
    )

    initialize_qdrant(POLL_OPTION_COLLECTION)

    points = search_points(
        query_vector=q_vec,
        filters=flt,
        top_k=top_k,
        collection_name=POLL_OPTION_COLLECTION,
    )
    return points
