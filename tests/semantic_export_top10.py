# tests/semantic_export_top10.py
#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
from pathlib import Path
import sys

# ---- 프로젝트 루트 path 추가 (tests에서도 core/infra import 되게) ----
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from qdrant_client import models
from core.config import settings
from workers.embedder import embed_one
from infra.qdrant import search_points, initialize_qdrant


def semantic_search_topk(
    query_text: str,
    top_k: int = 10,
    gender: str | None = None,
    age_min: int | None = None,
    age_max: int | None = None,
    region: str | None = None,
):
    """
    semantic_demo.py 랑 거의 같은 로직인데,
    콘솔 출력 대신 CSV로 쓰기 좋은 row 리스트를 반환해주는 버전.
    """
    print("=" * 80)
    print(f"Q: {query_text}")
    print(f"   filters: gender={gender}, age_min={age_min}, age_max={age_max}, region={region}")

    # 1) 질의 임베딩
    q_vec = embed_one(query_text)

    # 2) 필터 구성
    must: list[models.Condition] = []

    if gender:
        must.append(
            models.FieldCondition(
                key="gender",
                match=models.MatchValue(value=gender),
            )
        )

    if age_min is not None or age_max is not None:
        range_kwargs: dict = {}
        if age_min is not None:
            range_kwargs["gte"] = age_min
        if age_max is not None:
            range_kwargs["lte"] = age_max

        must.append(
            models.FieldCondition(
                key="age_int",
                range=models.Range(**range_kwargs),
            )
        )

    if region:
        must.append(
            models.FieldCondition(
                key="region",
                match=models.MatchValue(value=region),
            )
        )

    flt = models.Filter(must=must) if must else None

    # 3) Qdrant 검색
    points = search_points(
        query_vector=q_vec,
        filters=flt,
        top_k=top_k,
    )

    rows: list[dict] = []

    # 4) 결과를 CSV용 row로 변환
    for rank, p in enumerate(points, start=1):
        pl = p.payload or {}
        txt = (
            pl.get("text_canonical")
            or pl.get("full_embedding_text")
            or ""
        )

        rows.append(
            {
                "rank": rank,
                "score": f"{p.score:.3f}",
                "user_sn": pl.get("user_sn"),
                "gender": pl.get("gender"),
                "age": pl.get("age"),
                "region": pl.get("region"),
                "job_field": pl.get("job_field"),
                # 너무 길면 잘려서 보이게 preview만
                "text_preview": txt[:300].replace("\n", " "),
            }
        )

    return rows


def main():
    # 컬렉션/인덱스 보장
    initialize_qdrant(settings.QDRANT_COLLECTION)

    # 🔥 제일 어려운 시맨틱 쿼리
    hard_query = (
        "서울이나 경기 같은 수도권에 거주하는 30대 후반 기혼 남성으로, "
        "초등학생 자녀가 1~2명 있고, IT나 전자·기계·기술·연구개발 분야에서 일하면서 "
        "월 가구 소득이 800만원 이상인 사람. 집에는 TV, 냉장고, 건조기, "
        "무선청소기, 태블릿PC, 노트북, 인공지능 AI 스피커 같은 전자제품을 많이 보유하고, "
        "담배는 피지 않거나 거의 피우지 않지만 와인이나 위스키 같은 주류는 즐겨 마시는 사람"
    )

    rows = semantic_search_topk(
        query_text=hard_query,
        top_k=10,
        gender="남",   # 확실히 필터로 걸 수 있는 것만
        age_min=35,
        age_max=45,
    )

    # 저장 위치: 프로젝트/tests/semantic_top10_hard_query.csv
    out_path = ROOT_DIR / "tests" / "semantic_top10_hard_query.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "rank",
        "score",
        "user_sn",
        "gender",
        "age",
        "region",
        "job_field",
        "text_preview",
    ]

    # 엑셀에서 한글 잘 보이게 utf-8-sig
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✅ CSV 저장 완료: {out_path}\n")


if __name__ == "__main__":
    main()
