#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Optional

from qdrant_client import models

from core.config import settings
from workers.embedder import embed_one
from infra.qdrant import search_points, initialize_qdrant

# Qdrant 컬렉션 이름 (.env / settings에서 읽어옴)
QCOLLECTION = settings.QDRANT_COLLECTION


def semantic_search(
    query_text: str,
    top_k: int = 10,
    gender: Optional[str] = None,
    age_min: Optional[int] = None,
    age_max: Optional[int] = None,
) -> None:
    """
    간단한 시멘틱 서치 테스트:
    - query_text를 임베딩으로 변환
    - Qdrant에서 유사한 프로필 top_k 검색
    - 주요 필드 + score를 콘솔에 출력
    """
    print(f"\n[QUERY] {query_text!r}")
    print(f"[INFO] collection = {QCOLLECTION}, top_k = {top_k}")

    # 1) 질의를 임베딩
    query_vec = embed_one(query_text)

    # 2) 필터 구성 (성별 / 나이 범위)
    must_conditions = []

    if gender:
        must_conditions.append(
            models.FieldCondition(
                key="gender",
                match=models.MatchValue(value=gender),
            )
        )

    if age_min is not None or age_max is not None:
        must_conditions.append(
            models.FieldCondition(
                key="age_int",
                range=models.Range(
                    gte=age_min if age_min is not None else None,
                    lte=age_max if age_max is not None else None,
                ),
            )
        )

    flt: models.Filter | None = (
        models.Filter(must=must_conditions) if must_conditions else None
    )

    # 3) 컬렉션 존재 보장 (테스트에서도 한 번 호출해두면 안전)
    initialize_qdrant(QCOLLECTION)

    # 4) Qdrant에 유사도 검색 요청
    points = search_points(
        query_vector=query_vec,
        filters=flt,
        top_k=top_k,
        collection_name=QCOLLECTION,
    )

    if not points:
        print("[RESULT] 검색 결과가 없습니다.")
        return

    print(f"[RESULT] top {len(points)}개 결과\n")

    for rank, p in enumerate(points, start=1):
        payload = p.payload or {}
        user_sn = payload.get("user_sn")
        age = payload.get("age")
        gender_val = payload.get("gender")
        region = payload.get("region")
        job = payload.get("occupation")
        alcohol = payload.get("alcohol_types")
        smoking = payload.get("smoking_experience")

        # devices가 너무 길 수 있으니 앞 몇 개만
        devices = payload.get("devices") or []
        if isinstance(devices, list):
            devices_preview = ", ".join(map(str, devices[:5]))
        else:
            devices_preview = str(devices)

        print(f"#{rank:02d}  score={p.score:.4f}")
        print(f"  user_sn       : {user_sn}")
        print(f"  나이/성별/지역: {age} / {gender_val} / {region}")
        print(f"  직업          : {job}")
        print(f"  흡연/음주     : {smoking} / {alcohol}")
        print(f"  대표 디바이스 : {devices_preview}")
        print("-" * 60)


def main() -> None:
    """
    예시 질의 몇 개를 돌려보는 엔트리 포인트.
    필요하면 여기 질의를 바꿔서 테스트하면 된다.
    """
    # 예시 1: 스킨케어 관심 고객 찾기
    semantic_search(
        query_text="스킨케어에 관심이 많고 뷰티 제품을 자주 구매하는 사람",
        top_k=5,
    )

    # 예시 2: 20대 남성 + 야구 관심
    semantic_search(
        query_text="20대 남성이고 야구와 스포츠에 관심이 많은 사람",
        top_k=5,
        gender="남",
        age_min=20,
        age_max=29,
    )

    # 예시 3: 고소득 + 수도권 거주자 느낌
    semantic_search(
        query_text="수도권에 거주하면서 월소득이 높고 전자제품을 많이 보유한 사람",
        top_k=5,
    )


if __name__ == "__main__":
    main()
