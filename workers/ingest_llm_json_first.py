# from __future__ import annotations
# from typing import List, Dict, Iterable, Tuple, Optional
# import os
# import json
# import uuid
# from pathlib import Path
# from unicodedata import normalize as _u_normalize

# from qdrant_client import models

# from core.config import settings
# from infra.qdrant import initialize_qdrant, upsert_points
# from workers.embedder import embed_batch

# # ----------------------------------------------------------
# # 환경변수 / 상수
# # ----------------------------------------------------------
# LLM_JSON_FILE = os.getenv(
#     "LLM_JSON_FILE",
#     "core/json/user_structured.json",  # 필요하면 .env에서 교체
# )
# QCOLLECTION = os.getenv("QDRANT_COLLECTION", settings.QDRANT_COLLECTION)

# # Qdrant point_id 네임스페이스 (환경/용도 구분용 prefix)
# ID_NS = os.getenv("POINT_ID_NS", "user_profile")
# BATCH = int(os.getenv("EMBED_BATCH", "128"))

# #  임베딩 기준이 되는 필드명 (기본: full_embedding_text)
# #   예: EMBED_TEXT_FIELD=profile_document 로 바꿔서 사용할 수 있음
# EMBED_TEXT_FIELD = os.getenv("EMBED_TEXT_FIELD", "full_embedding_text")

# # 텍스트 빌드 규칙 버전 (payload에 기록해서 나중에 추적)
# TEXT_VERSION = "v1_user_profile"

# _UUID_NS = uuid.NAMESPACE_URL  # uuid5용 고정 네임스페이스


# # ==========================================================
# # user profile 전용 CANON_FIELDS
# #   - EMBED_TEXT_FIELD가 비어있을 때 fallback으로 사용할 필드들
# #   - ID/순수 메타(user_sn, birth_date 등)는 제외
# # ==========================================================
# CANON_FIELDS = [
#     ("age",              "나이"),
#     ("gender",           "성별"),
#     ("region",           "지역"),
#     ("region_detail",    "세부지역"),
#     ("marital_status",   "결혼여부"),
#     ("children_count",   "자녀수"),
#     ("family_size",      "가족수"),
#     ("education",        "최종학력"),
#     ("occupation",       "직업"),
#     ("job_field",        "직무(직업군)"),
#     ("personal_income",  "월평균 개인소득"),
#     ("household_income", "월평균 가구소득"),
#     ("phone_brand",      "휴대폰 브랜드"),
#     ("phone_model",      "휴대폰 모델명"),
#     ("has_car",          "보유차량여부"),
#     ("car_brand",        "자동차 제조사"),
#     ("car_model",        "자동차 모델"),
#     ("smoking_experience", "흡연경험"),
#     ("e_cig_experience",   "전자담배/가열식 경험"),
#     ("smoking_etc_text",   "흡연 관련 기타 설명"),
#     ("alcohol_etc_text",   "음주 관련 기타 설명"),
#     ("devices",           "보유전제품"),
#     ("alcohol_types",     "음용경험 술"),
#     ("smoking_brands",    "흡연 브랜드"),
#     ("profile_document",  "프로필 서술"),
#     ("poll_document",     "설문 서술"),
#     # full_embedding_text는 기본적으로 EMBED_TEXT_FIELD에서 직접 사용하므로
#     # 여기에는 넣지 않음 (fallback 용도로만 필요하다면 추가 가능)
# ]


# # ----------------------------------------------------------
# # 유틸 함수들 (텍스트 정규화 / 값 포맷팅)
# # ----------------------------------------------------------
# def _normalize_text(s: str) -> str:
#     """유니코드/공백 정규화 (과한 전처리는 지양)"""
#     s = _u_normalize("NFC", s or "")
#     return " ".join(s.split())


# def _fmt_value(val) -> str:
#     """
#     값들을 자연어 임베딩에 맞게 문자열로 변환.
#     - list  → "a, b, c"
#     - dict  → "k1:v1, k2:v2" (키 정렬)
#     """
#     if val is None or val == "":
#         return ""
#     if isinstance(val, list):
#         return ", ".join(map(str, val))
#     if isinstance(val, dict):
#         return ", ".join(f"{k}:{val[k]}" for k in sorted(val.keys()))
#     return str(val)


# def canonize_text(item: Dict) -> str:
#     """
#     스키마가 바뀌어도 CANON_FIELDS만 따라 안정적으로 자연어 텍스트 생성.
#     숫자/ID/점수 등 순수 메타는 임베딩에 넣지 말고 payload로만 보관 권장.
#     """
#     lines: List[str] = []
#     for key, label in CANON_FIELDS:
#         v = item.get(key)
#         if v is None or v == "":
#             continue
#         fv = _fmt_value(v)
#         if fv:
#             lines.append(f"{label}: {fv}")

#     text = "\n".join(lines).strip()
#     return _normalize_text(text) if text else ""


# def _build_embedding_text(item: Dict) -> str:
#     """
#     1순위: EMBED_TEXT_FIELD (기본: full_embedding_text)
#     2순위: CANON_FIELDS 기반 canonize_text()
#     3순위: 전체 JSON dump
#     """
#     # 1) 지정된 임베딩 기준 필드 우선 사용
#     primary = item.get(EMBED_TEXT_FIELD)
#     if isinstance(primary, str) and primary.strip():
#         return _normalize_text(primary)

#     # 2) fallback: CANON_FIELDS 조합
#     canon = canonize_text(item)
#     if canon:
#         return canon

#     # 3) 그래도 비어 있으면 전체 JSON dump
#     return json.dumps(item, ensure_ascii=False)


# def _safe_int(x) -> Optional[int]:
#     try:
#         return int(x)
#     except Exception:
#         try:
#             return int(str(x).strip())
#         except Exception:
#             return None


# def _point_id(item: Dict, text: str) -> str:
#     """
#     Qdrant 포인트의 '안정적(재현 가능한) UUID'를 생성한다.
#     - uuid5(namespace, name) 사용: 같은 입력(name)은 항상 같은 UUID를 만든다.
#     - name(seed) 구성: ID_NS | user_sn | text
#     """
#     user_sn = str(item.get("user_sn") or "").strip()
#     seed = f"{ID_NS}|{user_sn}|{text}"
#     return str(uuid.uuid5(_UUID_NS, seed))


# # ----------------------------------------------------------
# # 평탄화(실제 JSON → flat_item) 유틸
# #   👉 현재 스키마가 이미 flat이라 거의 그대로 사용,
# #      age_int만 보조 필드로 추가
# # ----------------------------------------------------------
# def build_flat_item_from_raw(raw: Dict) -> Dict:
#     """
#     확정된 user profile JSON 1건을 flat dict로 변환.
#     (현재 구조가 이미 flat이므로 거의 그대로 복사)
#     """
#     flat_item = dict(raw)  # 얕은 복사

#     # age_int 보조 필드 (검색/필터용)
#     flat_item["age_int"] = _safe_int(raw.get("age"))

#     return flat_item


# def build_point_from_raw(raw: Dict) -> Tuple[str, str, Dict]:
#     """
#     user profile JSON 1건을 받아서:
#       - flat_item 생성
#       - 임베딩용 text 생성
#       - 안정적인 point_id 생성
#       - Qdrant payload 생성

#     반환:
#       (point_id, embedding_text, payload)
#     """
#     flat_item = build_flat_item_from_raw(raw)
#     text = _build_embedding_text(flat_item)
#     pid = _point_id(flat_item, text)

#     payload: Dict = {
#         "source": "user_profile",
#         **flat_item,  # user_sn, gender, region, devices, full_embedding_text 등 전부 그대로 유지
#         "embedding_version": "kure-v1",
#         "text_version": TEXT_VERSION,
#         "embed_text_field": EMBED_TEXT_FIELD,   # 현재 어떤 필드로 임베딩했는지 기록
#         "text_canonical": text,                # 실제 임베딩에 사용된 텍스트
#     }
#     return pid, text, payload


# # ----------------------------------------------------------
# # 메인 배치 임베딩 + Qdrant 업서트 로직
# #   (PG 저장은 여기서 전혀 하지 않는다)
# # ----------------------------------------------------------
# def _flush_batch(
#     ids: List[str],
#     texts: List[str],
#     payloads: List[Dict],
#     collection_name: str,
#     total_counter: List[int],
# ) -> None:
#     """
#     배치 버퍼를 임베딩 → Qdrant upsert까지 처리하고 비우는 함수.
#     total_counter[0] 에 누적 개수 반영.
#     """
#     if not texts:
#         return

#     # 1) 배치 임베딩
#     vecs = embed_batch(texts)

#     # 2) PointStruct 묶기
#     points: List[models.PointStruct] = []
#     for pid, pl, v in zip(ids, payloads, vecs):
#         points.append(models.PointStruct(id=pid, vector=v, payload=pl))

#     # 3) Qdrant upsert
#     upsert_points(points, collection_name=collection_name)

#     total_counter[0] += len(points)
#     print(f"[user_profile_ingest] upserted {len(points)} (total={total_counter[0]})")

#     ids.clear()
#     texts.clear()
#     payloads.clear()


# def ingest_from_items(
#     items: Iterable[Dict],
#     collection_name: Optional[str] = None,
#     batch_size: Optional[int] = None,
# ) -> int:
#     """
#     외부에서 user profile JSON 리스트를 바로 넘겨서
#     임베딩 + Qdrant 업서트만 수행하고 싶을 때 사용하는 함수.

#     - items: 확정된 user profile dict들의 Iterable
#     - 반환: 업서트한 포인트 개수
#     """
#     col = collection_name or QCOLLECTION
#     bs = batch_size or BATCH

#     initialize_qdrant(col)

#     buffer_ids: List[str] = []
#     buffer_texts: List[str] = []
#     buffer_payloads: List[Dict] = []
#     total = [0]  # 리스트로 감싸서 참조로 사용

#     for raw in items:
#         pid, text, payload = build_point_from_raw(raw)

#         buffer_ids.append(pid)
#         buffer_texts.append(text)
#         buffer_payloads.append(payload)

#         if len(buffer_texts) >= bs:
#             _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)

#     _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)
#     print(f"[user_profile_ingest] done. total={total[0]}")
#     return total[0]


# def run() -> None:
#     """
#     1) LLM_JSON_FILE에서 JSON 로드 (리스트/단일 객체 모두 지원)
#     2) ingest_from_items()를 호출하여 임베딩 + Qdrant 업서트 수행

#     여기서는 PG 저장을 전혀 수행하지 않는다.
#        PG insert/update는 별도 워커에서 flat_item을 기준으로 처리하는 구조로 분리.
#     """
#     path = Path(LLM_JSON_FILE)
#     with path.open("r", encoding="utf-8") as f:
#         data = json.load(f)

#     items: List[Dict] = data if isinstance(data, list) else [data]
#     ingest_from_items(items)


# if __name__ == "__main__":
#     run()


# from __future__ import annotations
# from typing import List, Dict, Iterable, Tuple, Optional
# import os
# import json
# import uuid
# from pathlib import Path
# from unicodedata import normalize as _u_normalize

# from qdrant_client import models

# from core.config import settings
# from infra.qdrant import initialize_qdrant, upsert_points
# from workers.embedder import embed_batch

# # ----------------------------------------------------------
# # 환경변수 / 상수
# # ----------------------------------------------------------
# LLM_JSON_FILE = os.getenv(
#     "LLM_JSON_FILE",
#     "core/json/user_structured.json",  # 필요하면 .env에서 교체
# )
# QCOLLECTION = os.getenv("QDRANT_COLLECTION", settings.QDRANT_COLLECTION)

# # Qdrant point_id 네임스페이스 (환경/용도 구분용 prefix)
# ID_NS = os.getenv("POINT_ID_NS", "user_profile")
# BATCH = int(os.getenv("EMBED_BATCH", "128"))

# # ★ 기본값에서 full_embedding_text는 빼고,
# #   env에 명시된 경우에만 해당 필드를 1순위로 사용하도록 변경
# EMBED_TEXT_FIELD = os.getenv("EMBED_TEXT_FIELD")  # None 이면 직접 조합

# # 텍스트 빌드 규칙 버전 (payload에 기록해서 나중에 추적)
# TEXT_VERSION = "v2_user_profile_semantic"  # ★ 버전업

# # ★ 임베딩 텍스트 길이를 너무 길게 가져가면 노이즈 ↑ / 속도 ↓
# MAX_EMBED_TEXT_CHARS = int(os.getenv("EMBED_TEXT_MAX_CHARS", "2000"))

# _UUID_NS = uuid.NAMESPACE_URL  # uuid5용 고정 네임스페이스


# # ==========================================================
# # 필드 그룹 나누기
# #   - META_FIELDS: 짧게 요약할 인구통계/메타 정보
# #   - SEMANTIC_FIELDS: 관심/성향/행동/서술 → 임베딩 핵심
# # ==========================================================

# META_FIELDS = [
#     ("age",              "나이"),
#     ("gender",           "성별"),
#     ("region",           "지역"),
#     ("region_detail",    "세부지역"),
#     ("marital_status",   "결혼여부"),
#     ("children_count",   "자녀수"),
#     ("family_size",      "가족수"),
#     ("education",        "최종학력"),
#     ("occupation",       "직업"),
#     ("job_field",        "직무(직업군)"),
#     ("personal_income",  "월평균 개인소득"),
#     ("household_income", "월평균 가구소득"),
# ]

# # ★ 의미 검색에서 특히 신호로 쓰이고 싶은 필드들
# SEMANTIC_FIELDS = [
#     ("smoking_experience", "흡연경험"),
#     ("e_cig_experience",   "전자담배/가열식 경험"),
#     ("smoking_brands",     "흡연 브랜드"),
#     ("smoking_etc_text",   "흡연 관련 기타 설명"),
#     ("alcohol_types",      "음용경험 술"),
#     ("alcohol_etc_text",   "음주 관련 기타 설명"),
#     ("devices",            "보유전제품"),
#     ("profile_document",   "프로필 서술"),
#     ("poll_document",      "설문 서술"),
#     # 필요하면 여기에 '관심사', '취미', '여가활동' 같은 LLM 생성 필드를 더 추가 가능
# ]

# # ★ 기존 CANON_FIELDS는 완전 fallback 용도로만 사용
# CANON_FIELDS = META_FIELDS + SEMANTIC_FIELDS


# # ----------------------------------------------------------
# # 유틸 함수들 (텍스트 정규화 / 값 포맷팅)
# # ----------------------------------------------------------
# def _normalize_text(s: str) -> str:
#     """유니코드/공백 정규화 (과한 전처리는 지양)"""
#     s = _u_normalize("NFC", s or "")
#     return " ".join(s.split())


# def _fmt_value(val) -> str:
#     """
#     값들을 자연어 임베딩에 맞게 문자열로 변환.
#     - list  → "a, b, c"
#     - dict  → "k1:v1, k2:v2" (키 정렬)
#     """
#     if val is None or val == "":
#         return ""
#     if isinstance(val, list):
#         # 길이 너무 길면 앞부분만 잘라서 노이즈 줄이기
#         joined = ", ".join(map(str, val))
#         if len(joined) > 400:  # ★ 하드코딩이지만 실용적인 절단
#             return joined[:400] + " ..."
#         return joined
#     if isinstance(val, dict):
#         joined = ", ".join(f"{k}:{val[k]}" for k in sorted(val.keys()))
#         if len(joined) > 400:
#             return joined[:400] + " ..."
#         return joined
#     return str(val)


# def canonize_text(item: Dict) -> str:
#     """
#     완전 fallback 용 canonical 텍스트.
#     META + SEMANTIC 모두를 라벨:값 형식으로 나열.
#     """
#     lines: List[str] = []
#     for key, label in CANON_FIELDS:
#         v = item.get(key)
#         if v is None or v == "":
#             continue
#         fv = _fmt_value(v)
#         if fv:
#             lines.append(f"{label}: {fv}")

#     text = "\n".join(lines).strip()
#     return _normalize_text(text) if text else ""


# # ★ 새로 추가: '의미 검색용' 텍스트를 설계한 규칙으로 조립
# def _build_semantic_text(item: Dict) -> str:
#     """
#     임베딩에 들어갈 텍스트를 '인구통계 요약 + 관심/행동/서술' 중심으로 구성.

#     - 1줄 요약: "38세 남성, 서울 거주" 형태
#     - 2줄 요약: 결혼/자녀/직무/소득 정도
#     - 그 아래로 SEMANTIC_FIELDS 위주 상세 서술
#     """
#     lines: List[str] = []

#     # 1) 한 줄 요약 (나이/성별/지역)
#     age = item.get("age") or item.get("age_int")
#     gender = item.get("gender")
#     region = item.get("region")

#     header_bits: List[str] = []
#     if age not in (None, ""):
#         header_bits.append(f"{age}세")
#     if gender:
#         header_bits.append(f"{gender}성" if gender in ("남", "여") else str(gender))
#     if region:
#         header_bits.append(f"{region} 거주")

#     if header_bits:
#         lines.append(", ".join(header_bits))

#     # 2) 인구통계/직무/소득 간단 요약
#     second_bits: List[str] = []
#     mar = item.get("marital_status")
#     children = item.get("children_count")
#     fam = item.get("family_size")
#     job = item.get("job_field") or item.get("occupation")
#     inc_personal = item.get("personal_income")
#     inc_house = item.get("household_income")

#     if mar:
#         second_bits.append(f"결혼여부: {mar}")
#     if children:
#         second_bits.append(f"자녀수: {children}")
#     if fam:
#         second_bits.append(f"가족수: {fam}")
#     if job:
#         second_bits.append(f"직무/직업: {job}")
#     if inc_personal:
#         second_bits.append(f"월평균 개인소득: {inc_personal}")
#     if inc_house:
#         second_bits.append(f"월평균 가구소득: {inc_house}")

#     if second_bits:
#         lines.append(", ".join(second_bits))

#     # 3) 관심사/행동/보유자산/자유서술 등 SEMANTIC_FIELDS
#     for key, label in SEMANTIC_FIELDS:
#         v = item.get(key)
#         if v is None or v == "":
#             continue
#         fv = _fmt_value(v)
#         if not fv:
#             continue
#         lines.append(f"{label}: {fv}")

#     text = "\n".join(lines).strip()
#     if not text:
#         return ""

#     return _normalize_text(text)


# def _truncate_for_embedding(text: str) -> str:
#     """임베딩 성능/속도를 위해 너무 긴 텍스트는 잘라준다."""
#     if len(text) <= MAX_EMBED_TEXT_CHARS:
#         return text
#     return text[:MAX_EMBED_TEXT_CHARS] + " ..."


# def _build_embedding_text(item: Dict) -> str:
#     """
#     임베딩 텍스트 빌드 규칙:

#     1순위: EMBED_TEXT_FIELD 환경변수가 지정돼 있고, 해당 필드에 내용이 있으면 그대로 사용
#     2순위: _build_semantic_text() → '요약 + 관심사/행동' 위주 텍스트
#     3순위: CANON_FIELDS 기반 canonize_text()
#     4순위: 전체 JSON dump
#     """
#     # 1) 지정된 임베딩 기준 필드 우선 사용 (ex: semantic_profile_text 등)
#     if EMBED_TEXT_FIELD:
#         primary = item.get(EMBED_TEXT_FIELD)
#         if isinstance(primary, str) and primary.strip():
#             return _truncate_for_embedding(_normalize_text(primary))

#     # 2) semantic 전용 텍스트 조합
#     semantic_text = _build_semantic_text(item)
#     if semantic_text:
#         return _truncate_for_embedding(semantic_text)

#     # 3) fallback: CANON_FIELDS 조합
#     canon = canonize_text(item)
#     if canon:
#         return _truncate_for_embedding(canon)

#     # 4) 그래도 비어 있으면 전체 JSON dump
#     raw_dump = json.dumps(item, ensure_ascii=False)
#     return _truncate_for_embedding(raw_dump)


# def _safe_int(x) -> Optional[int]:
#     try:
#         return int(x)
#     except Exception:
#         try:
#             return int(str(x).strip())
#         except Exception:
#             return None


# def _point_id(item: Dict, text: str) -> str:
#     """
#     Qdrant 포인트의 '안정적(재현 가능한) UUID'를 생성한다.
#     - uuid5(namespace, name) 사용: 같은 입력(name)은 항상 같은 UUID를 만든다.
#     - name(seed) 구성: ID_NS | user_sn | text
#     """
#     user_sn = str(item.get("user_sn") or "").strip()
#     seed = f"{ID_NS}|{user_sn}|{text}"
#     return str(uuid.uuid5(_UUID_NS, seed))


# # ----------------------------------------------------------
# # 평탄화(실제 JSON → flat_item) 유틸
# #   👉 현재 스키마가 이미 flat이라 거의 그대로 사용,
# #      age_int만 보조 필드로 추가
# # ----------------------------------------------------------
# def build_flat_item_from_raw(raw: Dict) -> Dict:
#     """
#     확정된 user profile JSON 1건을 flat dict로 변환.
#     (현재 구조가 이미 flat이므로 거의 그대로 복사)
#     """
#     flat_item = dict(raw)  # 얕은 복사

#     # age_int 보조 필드 (검색/필터용)
#     flat_item["age_int"] = _safe_int(raw.get("age"))

#     return flat_item


# def build_point_from_raw(raw: Dict) -> Tuple[str, str, Dict]:
#     """
#     user profile JSON 1건을 받아서:
#       - flat_item 생성
#       - 임베딩용 text 생성
#       - 안정적인 point_id 생성
#       - Qdrant payload 생성

#     반환:
#       (point_id, embedding_text, payload)
#     """
#     flat_item = build_flat_item_from_raw(raw)
#     text = _build_embedding_text(flat_item)
#     pid = _point_id(flat_item, text)

#     payload: Dict = {
#         "source": "user_profile",
#         **flat_item,  # user_sn, gender, region, devices, full_embedding_text 등 전부 그대로 유지
#         "embedding_version": "kure-v1",
#         "text_version": TEXT_VERSION,
#         "embed_text_field": EMBED_TEXT_FIELD or "semantic_composed",  # ★ 실제 사용 규칙 기록
#         "text_canonical": text,                # 실제 임베딩에 사용된 텍스트
#     }
#     return pid, text, payload


# # ----------------------------------------------------------
# # 메인 배치 임베딩 + Qdrant 업서트 로직
# #   (PG 저장은 여기서 전혀 하지 않는다)
# # ----------------------------------------------------------
# def _flush_batch(
#     ids: List[str],
#     texts: List[str],
#     payloads: List[Dict],
#     collection_name: str,
#     total_counter: List[int],
# ) -> None:
#     """
#     배치 버퍼를 임베딩 → Qdrant upsert까지 처리하고 비우는 함수.
#     total_counter[0] 에 누적 개수 반영.
#     """
#     if not texts:
#         return

#     # 1) 배치 임베딩
#     vecs = embed_batch(texts)

#     # 2) PointStruct 묶기
#     points: List[models.PointStruct] = []
#     for pid, pl, v in zip(ids, payloads, vecs):
#         points.append(models.PointStruct(id=pid, vector=v, payload=pl))

#     # 3) Qdrant upsert
#     upsert_points(points, collection_name=collection_name)

#     total_counter[0] += len(points)
#     print(f"[user_profile_ingest] upserted {len(points)} (total={total_counter[0]})")

#     ids.clear()
#     texts.clear()
#     payloads.clear()


# def ingest_from_items(
#     items: Iterable[Dict],
#     collection_name: Optional[str] = None,
#     batch_size: Optional[int] = None,
# ) -> int:
#     """
#     외부에서 user profile JSON 리스트를 바로 넘겨서
#     임베딩 + Qdrant 업서트만 수행하고 싶을 때 사용하는 함수.

#     - items: 확정된 user profile dict들의 Iterable
#     - 반환: 업서트한 포인트 개수
#     """
#     col = collection_name or QCOLLECTION
#     bs = batch_size or BATCH

#     initialize_qdrant(col)

#     buffer_ids: List[str] = []
#     buffer_texts: List[str] = []
#     buffer_payloads: List[Dict] = []
#     total = [0]  # 리스트로 감싸서 참조로 사용

#     for raw in items:
#         pid, text, payload = build_point_from_raw(raw)

#         buffer_ids.append(pid)
#         buffer_texts.append(text)
#         buffer_payloads.append(payload)

#         if len(buffer_texts) >= bs:
#             _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)

#     _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)
#     print(f"[user_profile_ingest] done. total={total[0]}")
#     return total[0]


# def run() -> None:
#     """
#     1) LLM_JSON_FILE에서 JSON 로드 (리스트/단일 객체 모두 지원)
#     2) ingest_from_items()를 호출하여 임베딩 + Qdrant 업서트 수행

#     여기서는 PG 저장을 전혀 수행하지 않는다.
#        PG insert/update는 별도 워커에서 flat_item을 기준으로 처리하는 구조로 분리.
#     """
#     path = Path(LLM_JSON_FILE)
#     with path.open("r", encoding="utf-8") as f:
#         data = json.load(f)

#     items: List[Dict] = data if isinstance(data, list) else [data]
#     ingest_from_items(items)


# if __name__ == "__main__":
#     run()

from __future__ import annotations
from typing import List, Dict, Iterable, Tuple, Optional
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
# 환경변수 / 상수
# ----------------------------------------------------------
LLM_JSON_FILE = os.getenv(
    "LLM_JSON_FILE",
    "core/json/user_structured.json",  # 필요하면 .env에서 교체
)
QCOLLECTION = os.getenv("QDRANT_COLLECTION", settings.QDRANT_COLLECTION)

# Qdrant point_id 네임스페이스 (환경/용도 구분용 prefix)
ID_NS = os.getenv("POINT_ID_NS", "user_profile")
BATCH = int(os.getenv("EMBED_BATCH", "128"))

# ★ 임베딩 기준 필드
#   - 1단계에서 만들어둔 full_embedding_text 를 기본으로 사용
#   - .env 에 EMBED_TEXT_FIELD 를 지정하면 그것을 우선 사용
DEFAULT_EMBED_TEXT_FIELD = "full_embedding_text"
EMBED_TEXT_FIELD = os.getenv("EMBED_TEXT_FIELD", DEFAULT_EMBED_TEXT_FIELD)

# 텍스트 빌드 규칙 버전 (payload에 기록해서 나중에 추적)
TEXT_VERSION = "v4_user_profile_semantic_full"

# ★ 임베딩 텍스트 길이 제한
#   - 너무 길면 노이즈/성능 이슈 → 앞부분만 사용
MAX_EMBED_TEXT_CHARS = int(os.getenv("EMBED_TEXT_MAX_CHARS", "2000"))

_UUID_NS = uuid.NAMESPACE_URL  # uuid5용 고정 네임스페이스


# ==========================================================
# 필드 그룹
#   - META_FIELDS      : 나이/성별/지역/소득 등 → 주로 PostgreSQL/필터링용
#   - SEMANTIC_FIELDS  : 관심/성향/행동/요약 → 임베딩(semantic search) 핵심
#   - CANON_FIELDS     : 완전 fallback 시 사용 (META + SEMANTIC)
# ==========================================================

# META_FIELDS: 정확 조건 필터(WHERE, GROUP BY)에 쓰고 싶은 인구통계/메타 정보
META_FIELDS = [
    ("age",              "나이"),
    ("gender",           "성별"),
    ("region",           "지역"),
    ("region_detail",    "세부지역"),
    ("marital_status",   "결혼여부"),
    ("children_count",   "자녀수"),
    ("family_size",      "가족수"),
    ("education",        "최종학력"),
    ("occupation",       "직업"),
    ("job_field",        "직무(직업군)"),
    ("personal_income",  "월평균 개인소득"),
    ("household_income", "월평균 가구소득"),
]

# SEMANTIC_FIELDS: "이 사람의 성향/행동/관심"을 표현하는 텍스트 필드
# → fallback / 서브정보로만 사용 (메인은 full_embedding_text)
SEMANTIC_FIELDS = [
    # --- LLM 생성 요약 필드 (있으면 강한 신호로 사용) ---
    ("semantic_profile_text",  "전체 성향 요약"),
    ("llm_interest_hobby",     "관심사/취미 요약"),
    ("llm_consumption_style",  "소비/지출 성향 요약"),
    ("llm_ai_usage_style",     "AI 활용 성향 요약"),
    ("llm_travel_style",       "여행 성향 요약"),
    ("llm_lifestyle_persona",  "라이프스타일/가치관 요약"),

    # --- 설문 답변 label만 평탄화한 필드 ---
    ("poll_answers_flat",      "설문 답변 요약"),

    # --- 기타 성향/행동/보유 자산 ---
    ("devices",                "보유전제품"),
    ("smoking_experience",     "흡연경험"),
    ("e_cig_experience",       "전자담배/가열식 경험"),
    ("smoking_brands",         "흡연 브랜드"),
    ("smoking_etc_text",       "흡연 관련 기타 설명"),
    ("alcohol_types",          "음용경험 술"),
    ("alcohol_etc_text",       "음주 관련 기타 설명"),
]

# fallback 용: META + SEMANTIC 전체
CANON_FIELDS = META_FIELDS + SEMANTIC_FIELDS


# ----------------------------------------------------------
# 유틸 함수들 (텍스트 정규화 / 값 포맷팅)
# ----------------------------------------------------------
def _normalize_text(s: str) -> str:
    """유니코드/공백 정규화 (과한 전처리는 지양)"""
    s = _u_normalize("NFC", s or "")
    return " ".join(s.split())


def _fmt_value(val) -> str:
    """
    값들을 자연어 임베딩에 맞게 문자열로 변환.
    - list  → "a, b, c"
    - dict  → "k1:v1, k2:v2" (키 정렬)
    """
    if val is None or val == "":
        return ""
    if isinstance(val, list):
        joined = ", ".join(map(str, val))
        # 설문 답변 리스트가 너무 길면 앞부분만 사용
        if len(joined) > 400:
            return joined[:400] + " ..."
        return joined
    if isinstance(val, dict):
        joined = ", ".join(f"{k}:{val[k]}" for k in sorted(val.keys()))
        if len(joined) > 400:
            return joined[:400] + " ..."
        return joined
    return str(val)


def canonize_text(item: Dict) -> str:
    """
    완전 fallback 용 canonical 텍스트.
    META + SEMANTIC 모두를 라벨:값 형식으로 나열.
    """
    lines: List[str] = []
    for key, label in CANON_FIELDS:
        v = item.get(key)
        if v is None or v == "":
            continue
        fv = _fmt_value(v)
        if fv:
            lines.append(f"{label}: {fv}")

    text = "\n".join(lines).strip()
    return _normalize_text(text) if text else ""


# ----------------------------------------------------------
# 설문 답변 평탄화: poll_responses_structured → poll_answers_flat
# ----------------------------------------------------------
def _build_poll_answers_flat(flat_item: Dict) -> None:
    """
    poll_responses_structured 구조:

        {
          "질문 텍스트": ["답변1", "답변2"],
          "다른 질문":   ["답변A"],
          ...
        }

    를 받아서 '답변 label'만 모아 하나의 문자열로 만든다.
    """
    prs = flat_item.get("poll_responses_structured")
    if not isinstance(prs, dict):
        return

    answers: List[str] = []
    for v in prs.values():
        if isinstance(v, list):
            answers.extend(map(str, v))
        elif v not in (None, ""):
            answers.append(str(v))

    if not answers:
        return

    joined = ", ".join(answers)
    if len(joined) > 600:  # 너무 길면 잘라서 노이즈 줄이기
        joined = joined[:600] + " ..."
    flat_item["poll_answers_flat"] = joined


# ----------------------------------------------------------
# semantic 텍스트 조합 (fallback 용)
# ----------------------------------------------------------
def _build_semantic_text(item: Dict) -> str:
    """
    임베딩에 들어갈 텍스트를
    '인구통계 요약 + 성향/행동/설문요약' 중심으로 구성.

    ※ EMBED_TEXT_FIELD(기본: full_embedding_text)가 없거나 비어 있을 때만 사용
    """
    lines: List[str] = []

    # 1) 한 줄 요약 (나이/성별/지역)
    age = item.get("age") or item.get("age_int")
    gender = item.get("gender")
    region = item.get("region")

    header_bits: List[str] = []
    if age not in (None, ""):
        header_bits.append(f"{age}세")
    if gender:
        header_bits.append(f"{gender}성" if gender in ("남", "여") else str(gender))
    if region:
        header_bits.append(f"{region} 거주")

    if header_bits:
        lines.append(", ".join(header_bits))

    # 2) 인구통계/직무/소득 간단 요약
    second_bits: List[str] = []
    mar = item.get("marital_status")
    children = item.get("children_count")
    fam = item.get("family_size")
    job = item.get("job_field") or item.get("occupation")
    inc_personal = item.get("personal_income")
    inc_house = item.get("household_income")

    if mar:
        second_bits.append(f"결혼여부: {mar}")
    if children:
        second_bits.append(f"자녀수: {children}")
    if fam:
        second_bits.append(f"가족수: {fam}")
    if job:
        second_bits.append(f"직무/직업: {job}")
    if inc_personal:
        second_bits.append(f"월평균 개인소득: {inc_personal}")
    if inc_house:
        second_bits.append(f"월평균 가구소득: {inc_house}")

    if second_bits:
        lines.append(", ".join(second_bits))

    # 3) LLM 요약 / 설문 답변 / 행동 정보 등
    for key, label in SEMANTIC_FIELDS:
        v = item.get(key)
        if v is None or v == "":
            continue
        fv = _fmt_value(v)
        if not fv:
            continue
        lines.append(f"{label}: {fv}")

    text = "\n".join(lines).strip()
    if not text:
        return ""

    return _normalize_text(text)


def _truncate_for_embedding(text: str) -> str:
    """임베딩 성능/속도를 위해 너무 긴 텍스트는 잘라준다."""
    if len(text) <= MAX_EMBED_TEXT_CHARS:
        return text
    return text[:MAX_EMBED_TEXT_CHARS] + " ..."


def _build_embedding_text(item: Dict) -> str:
    """
    임베딩 텍스트 빌드 규칙 (보조 인덱스용):

    1순위: EMBED_TEXT_FIELD (기본: full_embedding_text)
        - 1단계 파이프라인에서 이미 만든 요약/서술 텍스트

    2순위: _build_semantic_text()
        - META 요약 + SEMANTIC_FIELDS(LLM 요약, poll_answers_flat, 행동)

    3순위: CANON_FIELDS 기반 canonize_text()
        - META + SEMANTIC 라벨:값 나열

    4순위: 전체 JSON dump
        - 정말 아무 정보도 없을 때만 사용
    """
    # 1) 지정된 임베딩 기준 필드 우선 사용
    if EMBED_TEXT_FIELD:
        primary = item.get(EMBED_TEXT_FIELD)
        if isinstance(primary, str) and primary.strip():
            return _truncate_for_embedding(_normalize_text(primary))

    # 2) semantic 전용 텍스트 조합
    semantic_text = _build_semantic_text(item)
    if semantic_text:
        return _truncate_for_embedding(semantic_text)

    # 3) fallback: CANON_FIELDS 조합
    canon = canonize_text(item)
    if canon:
        return _truncate_for_embedding(canon)

    # 4) 그래도 비어 있으면 전체 JSON dump
    raw_dump = json.dumps(item, ensure_ascii=False)
    return _truncate_for_embedding(raw_dump)


def _safe_int(x) -> Optional[int]:
    try:
        return int(x)
    except Exception:
        try:
            return int(str(x).strip())
        except Exception:
            return None


def _point_id(item: Dict, text: str) -> str:
    """
    Qdrant 포인트의 '안정적(재현 가능한) UUID'를 생성한다.
    - uuid5(namespace, name) 사용: 같은 입력(name)은 항상 같은 UUID를 만든다.
    - name(seed) 구성: ID_NS | user_sn | text
    """
    user_sn = str(item.get("user_sn") or item.get("user_id") or "").strip()
    seed = f"{ID_NS}|{user_sn}|{text}"
    return str(uuid.uuid5(_UUID_NS, seed))


# ----------------------------------------------------------
# 평탄화(실제 JSON → flat_item) 유틸
#   👉 현재 스키마(flat) + structured_fields 둘 다 지원
# ----------------------------------------------------------
def build_flat_item_from_raw(raw: Dict) -> Dict:
    """
    user profile JSON 1건을 flat dict로 변환.

    지원 형태:
      1) 네가 보여준 것처럼 이미 flat 인 경우
         - 바로 복사 + age_int, poll_answers_flat 추가
      2) PDF 파이프라인에서 나올 수 있는 형태:
         {
           "user_id": "...",
           "structured_fields": { ... },
           "full_embedding_text": "...",
           ...
         }
         - structured_fields 를 먼저 풀고 나머지 top-level 을 merge
    """
    flat_item: Dict = {}

    # 1) structured_fields 내부 먼저 펼치기 (있을 경우)
    structured = raw.get("structured_fields")
    if isinstance(structured, dict):
        flat_item.update(structured)

    # 2) top-level 필드 병합 (structured_fields 자체는 제외)
    for k, v in raw.items():
        if k == "structured_fields":
            continue
        flat_item[k] = v

    # 3) 보조 필드 추가
    flat_item["age_int"] = _safe_int(flat_item.get("age"))

    # 설문 응답을 기반으로 'poll_answers_flat' 생성
    _build_poll_answers_flat(flat_item)

    return flat_item


def build_point_from_raw(raw: Dict) -> Tuple[str, str, Dict]:
    """
    user profile JSON 1건을 받아서:
      - flat_item 생성
      - 임베딩용 text 생성
      - 안정적인 point_id 생성
      - Qdrant payload 생성

    반환:
      (point_id, embedding_text, payload)
    """
    flat_item = build_flat_item_from_raw(raw)
    text = _build_embedding_text(flat_item)
    pid = _point_id(flat_item, text)

    payload: Dict = {
        "source": "user_profile",
        # PG에서 필터/집계에 쓸 수 있는 메타 필드들
        "user_sn": flat_item.get("user_sn") or flat_item.get("user_id"),
        "gender": flat_item.get("gender"),
        "age": flat_item.get("age_int") or flat_item.get("age"),
        "region": flat_item.get("region"),
        # 나머지 원본/파생 필드는 그대로 유지 (디버깅/탐색/추천 확장용)
        **flat_item,
        "embedding_version": "kure-v1",
        "text_version": TEXT_VERSION,
        # 실제로 어떤 규칙/필드로 임베딩 텍스트를 만들었는지 기록
        "embed_text_field": EMBED_TEXT_FIELD or "semantic_composed",
        "text_canonical": text,  # 실제 임베딩에 사용된 텍스트
    }
    return pid, text, payload


# ----------------------------------------------------------
# 메인 배치 임베딩 + Qdrant 업서트 로직
#   (PG 저장은 여기서 전혀 하지 않는다)
# ----------------------------------------------------------
def _flush_batch(
    ids: List[str],
    texts: List[str],
    payloads: List[Dict],
    collection_name: str,
    total_counter: List[int],
) -> None:
    """
    배치 버퍼를 임베딩 → Qdrant upsert까지 처리하고 비우는 함수.
    total_counter[0] 에 누적 개수 반영.
    """
    if not texts:
        return

    # 1) 배치 임베딩
    vecs = embed_batch(texts)

    # 2) PointStruct 묶기
    points: List[models.PointStruct] = []
    for pid, pl, v in zip(ids, payloads, vecs):
        points.append(models.PointStruct(id=pid, vector=v, payload=pl))

    # 3) Qdrant upsert
    upsert_points(points, collection_name=collection_name)

    total_counter[0] += len(points)
    print(f"[user_profile_ingest] upserted {len(points)} (total={total_counter[0]})")

    ids.clear()
    texts.clear()
    payloads.clear()


def ingest_from_items(
    items: Iterable[Dict],
    collection_name: Optional[str] = None,
    batch_size: Optional[int] = None,
) -> int:
    """
    외부에서 user profile JSON 리스트를 바로 넘겨서
    임베딩 + Qdrant 업서트만 수행하고 싶을 때 사용하는 함수.

    - items: 확정된 user profile dict들의 Iterable
    - 반환: 업서트한 포인트 개수
    """
    col = collection_name or QCOLLECTION
    bs = batch_size or BATCH

    initialize_qdrant(col)

    buffer_ids: List[str] = []
    buffer_texts: List[str] = []
    buffer_payloads: List[Dict] = []
    total = [0]  # 리스트로 감싸서 참조로 사용

    for raw in items:
        pid, text, payload = build_point_from_raw(raw)

        buffer_ids.append(pid)
        buffer_texts.append(text)
        buffer_payloads.append(payload)

        if len(buffer_texts) >= bs:
            _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)

    _flush_batch(buffer_ids, buffer_texts, buffer_payloads, col, total)
    print(f"[user_profile_ingest] done. total={total[0]}")
    return total[0]


def run() -> None:
    """
    1) LLM_JSON_FILE에서 JSON 로드 (리스트/단일 객체 모두 지원)
    2) ingest_from_items()를 호출하여 임베딩 + Qdrant 업서트 수행

    여기서는 PG 저장을 전혀 수행하지 않는다.
    PG insert/update는 별도 워커에서 flat_item을 기준으로 처리하는 구조로 분리.
    """
    path = Path(LLM_JSON_FILE)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    items: List[Dict] = data if isinstance(data, list) else [data]
    ingest_from_items(items)


if __name__ == "__main__":
    run()
