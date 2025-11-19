from __future__ import annotations
from typing import List, Iterable, Optional
from sentence_transformers import SentenceTransformer
import threading

# 모델 로드를 한 번만 수행하기 위한 락
__model_lock = threading.Lock()
__model: Optional[SentenceTransformer] = None

def _get_model() -> SentenceTransformer:
    """
    내부용: 전역 모델을 lazy-init으로 한 번만 로드.
    """
    global __model
    if __model is None:
        with __model_lock:
            if __model is None:
                m = SentenceTransformer("nlpai-lab/KURE-v1")
                # 긴 입력이 잘리는 문제를 줄이기 위한 설정(필요 시 조정)
                # KURE 계열 max_seq_length 기본은 256~512 수준일 수 있음
                # 너희 데이터 길이에 맞게 256/384/512 등으로 조정 가능
                m.max_seq_length = 256
                __model = m
    return __model

# 단건 임베딩
def embed_one(text: str) -> List[float]:
    """
    단일 텍스트를 1024차원 임베딩으로 변환.
    코사인 유사도 사용을 가정하므로 정규화(normalize_embeddings=True) 적용.
    """
    model = _get_model()
    vec = model.encode([text], normalize_embeddings=True)[0]
    return vec.tolist()

# 배치 임베딩
def embed_batch(texts: Iterable[str]) -> List[List[float]]:
    """
    여러 텍스트를 배치로 임베딩.
    - 입력: Iterable[str]
    - 출력: List[List[float]] (각각 1024차원)
    """
    texts_list = list(texts)
    if not texts_list:
        return []
    model = _get_model()
    vecs = model.encode(texts_list, normalize_embeddings=True)
    # sentence-transformers는 ndarray 반환 → Python list로 변환
    return [v.tolist() for v in vecs]

# 선택: 길이 파라미터/디바이스 변경 헬퍼 (필요할 때만 사용)
def configure(max_seq_length: Optional[int] = None, device: Optional[str] = None) -> None:
    """
    런타임에 임베더 설정을 조정하고 싶을 때 사용.
    예) configure(max_seq_length=384, device='cuda')
    """
    model = _get_model()
    if max_seq_length is not None:
        model.max_seq_length = int(max_seq_length)
    if device is not None:
        model.to(device)
