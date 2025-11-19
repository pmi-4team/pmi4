from qdrant_client import QdrantClient, models
from core.config import settings

try:
    client = QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
        timeout=120.0,
    )
    print("Qdrant Cloud에 성공적으로 연결됐습니다.")
except Exception as e:
    print(f"Qdrant Cloud 연결에 실패했습니다: {e}")

VECTOR_SIZE = 1024
DISTANCE_METRIC = models.Distance.COSINE

def _ensure_payload_indexes(collection_name: str):
    """컬렉션 존재 여부와 상관없이 필요한 인덱스들을 항상 보장"""
    indexes = [
        # 공통 메타
        ("category", models.PayloadSchemaType.KEYWORD),
        ("source",   models.PayloadSchemaType.KEYWORD),
        ("user_sn",  models.PayloadSchemaType.KEYWORD), 
        
        # 현재 이미 사용 중인 필터
        ("region",   models.PayloadSchemaType.KEYWORD),  
        ("gender",   models.PayloadSchemaType.KEYWORD),
        ("age_int",  models.PayloadSchemaType.INTEGER),

        # 앞으로 필터 가능성이 높은 필드들
        ("job_field",        models.PayloadSchemaType.KEYWORD),
        ("personal_income",  models.PayloadSchemaType.KEYWORD),
        ("household_income", models.PayloadSchemaType.KEYWORD),
        ("has_car",          models.PayloadSchemaType.KEYWORD),
        ("smoking_experience", models.PayloadSchemaType.KEYWORD),
        ("alcohol_types",      models.PayloadSchemaType.KEYWORD),
        # 필요하면 추가 인덱스
        # ("request_id", models.PayloadSchemaType.KEYWORD),
        # ("pg_id",      models.PayloadSchemaType.INTEGER),
    ]
    for field_name, schema in indexes:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema,
            )
            print(f"Payload Index 생성: {field_name}")
        except Exception:
            # 이미 있거나 생성 불가한 경우(예: 타입 상충)엔 조용히 패스
            pass

def initialize_qdrant(collection_name: str = settings.QDRANT_COLLECTION):
    """컬렉션과 인덱스 존재 보장"""
    try:
        client.get_collection(collection_name=collection_name)
        print(f"Collection '{collection_name}'이 이미 존재합니다.")
    except Exception:
        print(f"Collection '{collection_name}'을 찾을 수 없어 새로 생성합니다.")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=DISTANCE_METRIC
            )
        )
        print("Collection 생성 완료")

    # 항상 인덱스 보장
    print("Payload Index 보장 중...")
    _ensure_payload_indexes(collection_name)
    print("Payload Index 보장 완료")

def get_collection_info(collection_name: str = settings.QDRANT_COLLECTION):
    return client.get_collection(collection_name=collection_name)

def delete_collection(collection_name: str = settings.QDRANT_COLLECTION):
    return client.delete_collection(collection_name=collection_name)

def scroll_points(collection_name: str,
                  flt: models.Filter | dict | None = None,
                  limit: int = 100,
                  with_payload: bool = True,
                  with_vectors: bool = False):
    """필터 스크롤 편의 함수"""
    points, next_offset = client.scroll(
        collection_name=collection_name,
        scroll_filter=flt,
        limit=limit,
        with_payload=with_payload,
        with_vectors=with_vectors,
    )
    return points, next_offset

def upsert_points(points: list[models.PointStruct],
                  collection_name: str = settings.QDRANT_COLLECTION):
    client.upsert(
        collection_name=collection_name,
        points=points,
        wait=True,
    )

def search_points(query_vector: list[float],
                  filters: models.Filter | dict | None = None,
                  top_k: int = 5,
                  collection_name: str = settings.QDRANT_COLLECTION):
    return client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=filters,
        limit=top_k
    ).points

