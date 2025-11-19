"""
로컬 FastAPI 서버 - 외부 접근 가능
Mac에서 실행하여 외부 API로 결과 POST
Claude API 사용
✨ 다양한 집계 타입 지원 + 자연어 답변 생성
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, Union
import uvicorn
import torch
import httpx
from sentence_transformers import SentenceTransformer
from production_service import ProductionRAGService
from response_generator import ProductionResponseGenerator  # ← Claude API 버전!
from datetime import datetime
import os
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

# FastAPI 앱 초기화
app = FastAPI(
    title="자연어 쿼리 API (로컬)",
    description="로컬에서 실행, 결과를 외부 API로 POST (Claude API)",
    version="2.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 전역 서비스 인스턴스
service: Optional[ProductionRAGService] = None
generator: Optional[ProductionResponseGenerator] = None

# 외부 API 설정
EXTERNAL_API_CONFIG = {
    "post_result_url": "https://your-external-api.com/post-result",
    "timeout": 30,
}

# ===== Request/Response 모델 =====

class QueryRequest(BaseModel):
    """쿼리 요청"""
    question: str = Field(..., description="자연어 질문")

class QueryResponse(BaseModel):
    """쿼리 응답 - 다양한 집계 타입 + 자연어 답변 지원"""
    question: str = Field(description="원본 질문")
    aggregation_type: str = Field(default="count", description="집계 타입: count, avg, max, min, sum")
    value: Union[int, float] = Field(description="결과 값")
    unit: str = Field(default="", description="단위: 명, 만원, 등")
    answer: str = Field(description="자연어 답변")
    success: bool = Field(description="성공 여부")
    execution_time: float = Field(description="실행 시간 (초)")
    error: Optional[str] = Field(None, description="에러 메시지")
    
    # 하위 호환성을 위한 property
    @property
    def user_count(self) -> int:
        """하위 호환: user_count로도 접근 가능"""
        return int(self.value) if self.aggregation_type == "count" else 0

# ===== 서버 시작 시 초기화 =====

@app.on_event("startup")
async def startup_event():
    """서버 시작 시 서비스 초기화"""
    global service, generator
    
    print("\n" + "="*60)
    print("FastAPI 로컬 서버 초기화 시작 (Claude API + 자연어 답변)")
    print("="*60)
    
    # API 키 로드 (Claude만 사용!)
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    
    if not ANTHROPIC_API_KEY:
        print("❌ ANTHROPIC_API_KEY가 .env 파일에 없습니다!")
        raise ValueError("ANTHROPIC_API_KEY is required")
    
    DB_CONFIG = {
        "host": "34.158.214.163",
        "port": 5432,
        "database": "precapstone",
        "user": "myuser",
        "password": "pre_capstone1234!"
    }

    QDRANT_CONFIG = {
        "use_memory": False,
        "host": "https://723a74de-e953-4166-bd6e-21214b4aae98.us-west-1-0.aws.cloud.qdrant.io",
        "api_key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0._DA8AvR4kAcKK97P3QWoeB8sYiLT0Jjbdvq3NmPyO2Q",
    }

    # 임베딩 모델 로드
    MODEL_NAME = 'nlpai-lab/KURE-v1'
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    
    print(f"\n임베딩 모델 로드 중... ({device})")
    embedding_model = SentenceTransformer(MODEL_NAME, device=device)
    print("✅ 모델 로드 완료")
    
    # ProductionRAGService 초기화
    try:
        service = ProductionRAGService(
            anthropic_api_key=ANTHROPIC_API_KEY,
            embedding_model=embedding_model,
            db_config=DB_CONFIG,
            qdrant_config=QDRANT_CONFIG
        )
        print("✅ ProductionRAGService 초기화 완료")
    except Exception as e:
        print(f"❌ ProductionRAGService 초기화 실패: {e}")
        raise
    
    # ✅ Response Generator 초기화 (Claude API 사용!)
    try:
        generator = ProductionResponseGenerator(
            anthropic_api_key=ANTHROPIC_API_KEY,  # ← Claude API 키 재사용
            use_llm=True
        )
        print("✅ Response Generator 초기화 완료 (Claude LLM 모드)")
    except Exception as e:
        print(f"⚠️  Response Generator 초기화 실패, 템플릿 모드로 전환: {e}")
        generator = ProductionResponseGenerator(use_llm=False)
    
    print("\n✅ FastAPI 로컬 서버 초기화 완료")
    print(f"로컬 URL: http://localhost:8000")
    print(f"외부 POST URL: {EXTERNAL_API_CONFIG.get('post_result_url')}")
    print("="*60 + "\n")

# ===== 외부 API POST 함수 =====

async def post_result_to_external_api(query: str, value: Union[int, float], unit: str, answer: str) -> bool:
    """외부 API로 결과 POST"""
    try:
        result_data = {
            "query": query,
            "value": value,
            "unit": unit,
            "answer": answer,
            "timestamp": datetime.now().isoformat()
        }
        
        print(f"\n📤 외부 API로 결과 전송 중...")
        print(f"   URL: {EXTERNAL_API_CONFIG['post_result_url']}")
        print(f"   Data: {result_data}")
        
        async with httpx.AsyncClient(timeout=EXTERNAL_API_CONFIG["timeout"]) as client:
            response = await client.post(
                EXTERNAL_API_CONFIG["post_result_url"],
                json=result_data
            )
            response.raise_for_status()
            
            print(f"✅ 결과 전송 성공!")
            return True
            
    except Exception as e:
        print(f"❌ 외부 API POST 실패: {e}")
        return False

# ===== API 엔드포인트 =====

@app.get("/", tags=["Root"])
async def root():
    """루트 엔드포인트"""
    return {
        "service": "자연어 쿼리 API (로컬)",
        "version": "2.0.0",
        "llm": "Claude API (Sonnet + Haiku)",
        "status": "running",
        "features": ["집계 타입 지원", "자연어 답변 생성"],
        "supported_aggregations": ["count", "avg", "max", "min", "sum"],
        "endpoints": {
            "query": "POST /query - 쿼리 실행 + 자연어 답변 + 외부 API 전송",
            "query_only": "POST /query/no-post - 쿼리만 실행 (외부 전송 안 함)",
            "health": "GET /health - 서비스 상태 확인"
        }
    }

@app.get("/health", tags=["Health"])
async def health_check():
    """헬스체크"""
    if service is None or generator is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return {
        "status": "healthy",
        "message": "Service operational",
        "rag_service": "ready",
        "response_generator": "ready",
        "llm": "Claude API Only"
    }

@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_and_post(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    쿼리 실행 후 자연어 답변 생성 및 외부 API로 POST
    """
    if service is None or generator is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    question = request.question
    start_time = datetime.now()
    
    try:
        # 1. DB 쿼리 실행
        result = service.query(
            question=question,
            return_sql=False,
            execute_query=True
        )
        
        if result.get("error"):
            raise Exception(result["error"])
        
        db_result = result["result"]
        
        # 2. 집계 타입 지원 확인
        if "aggregation_type" in result and "value" in db_result:
            aggregation_type = result.get("aggregation_type", "count")
            value = db_result.get("value", 0)
            unit = db_result.get("unit", "명")
        else:
            aggregation_type = "count"
            value = db_result.get("user_count", 0)
            unit = "명"
        
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # 3. 자연어 답변 생성
        answer_input = {
            "question": question,
            "aggregation_type": aggregation_type,
            "value": value,
            "unit": unit,
            "success": True,
            "execution_time": execution_time
        }
        
        answer_result = generator.add_answer(answer_input)
        answer = answer_result.get("answer", f"결과: {value}{unit}")
        
        print(f"✅ 결과: {value}{unit} (집계: {aggregation_type})")
        print(f"💬 답변: {answer}")
        
        # 4. 결과를 외부 API로 POST (백그라운드)
        background_tasks.add_task(
            post_result_to_external_api, 
            question, 
            value, 
            unit, 
            answer
        )
        
        return QueryResponse(
            question=question,
            aggregation_type=aggregation_type,
            value=value,
            unit=unit,
            answer=answer,
            success=True,
            execution_time=execution_time,
            error=None
        )
        
    except Exception as e:
        print(f"❌ 쿼리 실행 실패: {e}")
        return QueryResponse(
            question=question,
            aggregation_type="count",
            value=0,
            unit="",
            answer=f"죄송합니다. '{question}' 질문 처리 중 오류가 발생했습니다.",
            success=False,
            execution_time=(datetime.now() - start_time).total_seconds(),
            error=str(e)
        )

@app.post("/query/no-post", response_model=QueryResponse, tags=["Query"])
async def query_only(request: QueryRequest):
    """쿼리만 실행 (외부 API 전송 안 함)"""
    if service is None or generator is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    question = request.question
    start_time = datetime.now()
    
    try:
        # 1. DB 쿼리 실행
        result = service.query(
            question=question,
            return_sql=False,
            execute_query=True
        )
        
        if result.get("error"):
            raise Exception(result["error"])
        
        db_result = result["result"]
        
        # 2. 집계 타입 지원 확인
        if "aggregation_type" in result and "value" in db_result:
            aggregation_type = result.get("aggregation_type", "count")
            value = db_result.get("value", 0)
            unit = db_result.get("unit", "명")
        else:
            aggregation_type = "count"
            value = db_result.get("user_count", 0)
            unit = "명"
        
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # 3. 자연어 답변 생성
        answer_input = {
            "question": question,
            "aggregation_type": aggregation_type,
            "value": value,
            "unit": unit,
            "success": True,
            "execution_time": execution_time
        }
        
        answer_result = generator.add_answer(answer_input)
        answer = answer_result.get("answer", f"결과: {value}{unit}")
        
        return QueryResponse(
            question=question,
            aggregation_type=aggregation_type,
            value=value,
            unit=unit,
            answer=answer,
            success=True,
            execution_time=execution_time,
            error=None
        )
        
    except Exception as e:
        return QueryResponse(
            question=question,
            aggregation_type="count",
            value=0,
            unit="",
            answer=f"죄송합니다. '{question}' 질문 처리 중 오류가 발생했습니다.",
            success=False,
            execution_time=(datetime.now() - start_time).total_seconds(),
            error=str(e)
        )

@app.post("/config/external-api", tags=["Configuration"])
async def update_external_api_config(post_result_url: str):
    """외부 API URL 설정 변경"""
    global EXTERNAL_API_CONFIG
    
    EXTERNAL_API_CONFIG["post_result_url"] = post_result_url
    
    return {
        "message": "Configuration updated",
        "post_result_url": post_result_url
    }

# ===== 실행 =====

if __name__ == "__main__":
    print("\n" + "="*60)
    print("FastAPI 로컬 서버 시작 (Claude API Only)")
    print("="*60)
    print("로컬 URL: http://localhost:8000")
    print("API 문서: http://localhost:8000/docs")
    
    print("\n테스트:")
    print("  curl -X POST http://localhost:8000/query/no-post \\")
    print("    -H 'Content-Type: application/json' \\")
    print("    -d '{\"question\": \"20대 남성중 커피머신 사용한 수\"}'")
    print("="*60 + "\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )