"""
[프로덕션 서비스] 다양한 집계 타입 지원 버전
- COUNT: 몇 명?
- AVG: 평균은?
- MAX/MIN: 최대/최소는?
- SUM: 합계는?
- DISTRIBUTION: 분포는?
"""
import json
import os
from typing import Dict, List, Optional, Any
import torch 
from dotenv import load_dotenv

os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GRPC_TRACE'] = ''

load_dotenv()

from sentence_transformers import SentenceTransformer
from anthropic import Anthropic
from qdrant_client import QdrantClient
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime

class ProductionRAGService:
    """
    다양한 집계 타입을 지원하는 RAG 서비스
    """
    
    POLL_OPTIONS_INDEX = "poll_options_index_collection"
    PROFILE_OPTIONS_INDEX = "profile_options_index_collection"

    def __init__(
        self, 
        anthropic_api_key: str, 
        embedding_model: SentenceTransformer,
        db_config: Dict[str, str],
        qdrant_config: Dict[str, Any]
    ):
        print("[프로덕션 RAG Service] 초기화 시작 (다양한 집계 지원)...")
        
        self.embedding_model = embedding_model
        self.db_config = db_config
        
        self._test_db_connection()
        self._init_qdrant_client(qdrant_config)
        self._setup_claude(anthropic_api_key)
        
        print("[프로덕션 RAG Service] 초기화 완료\n")

    def _test_db_connection(self):
        """PostgreSQL 연결 테스트"""
        try:
            conn = psycopg2.connect(**self.db_config)
            cursor = conn.cursor()
            cursor.execute("SELECT version();")
            version = cursor.fetchone()
            print(f"   ✅ PostgreSQL 연결 성공")
            cursor.close()
            conn.close()
        except Exception as e:
            print(f"   ❌ PostgreSQL 연결 실패: {e}")
            raise

    def _init_qdrant_client(self, config: Dict[str, Any]):
        """Qdrant 클라이언트 초기화"""
        try:
            if config.get("use_memory", False):
                self.index_client = QdrantClient(location=":memory:")
                print("   ✅ Qdrant 인메모리 모드 초기화")
            elif config.get("api_key"):
                self.index_client = QdrantClient(
                    url=config["host"],
                    api_key=config["api_key"]
                )
                print(f"   ✅ Qdrant Cloud 연결 성공")
            else:
                host = config.get("host", "localhost")
                port = config.get("port", 6333)
                self.index_client = QdrantClient(host=host, port=port)
                print(f"   ✅ Qdrant 로컬 서버 연결")
            
            collections = self.index_client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            if self.POLL_OPTIONS_INDEX in collection_names:
                print(f"   ✅ '{self.POLL_OPTIONS_INDEX}' 컬렉션 확인")
            if self.PROFILE_OPTIONS_INDEX in collection_names:
                print(f"   ✅ '{self.PROFILE_OPTIONS_INDEX}' 컬렉션 확인")
            
        except Exception as e:
            print(f"   ❌ Qdrant 초기화 실패: {e}")
            raise

    def _setup_claude(self, api_key: str):
        """Claude 모델 설정"""
        try:
            self.client = Anthropic(api_key=api_key)
            print("   ✅ Anthropic API 설정 완료")
        except Exception as e:
            print(f"   ❌ Anthropic API 키 설정 실패: {e}")
            raise

    def query(self, question: str, return_sql: bool = False, execute_query: bool = True) -> Dict[str, Any]:
        """자연어 질문을 받아서 처리하고 결과 반환"""
        start_time = datetime.now()
        
        print("\n" + "="*70)
        print("🔍 쿼리 처리 시작")
        print("="*70)
        print(f"질문: {question}\n")
        
        # 1단계: 키워드 + 집계 타입 추출
        print("📋 [1단계] 키워드 및 집계 타입 추출 (Claude Sonnet)")
        print("-"*70)
        keywords = self._extract_keywords_and_aggregation(question)
        
        aggregation_type = keywords.get('aggregation_type', 'count')
        target_field = keywords.get('target_field', None)
        
        print(f"✅ 집계 타입: {aggregation_type}")
        if target_field:
            print(f"✅ 대상 필드: {target_field}")
        print(f"✅ 정형 필터: {json.dumps(keywords.get('structured_filters', {}), ensure_ascii=False)}")
        print(f"✅ 비정형 키워드: {json.dumps(keywords.get('unstructured_keywords', {}), ensure_ascii=False)}\n")
        
        # 2-3단계: RAG 검색
        print("🔎 [2-3단계] RAG 검색")
        print("-"*70)
        rag_results = self._search_unstructured_fields(keywords.get('unstructured_keywords', {}))
        poll_contexts = self._search_poll_fields(question, keywords.get('poll_keywords', ''))
        print()
        
        # 4단계: 쿼리 플랜 생성
        print("📝 [4단계] 쿼리 플랜 생성")
        print("-"*70)
        query_plan = self._build_query_plan(keywords, rag_results, poll_contexts, aggregation_type, target_field)
        print(json.dumps(query_plan, indent=2, ensure_ascii=False))
        print()
        
        result = {
            "query_plan": query_plan,
            "execution_time": (datetime.now() - start_time).total_seconds()
        }
        
        # 5단계: SQL 생성
        print("🔧 [5단계] SQL 쿼리 생성 (Claude Haiku)")
        print("-"*70)
        if return_sql or execute_query:
            sql_result = self._generate_sql_with_llm(query_plan)
            sql_query = sql_result["sql"]
            
            print(f"생성된 SQL:")
            print("-"*70)
            print(sql_query)
            print("-"*70)
            print()
            
            if return_sql:
                result["sql"] = sql_query
        
        # 6단계: DB 쿼리 실행
        if execute_query:
            print("💾 [6단계] 데이터베이스 실행")
            print("-"*70)
            try:
                db_result = self._execute_query(sql_query, aggregation_type)
                result["result"] = db_result
                result["aggregation_type"] = aggregation_type
                result["execution_time"] = (datetime.now() - start_time).total_seconds()
                
                if db_result["success"]:
                    # 집계 타입에 따라 다른 출력
                    if aggregation_type == "count":
                        print(f"✅ 쿼리 성공: {db_result['value']}명")
                    elif aggregation_type in ["avg", "average"]:
                        print(f"✅ 쿼리 성공: 평균 {db_result['value']}{db_result.get('unit', '')}")
                    elif aggregation_type in ["max", "min"]:
                        print(f"✅ 쿼리 성공: {aggregation_type.upper()} {db_result['value']}{db_result.get('unit', '')}")
                    elif aggregation_type == "sum":
                        print(f"✅ 쿼리 성공: 합계 {db_result['value']}{db_result.get('unit', '')}")
                    else:
                        print(f"✅ 쿼리 성공: {db_result['value']}")
                else:
                    print(f"❌ 쿼리 실패: {db_result.get('error', 'Unknown error')}")
            except Exception as e:
                result["error"] = str(e)
                result["result"] = None
                print(f"❌ 실행 오류: {e}")
        
        print("\n" + "="*70)
        print(f"⏱️  총 실행 시간: {result['execution_time']:.3f}초")
        print("="*70 + "\n")
        
        return result

    def _extract_keywords_and_aggregation(self, question: str) -> Dict:
        """키워드 + 집계 타입 추출"""
        
        keyword_prompt = f"""사용자 질문에서 필터 정보와 집계 타입을 추출하세요.

## 집계 타입 판단:
- "몇 명", "수", "인원" → aggregation_type: "count"
- "평균", "평균적으로" → aggregation_type: "avg", target_field: 추출 (예: personal_income)
- "최대", "가장 많이", "최고" → aggregation_type: "max", target_field: 추출
- "최소", "가장 적게", "최저" → aggregation_type: "min", target_field: 추출
- "합계", "총", "전체" (금액/수량) → aggregation_type: "sum", target_field: 추출
- "분포", "비율" → aggregation_type: "distribution", target_field: 추출

## 대상 필드 (target_field):
집계를 수행할 필드를 추출하세요.
- "평균 월 소득" → target_field: "personal_income"
- "평균 가구 소득" → target_field: "household_income"
- "가장 많이 사용하는 앱" → target_field: "poll" (설문 응답)

## 정형 필드 (structured_filters):
- 나이: "20대", "30대", "40대", "50대", "60대"
- 성별: "남성" → "남", "여성" → "여" (중요!)
- 지역: 지역명 그대로

## 비정형 키워드 (unstructured_keywords):
(이전과 동일)

## 설문 키워드 (poll_keywords):
(이전과 동일)

질문: {question}

다음 JSON 형식으로 응답:
{{
  "aggregation_type": "count" | "avg" | "max" | "min" | "sum" | "distribution",
  "target_field": "필드명 또는 null",
  "structured_filters": {{}},
  "unstructured_keywords": {{}},
  "poll_keywords": ""
}}

예시:
질문: "20대 여성의 평균 월 소득은?"
{{
  "aggregation_type": "avg",
  "target_field": "personal_income",
  "structured_filters": {{"age": "20대", "gender": "여"}},
  "unstructured_keywords": {{}},
  "poll_keywords": ""
}}

질문: "30대 남성은 몇 명?"
{{
  "aggregation_type": "count",
  "target_field": null,
  "structured_filters": {{"age": "30대", "gender": "남"}},
  "unstructured_keywords": {{}},
  "poll_keywords": ""
}}

반드시 유효한 JSON 형식으로만 응답하세요.
"""
        
        try:
            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=2000,
                messages=[{"role": "user", "content": keyword_prompt}]
            )
            
            response_text = response.content[0].text.strip()
            
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()
            
            keywords = json.loads(response_text)
            
            # 기본값 설정
            if 'aggregation_type' not in keywords:
                keywords['aggregation_type'] = 'count'
            
            # null 값 필터링
            if 'structured_filters' in keywords:
                keywords['structured_filters'] = {
                    k: v for k, v in keywords['structured_filters'].items() 
                    if v and v != 'null' and v != ''
                }
            
            if 'unstructured_keywords' in keywords:
                keywords['unstructured_keywords'] = {
                    k: v for k, v in keywords['unstructured_keywords'].items()
                    if v and v != 'null' and v != ''
                }
            
            return keywords
            
        except Exception as e:
            print(f"   ❌ 키워드 추출 실패: {e}")
            return {
                "aggregation_type": "count",
                "target_field": None,
                "structured_filters": {},
                "unstructured_keywords": {}
            }

    def _search_unstructured_fields(self, keywords: Dict) -> Dict:
        """비정형 필드 RAG 검색"""
        rag_results = {}
        
        for field_name, keyword in keywords.items():
            if not keyword:
                continue
            
            matched_value = self._search_profile_rag(keyword, field_name)
            if matched_value:
                rag_results[field_name] = matched_value
            else:
                rag_results[field_name] = keyword
        
        return rag_results

    def _search_profile_rag(self, keyword: str, field_name: str) -> Optional[str]:
        """특정 필드에서 RAG 검색"""
        try:
            query_text = f"{field_name} {keyword}"
            query_vector = self.embedding_model.encode(query_text).tolist()
            
            search_results = self.index_client.query_points(
                collection_name=self.PROFILE_OPTIONS_INDEX,
                query=query_vector,
                limit=10,
                score_threshold=0.5
            ).points
            
            if not search_results:
                return None
            
            for result in search_results:
                payload = result.payload
                if payload.get("field_name") == field_name:
                    return payload.get("option_text")
            
            return None
            
        except Exception as e:
            return None

    def _search_poll_fields(self, question: str, poll_keyword: str) -> List[Dict]:
        """설문 RAG 검색"""
        search_text = poll_keyword if poll_keyword else question
        
        try:
            query_vector = self.embedding_model.encode(search_text).tolist()
            
            search_results = self.index_client.query_points(
                collection_name=self.POLL_OPTIONS_INDEX,
                query=query_vector,
                limit=5,
                score_threshold=0.5
            ).points
            
            if not search_results:
                return []
            
            results = []
            for result in search_results:
                payload = result.payload
                question_key = payload.get("question_key")
                answer_value = payload.get("answer_value")
                
                if question_key and answer_value:
                    results.append({
                        "question_key": question_key,
                        "answer_value": answer_value,
                    })
                    break
            
            return results
            
        except Exception as e:
            return []

    def _build_query_plan(self, keywords: Dict, rag_results: Dict, poll_contexts: List, 
                         aggregation_type: str, target_field: Optional[str]) -> Dict:
        """최종 쿼리 플랜 조합"""
        final_filters = {**keywords.get('structured_filters', {}), **rag_results}
        
        return {
            "query_type": "aggregation",
            "aggregation": {
                "type": aggregation_type,
                "target_field": target_field
            },
            "filters": final_filters,
            "poll_responses": [
                {"question": ctx["question_key"], "answer": ctx["answer_value"]}
                for ctx in poll_contexts
            ]
        }

    def _generate_sql_with_llm(self, query_plan: Dict) -> Dict[str, str]:
        """Claude로 SQL 쿼리 생성"""
        
        aggregation_type = query_plan.get("aggregation", {}).get("type", "count")
        target_field = query_plan.get("aggregation", {}).get("target_field")
        
        sql_prompt = f"""다음 쿼리 플랜을 PostgreSQL 쿼리로 변환하세요.

## ⚠️ 중요: 데이터베이스 스키마

✅ 사용할 테이블: user_structured (별칭: u)
컬럼 구조:
- user_sn (text, PK)
- gender (text): '남' 또는 '여' ⚠️ 'M'/'F' 아님!
- birth_date (date): 생년월일
- age (numeric): 나이 (이미 계산되어 있음!)
- region (text): 지역 (예: "경기", "서울")
- region_detail (text): 상세 지역
- personal_income (text): 개인 소득 (예: "월 500~599만원")
- household_income (text): 가구 소득
- children_count (text): 자녀 수
- family_size (text): 가족 수 (예: "3명", "4명")
- education (text): 학력
- occupation (text): 직업
- job_field (text): 직무
- phone_brand (text): 휴대폰 브랜드
- phone_model (text): 휴대폰 모델
- has_car (text): 차량 보유 여부
- car_brand (text): 차량 브랜드
- car_model (text): 차량 모델
- devices (array): 보유 기기 목록
- marital_status (text): 결혼 여부

❌ users 테이블은 사용하지 마세요! (user_sn, gender만 있음)

## 테이블 관계:

1. user_structured (u) ← 메인 테이블
2. user_poll_responses (upr)
   - user_sn, poll_id, chosen_option_id
3. poll_options (po)
   - option_id, poll_id, option_text
4. user_profile_answers (upa)
   - user_sn, question_id, answer_value

## 필터 작성 규칙:

나이 필터:
- 20대: u.age BETWEEN 20 AND 29
- 30대: u.age BETWEEN 30 AND 39
- 40대: u.age BETWEEN 40 AND 49
- 50대: u.age BETWEEN 50 AND 59
- 60대: u.age BETWEEN 60 AND 69

성별 필터:
- 남성: u.gender = '남'
- 여성: u.gender = '여'
⚠️ 'M', 'F' 절대 사용 금지!

지역 필터:
- u.region = '경기'
- u.region_detail = '성남시'

## 집계 타입: {aggregation_type}
{f"## 대상 필드: {target_field}" if target_field else ""}

## 쿼리 플랜:
{json.dumps(query_plan, indent=2, ensure_ascii=False)}

## SQL 작성 예시:

예시 1: "20대 남성은 몇 명?"
```sql
SELECT COUNT(DISTINCT u.user_sn) as value 
FROM user_structured u
WHERE u.gender = '남' 
  AND u.age BETWEEN 20 AND 29;
```

예시 2: "30대 여성 중 커피머신 사용자는?"
```sql
SELECT COUNT(DISTINCT u.user_sn) as value 
FROM user_structured u
JOIN user_poll_responses upr ON u.user_sn = upr.user_sn
JOIN poll_options po ON upr.chosen_option_id = po.option_id
WHERE u.gender = '여' 
  AND u.age BETWEEN 30 AND 39
  AND po.option_text LIKE '%커피머신%';
```

예시 3: "경기 거주 40대의 평균 개인 소득은?"
```sql
SELECT AVG(
  CASE 
    WHEN u.personal_income LIKE '%100~199%' THEN 150
    WHEN u.personal_income LIKE '%200~299%' THEN 250
    WHEN u.personal_income LIKE '%300~399%' THEN 350
    WHEN u.personal_income LIKE '%400~499%' THEN 450
    WHEN u.personal_income LIKE '%500~599%' THEN 550
    WHEN u.personal_income LIKE '%600~699%' THEN 650
    WHEN u.personal_income LIKE '%700~799%' THEN 750
    WHEN u.personal_income LIKE '%800~899%' THEN 850
    WHEN u.personal_income LIKE '%900~999%' THEN 950
    WHEN u.personal_income LIKE '%1000만원 이상%' THEN 1000
  END
) as value
FROM user_structured u
WHERE u.region = '경기' 
  AND u.age BETWEEN 40 AND 49
  AND u.personal_income IS NOT NULL;
```

## 중요 규칙:
1. FROM 절: user_structured u (users 절대 사용 금지!)
2. 성별: '남' 또는 '여' ('M'/'F' 절대 사용 금지!)
3. 나이: u.age 컬럼 직접 사용 (이미 계산되어 있음!)
4. 설문 테이블: user_poll_responses (별칭: upr)
5. value 컬럼으로 결과 반환
6. u.age_group 같은 컬럼 절대 사용 금지!

다음 JSON 형식으로 응답:
{{
  "sql": "생성된 SQL 쿼리",
  "explanation": "설명"
}}

반드시 유효한 JSON 형식으로만 응답하세요.
"""
        
        try:
            response = self.client.messages.create(
                model="claude-3-5-haiku-20241022",
                max_tokens=2000,
                messages=[{"role": "user", "content": sql_prompt}]
            )
            
            response_text = response.content[0].text.strip()
            
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()
            
            result = json.loads(response_text)
            sql_query = result.get("sql", "")
            explanation = result.get("explanation", "")
            
            return {
                "sql": sql_query,
                "method": "LLM (Claude Haiku)",
                "explanation": explanation
            }
            
        except Exception as e:
            print(f"   ⚠️  LLM SQL 생성 실패: {e}")
            return {
                "sql": self._generate_sql_fallback(query_plan),
                "method": "규칙 기반 (Fallback)",
                "explanation": "LLM 생성 실패"
            }

    def _get_question_id(self, field_name: Optional[str]) -> str:
        """필드명 → 질문 ID 매핑"""
        mapping = {
            "personal_income": "Q6",
            "household_income": "Q7",
            "children_count": "Q2",
            "family_size": "Q3",
        }
        return mapping.get(field_name, "Q6")

    def _generate_sql_fallback(self, query_plan: Dict) -> str:
        """규칙 기반 SQL 생성 (폴백)"""
        aggregation_type = query_plan.get("aggregation", {}).get("type", "count")
        
        if aggregation_type == "count":
            base_query = "SELECT COUNT(DISTINCT u.user_sn) as value FROM user_structured u"
        else:
            base_query = "SELECT COUNT(DISTINCT u.user_sn) as value FROM user_structured u"
        
        where_clauses = []
        filters = query_plan.get("filters", {})
        
        # 나이 필터
        if "age" in filters:
            age_value = filters["age"]
            if age_value == "20대":
                where_clauses.append("u.age BETWEEN 20 AND 29")
            elif age_value == "30대":
                where_clauses.append("u.age BETWEEN 30 AND 39")
            elif age_value == "40대":
                where_clauses.append("u.age BETWEEN 40 AND 49")
            elif age_value == "50대":
                where_clauses.append("u.age BETWEEN 50 AND 59")
            elif age_value == "60대":
                where_clauses.append("u.age BETWEEN 60 AND 69")
        
        # 성별 필터
        if "gender" in filters:
            gender_value = filters["gender"]
            where_clauses.append(f"u.gender = '{gender_value}'")
        
        # 지역 필터
        if "region" in filters:
            where_clauses.append(f"u.region = '{filters['region']}'")
        
        sql = base_query
        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)
        sql += ";"
        
        return sql

    def _execute_query(self, sql: str, aggregation_type: str) -> Dict[str, Any]:
        """SQL 쿼리 실행 및 결과 반환"""
        conn = None
        try:
            conn = psycopg2.connect(**self.db_config)
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            
            cursor.execute(sql)
            result = cursor.fetchone()
            
            cursor.close()
            
            value = result['value'] if result and result['value'] is not None else 0
            
            # 집계 타입별 단위 설정
            unit_mapping = {
                "count": "명",
                "avg": "만원" if "income" in sql.lower() else "",
                "max": "만원" if "income" in sql.lower() else "",
                "min": "만원" if "income" in sql.lower() else "",
                "sum": "만원" if "income" in sql.lower() else "",
            }
            
            unit = unit_mapping.get(aggregation_type, "")
            
            return {
                "success": True,
                "value": value,
                "unit": unit,
                "aggregation_type": aggregation_type,
                "data": dict(result) if result else {}
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "value": 0,
                "unit": ""
            }
        finally:
            if conn:
                conn.close()