"""
[5단계] Response Generator - Production Service 연동 버전
- ProductionRAGService의 결과를 받아서 자연어 답변 생성
- 입력: 원본 질문 + 사용자 수 (user_count)
- 출력: 자연어 답변
"""

import os
from typing import Dict, Any, Optional
import google.generativeai as genai
from google.generativeai.types import GenerationConfig, HarmCategory, HarmBlockThreshold


class ProductionResponseGenerator:
    """
    프로덕션용 답변 생성기
    - ProductionRAGService의 query() 결과를 자연어로 변환
    - LLM 기반 또는 템플릿 기반 선택 가능
    """
    
    def __init__(self, gemini_api_key: Optional[str] = None, use_llm: bool = True):
        """
        Args:
            gemini_api_key: Google Gemini API 키 (use_llm=True일 때 필요)
            use_llm: True면 LLM 기반, False면 템플릿 기반
        """
        self.use_llm = use_llm
        
        if self.use_llm:
            if not gemini_api_key:
                raise ValueError("❌ LLM 모드를 사용하려면 gemini_api_key가 필요합니다.")
            
            try:
                genai.configure(api_key=gemini_api_key)
                
                self.model = genai.GenerativeModel(
                    model_name="gemini-2.0-flash-exp",
                    generation_config=GenerationConfig(
                        temperature=0.3,
                        max_output_tokens=500,
                    ),
                    safety_settings={
                        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
                    }
                )
                print("[Response Generator] ✅ Gemini API 연결 성공 (LLM 기반 답변 생성)")
            except Exception as e:
                print(f"[Response Generator] ❌ Gemini API 초기화 실패: {e}")
                print("[Response Generator] → 템플릿 기반 모드로 전환")
                self.use_llm = False
        else:
            print("[Response Generator] ℹ️ 템플릿 기반 답변 생성 모드")

    def generate(
        self, 
        original_question: str, 
        user_count: int,
        query_plan: Optional[Dict] = None,
        sql: Optional[str] = None,
        execution_time: Optional[float] = None
    ) -> str:
        """
        자연어 답변 생성
        
        Args:
            original_question: 원본 사용자 질문
            user_count: 조회된 사용자 수
            query_plan: 쿼리 플랜 (선택, LLM 모드에서 컨텍스트로 사용)
            sql: 실행된 SQL (선택, LLM 모드에서 컨텍스트로 사용)
            execution_time: 실행 시간 (선택)
        
        Returns:
            자연어 답변 문자열
        """
        
        if self.use_llm:
            return self._generate_with_llm(
                original_question, 
                user_count, 
                query_plan, 
                sql,
                execution_time
            )
        else:
            return self._generate_with_template(
                original_question, 
                user_count,
                execution_time
            )

    def _generate_with_llm(
        self, 
        question: str, 
        user_count: int,
        query_plan: Optional[Dict],
        sql: Optional[str],
        execution_time: Optional[float]
    ) -> str:
        """LLM 기반 답변 생성"""
        
        # 컨텍스트 구성
        context_parts = []
        
        # 필수: 질문 + 결과 수
        context_parts.append(f"사용자 질문: {question}")
        context_parts.append(f"조회 결과: {user_count:,}명")
        
        # 선택: 쿼리 플랜 정보
        if query_plan:
            filters = query_plan.get('filters', {})
            if filters:
                filter_desc = []
                for key, value in filters.items():
                    if value:
                        filter_desc.append(f"{key}={value}")
                if filter_desc:
                    context_parts.append(f"필터 조건: {', '.join(filter_desc)}")
            
            poll_responses = query_plan.get('poll_responses', [])
            if poll_responses:
                for resp in poll_responses:
                    context_parts.append(
                        f"설문 조건: {resp.get('question', '')} → {resp.get('answer', '')}"
                    )
        
        # 선택: 실행 시간
        if execution_time:
            context_parts.append(f"실행 시간: {execution_time:.3f}초")
        
        context = "\n".join(context_parts)
        
        # LLM 프롬프트
        prompt = f"""다음 정보를 바탕으로 자연스러운 한국어 답변을 생성하세요.

{context}

요구사항:
1. 간결하고 명확하게 답변하세요 (1-2문장)
2. 숫자는 천 단위 콤마를 사용하세요 (예: 1,234명)
3. 존댓말을 사용하세요
4. 질문의 핵심을 그대로 반영하세요
5. 불필요한 부연설명은 하지 마세요

좋은 예시:
- "경기도 30대 남성 중 카카오톡을 주로 사용하는 분은 총 573명입니다."
- "서울 20대 여성은 총 1,234명입니다."
- "IT 직무 종사자 중 아이폰 사용자는 89명입니다."

나쁜 예시:
- "검색 결과, 해당 조건에 부합하는 사용자는..." (불필요한 서두)
- "총 573명이 발견되었습니다." (수동태 사용)
- "573명입니다. 이는..." (불필요한 부연설명)
"""
        
        try:
            response = self.model.generate_content(prompt)
            answer = response.text.strip()
            
            # 혹시 마크다운이나 불필요한 형식 제거
            answer = answer.replace('**', '').replace('*', '')
            
            return answer
            
        except Exception as e:
            print(f"[Response Generator] ⚠️ LLM 생성 실패: {e}")
            print("[Response Generator] → 템플릿 기반으로 폴백")
            return self._generate_with_template(question, user_count, execution_time)

    def _generate_with_template(
        self, 
        question: str, 
        user_count: int,
        execution_time: Optional[float]
    ) -> str:
        """템플릿 기반 답변 생성"""
        
        # 기본 템플릿
        if user_count == 0:
            answer = f"'{question}' 조건에 해당하는 사용자를 찾지 못했습니다."
        elif user_count == 1:
            answer = f"'{question}' 조건에 해당하는 사용자는 1명입니다."
        else:
            # 천 단위 콤마 추가
            formatted_count = f"{user_count:,}"
            answer = f"'{question}' 조건에 해당하는 사용자는 총 {formatted_count}명입니다."
        
        # 선택: 실행 시간 추가
        if execution_time:
            answer += f" (조회 시간: {execution_time:.3f}초)"
        
        return answer

    def batch_generate(
        self, 
        results: list[Dict[str, Any]]
    ) -> list[Dict[str, Any]]:
        """
        배치 답변 생성
        
        Args:
            results: ProductionRAGService.batch_query()의 결과 리스트
            [
                {
                    "question": "...",
                    "query_plan": {...},
                    "result": {"user_count": 123, ...},
                    "sql": "...",
                    "execution_time": 0.456
                },
                ...
            ]
        
        Returns:
            각 결과에 "answer" 필드가 추가된 리스트
        """
        enhanced_results = []
        
        for result in results:
            question = result.get('question', '')
            user_count = result.get('result', {}).get('user_count', 0)
            query_plan = result.get('query_plan')
            sql = result.get('sql')
            execution_time = result.get('execution_time')
            
            # 답변 생성
            answer = self.generate(
                original_question=question,
                user_count=user_count,
                query_plan=query_plan,
                sql=sql,
                execution_time=execution_time
            )
            
            # 결과에 답변 추가
            enhanced_result = {**result, "answer": answer}
            enhanced_results.append(enhanced_result)
        
        return enhanced_results


# ===== [사용 예시] =====

def example_usage():
    """사용 예시"""
    
    # 1. 초기화
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_API_KEY")
    
    # LLM 모드
    generator_llm = ProductionResponseGenerator(
        gemini_api_key=GEMINI_API_KEY,
        use_llm=True
    )
    
    # 템플릿 모드
    generator_template = ProductionResponseGenerator(use_llm=False)
    
    # 2. ProductionRAGService 결과 예시
    service_result = {
        "query_plan": {
            "query_type": "aggregation",
            "filters": {
                "region": "경기",
                "age": "30대",
                "gender": "M",
                "job_field": "IT"
            },
            "poll_responses": [
                {
                    "question": "가장 많이 사용하는 앱은?",
                    "answer": "메신저 앱 (카카오톡)"
                }
            ]
        },
        "sql": "SELECT COUNT(DISTINCT u.user_sn) as user_count FROM users u WHERE ...",
        "result": {
            "success": True,
            "user_count": 573
        },
        "execution_time": 0.456
    }
    
    # 3. 단일 답변 생성
    print("="*70)
    print("단일 답변 생성 테스트")
    print("="*70)
    
    question = "경기도 30대 남자 중 IT 직무 종사자로 카카오톡 많이 쓰는 사람?"
    
    # LLM 모드
    answer_llm = generator_llm.generate(
        original_question=question,
        user_count=service_result['result']['user_count'],
        query_plan=service_result['query_plan'],
        sql=service_result['sql'],
        execution_time=service_result['execution_time']
    )
    
    print(f"\n질문: {question}")
    print(f"결과: {service_result['result']['user_count']}명")
    print(f"\n[LLM 답변]")
    print(f"→ {answer_llm}")
    
    # 템플릿 모드
    answer_template = generator_template.generate(
        original_question=question,
        user_count=service_result['result']['user_count'],
        execution_time=service_result['execution_time']
    )
    
    print(f"\n[템플릿 답변]")
    print(f"→ {answer_template}")
    
    # 4. 배치 답변 생성
    print("\n" + "="*70)
    print("배치 답변 생성 테스트")
    print("="*70)
    
    batch_results = [
        {
            "question": "경기도 30대 여성",
            "query_plan": {"filters": {"region": "경기", "age": "30대", "gender": "F"}},
            "result": {"user_count": 1234},
            "execution_time": 0.234
        },
        {
            "question": "서울 IT 직무 종사자",
            "query_plan": {"filters": {"region": "서울", "job_field": "IT"}},
            "result": {"user_count": 567},
            "execution_time": 0.189
        },
        {
            "question": "아이폰 사용자",
            "query_plan": {"filters": {"phone_brand": "애플 (아이폰)"}},
            "result": {"user_count": 89},
            "execution_time": 0.156
        }
    ]
    
    enhanced_results = generator_llm.batch_generate(batch_results)
    
    for i, result in enumerate(enhanced_results, 1):
        print(f"\n{i}. 질문: {result['question']}")
        print(f"   결과: {result['result']['user_count']:,}명")
        print(f"   답변: {result['answer']}")


def test_edge_cases():
    """엣지 케이스 테스트"""
    
    generator = ProductionResponseGenerator(use_llm=False)
    
    print("\n" + "="*70)
    print("엣지 케이스 테스트")
    print("="*70)
    
    # 1. 결과 없음
    answer = generator.generate(
        original_question="존재하지 않는 조건",
        user_count=0
    )
    print(f"\n[결과 0명]")
    print(f"→ {answer}")
    
    # 2. 결과 1명
    answer = generator.generate(
        original_question="특정 조건",
        user_count=1
    )
    print(f"\n[결과 1명]")
    print(f"→ {answer}")
    
    # 3. 큰 숫자
    answer = generator.generate(
        original_question="광범위한 조건",
        user_count=123456
    )
    print(f"\n[결과 123,456명]")
    print(f"→ {answer}")
    
    # 4. 실행 시간 포함
    answer = generator.generate(
        original_question="복잡한 조건",
        user_count=999,
        execution_time=2.345
    )
    print(f"\n[실행 시간 포함]")
    print(f"→ {answer}")


if __name__ == "__main__":
    print("Response Generator v2 테스트\n")
    
    # 1. 기본 사용 예시
    example_usage()
    
    # 2. 엣지 케이스
    test_edge_cases()
    
    print("\n" + "="*70)
    print("✅ 테스트 완료")
    print("="*70)