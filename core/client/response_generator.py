"""
[5단계] Response Generator - Claude API 버전
- Gemini 대신 Claude API 사용
- COUNT, AVG, MAX, MIN, SUM 등 다양한 집계 타입 지원
"""

import os
from typing import Dict, Any, Optional, Union
from anthropic import Anthropic


class ProductionResponseGenerator:
    """
    Claude API 기반 답변 생성기
    """
    
    def __init__(self, anthropic_api_key: Optional[str] = None, use_llm: bool = True):
        """
        Args:
            anthropic_api_key: Anthropic API 키
            use_llm: True면 LLM 기반, False면 템플릿 기반
        """
        self.use_llm = use_llm
        
        if self.use_llm:
            if not anthropic_api_key:
                print("[Response Generator] ⚠️  API 키 없음, 템플릿 모드로 전환")
                self.use_llm = False
            else:
                try:
                    self.client = Anthropic(api_key=anthropic_api_key)
                    print("[Response Generator] ✅ Claude API 연결 성공 (LLM 기반 답변 생성)")
                except Exception as e:
                    print(f"[Response Generator] ❌ Claude API 초기화 실패: {e}")
                    print("[Response Generator] → 템플릿 기반 모드로 전환")
                    self.use_llm = False
        else:
            print("[Response Generator] ℹ️ 템플릿 기반 답변 생성 모드")

    def add_answer(self, result_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        DB 조회 결과에 자연어 답변(answer) 추가
        
        Args:
            result_data: {
                "question": "20대 남성은 몇 명?",
                "aggregation_type": "count",
                "value": 573,
                "unit": "명",
                "success": true,
                "execution_time": 2.38
            }
        
        Returns:
            answer 필드가 추가된 dict
        """
        
        question = result_data.get("question", "")
        aggregation_type = result_data.get("aggregation_type", "count")
        value = result_data.get("value", 0)
        unit = result_data.get("unit", "")
        execution_time = result_data.get("execution_time")
        
        # 자연어 답변 생성
        answer = self.generate(
            original_question=question,
            aggregation_type=aggregation_type,
            value=value,
            unit=unit,
            execution_time=execution_time
        )
        
        # 원본 데이터에 answer 추가
        result_data["answer"] = answer
        
        return result_data

    def generate(
        self, 
        original_question: str, 
        aggregation_type: str,
        value: Union[int, float, Dict],
        unit: str,
        query_plan: Optional[Dict] = None,
        sql: Optional[str] = None,
        execution_time: Optional[float] = None
    ) -> str:
        """
        자연어 답변 생성
        
        Args:
            original_question: 원본 질문
            aggregation_type: 집계 타입 (count, avg, max, min, sum)
            value: 결과 값
            unit: 단위 (명, 만원, 등)
            execution_time: 실행 시간 (선택)
        
        Returns:
            자연어 답변
        """
        
        if self.use_llm:
            return self._generate_with_llm(
                original_question, 
                aggregation_type,
                value,
                unit,
                execution_time
            )
        else:
            return self._generate_with_template(
                original_question,
                aggregation_type,
                value,
                unit,
                execution_time
            )

    def _generate_with_llm(
        self, 
        question: str,
        aggregation_type: str,
        value: Union[int, float, Dict],
        unit: str,
        execution_time: Optional[float]
    ) -> str:
        """Claude API 기반 답변 생성"""
        
        # 컨텍스트 구성
        context_parts = []
        context_parts.append(f"사용자 질문: {question}")
        context_parts.append(f"집계 타입: {aggregation_type}")
        context_parts.append(f"결과 값: {value}{unit}")
        
        context = "\n".join(context_parts)
        
        # Claude 프롬프트
        prompt = f"""다음 정보를 바탕으로 자연스러운 한국어 답변을 생성하세요.

{context}

요구사항:
1. 간결하고 명확하게 답변하세요 (1-2문장)
2. 숫자는 천 단위 콤마를 사용하세요 (예: 1,234명)
3. 존댓말을 사용하세요
4. 질문의 핵심을 그대로 반영하세요
5. 집계 타입에 맞는 표현을 사용하세요

집계 타입별 표현:
- count: "총 X명입니다", "X명입니다"
- avg: "평균 X{unit}입니다"
- max: "최대 X{unit}입니다", "가장 높은 값은 X{unit}입니다"
- min: "최소 X{unit}입니다", "가장 낮은 값은 X{unit}입니다"
- sum: "합계 X{unit}입니다", "총 X{unit}입니다"

좋은 예시:
- "20대 남성은 총 573명입니다."
- "30대 여성의 평균 월 소득은 350만원입니다."
- "가장 높은 개인 소득은 600만원입니다."

나쁜 예시:
- "검색 결과, 해당 조건에 부합하는..." (불필요한 서두)
- "발견되었습니다" (수동태 사용)
- 불필요한 부연설명

반드시 자연스러운 한국어 문장만 반환하세요.
"""
        
        try:
            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=200,
                temperature=0.3,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            answer = response.content[0].text.strip()
            
            # 마크다운 제거
            answer = answer.replace('**', '').replace('*', '')
            
            return answer
            
        except Exception as e:
            print(f"[Response Generator] ⚠️ Claude API 생성 실패: {e}")
            print("[Response Generator] → 템플릿 기반으로 폴백")
            return self._generate_with_template(question, aggregation_type, value, unit, execution_time)

    def _generate_with_template(
        self, 
        question: str,
        aggregation_type: str,
        value: Union[int, float, Dict],
        unit: str,
        execution_time: Optional[float]
    ) -> str:
        """템플릿 기반 답변 생성"""
        
        # 숫자 포맷팅
        if isinstance(value, (int, float)):
            if isinstance(value, float):
                formatted_value = f"{value:,.1f}"
            else:
                formatted_value = f"{value:,}"
        else:
            formatted_value = str(value)
        
        # 집계 타입별 템플릿
        templates = {
            "count": f"'{question}' 조건에 해당하는 사용자는 총 {formatted_value}{unit}입니다.",
            "avg": f"'{question}'의 결과는 평균 {formatted_value}{unit}입니다.",
            "max": f"'{question}'의 결과는 최대 {formatted_value}{unit}입니다.",
            "min": f"'{question}'의 결과는 최소 {formatted_value}{unit}입니다.",
            "sum": f"'{question}'의 결과는 합계 {formatted_value}{unit}입니다.",
            "distribution": f"'{question}'의 분포는 {formatted_value}입니다.",
        }
        
        answer = templates.get(aggregation_type, templates["count"])
        
        return answer

    def batch_add_answers(self, results: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
        """
        여러 결과에 대해 일괄적으로 answer 추가
        """
        enhanced_results = []
        
        for result in results:
            enhanced_result = self.add_answer(result)
            enhanced_results.append(enhanced_result)
        
        return enhanced_results


# ===== [사용 예시] =====

if __name__ == "__main__":
    print("="*70)
    print("Claude API 기반 Response Generator 테스트")
    print("="*70)
    
    # API 키 로드
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "YOUR_API_KEY")
    
    # 초기화
    generator = ProductionResponseGenerator(
        anthropic_api_key=ANTHROPIC_API_KEY,
        use_llm=True
    )
    
    # 테스트 케이스
    test_cases = [
        {
            "question": "20대 남성은 몇 명?",
            "aggregation_type": "count",
            "value": 573,
            "unit": "명",
            "success": True,
            "execution_time": 2.38
        },
        {
            "question": "30대 여성의 평균 월 소득은?",
            "aggregation_type": "avg",
            "value": 350,
            "unit": "만원",
            "success": True,
            "execution_time": 1.92
        },
        {
            "question": "20대 남성중 커피머신 사용한 수",
            "aggregation_type": "count",
            "value": 36113,
            "unit": "명",
            "success": True,
            "execution_time": 8.066464
        }
    ]
    
    print("\n테스트 시작:\n")
    for i, test_case in enumerate(test_cases, 1):
        result = generator.add_answer(test_case.copy())
        
        print(f"{i}. 질문: {result['question']}")
        print(f"   집계 타입: {result['aggregation_type']}")
        print(f"   결과 값: {result['value']}{result['unit']}")
        print(f"   답변: {result['answer']}")
        print()
    
    print("="*70)
    print("✅ 테스트 완료")
    print("="*70)