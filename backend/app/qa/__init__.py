"""근거 Q&A (선택 기능). 질문 하나에 에이전트가 도구(가치 조회, 배당 계산, 지분 구조, 리츠 비교, 공시 검색)를 골라 부르고, 근거 번호를 붙여 답한다.

흐름
  공시 원문 --(app.qa.index)--> chunk(문단 + BGE-M3 벡터) --+
  valuation_cache, refi_cache --------------------------------+--> 도구 5개 --> 에이전트(Anthropic Tool Use, 최대 5단계) --> POST /qa (SSE)

모듈과 담당(인터페이스는 아래 서명을 지킨다)
  embedding.py   Embedder: .model_name: str, .embed(texts: Sequence[str]) -> list[list[float]] (1024차원, 길이 1로 정규화).
                 OnnxBgeM3(BGE-M3 int8 ONNX, 가져올 때 onnxruntime을 읽지 않고 처음 쓸 때 읽는다), HashEmbedder(시험용, 의존 없음), get_embedder()
  chunking.py    공시 원문 -> 목차 단위 문단(section 경로 + text). 순수 함수
  corpus.py      색인할 공시를 고르고, 받아서 자르고, 벡터를 만들어 chunk에 넣는다. `python -m app.qa index`
  retrieval.py   search(session, embedder, query, *, reit_id=None, kinds=None, k=6, mode="hybrid") -> list[Hit]
                 벡터(pgvector 코사인)와 낱말(strpos+IDF) 두 길의 앞 10개(FUSION_DEPTH)를 RRF로 합친다. mode는 hybrid|dense|keyword.
                 모델 파일이 없으면 hybrid는 낱말 길만으로 대신 찾는다
  tools.py       도구 5개의 정의와 실행. 결과마다 근거(Source)에 번호 S1, S2...를 붙인다
  guard.py       권유 요청 차단, 고지 문구, 답의 숫자가 근거에 있는지 확인
  agent.py       도구 호출 반복(최대 5단계)과 SSE 이벤트 만들기, qa_log 기록, 비용 한도
  ask.py, eval.py  터미널에서 질문 한 번(python -m app.qa.ask), Faithfulness 평가(python -m app.qa.eval run)
  __main__.py    python -m app.qa index | search
  routes/qa.py   POST /qa (text/event-stream), GET /qa/status

Hit(dataclass, retrieval.py)
  chunk_id, rcept_no, reit_id, reit, report_name, kind, filed_at(date|None), section(str|None), text, url, score(float, 클수록 관련)

SSE 이벤트: 줄마다 `data: <JSON>\\n\\n`. type 값은 다음과 같고 순서는 start -> (tool, tool_result)* -> text* -> sources -> warnings? -> notice -> done.
  {"type":"start","qa_id":12}
  {"type":"tool","id":"t1","name":"search_disclosures","label":"공시 검색","input":{"query":"...","reit":"롯데리츠"}}
  {"type":"tool_result","id":"t1","ok":true,"summary":"문단 6개"}
  {"type":"text","delta":"롯데호텔 L7 홍대의 취득가액은 [S2] ..."}          답 글자. 근거는 [S2]처럼 쓴다(번호는 sources의 id)
  {"type":"sources","items":[{"id":"S2","kind":"disclosure|valuation|refinancing|ownership","title":"...","section":"...|null",
                              "quote":"원문 일부","url":"https://dart.fss.or.kr/...|null","rcept_no":"...|null","filed_at":"2026-01-21|null"}]}
  {"type":"warnings","items":["답에 쓰인 숫자 중 근거에서 찾지 못한 것: 3,210억"]}
  {"type":"notice","text":"AI가 공시와 계산 결과를 읽고 답한 것이며 투자 권유가 아닙니다."}
  {"type":"blocked","text":"..."}      권유 요청이라 답하지 않을 때. 이때 tool, text 이벤트는 없고 notice, done이 뒤따른다
  {"type":"done","steps":2,"usage":{"input_tokens":9000,"output_tokens":600,"cost_usd":0.05}}
  {"type":"error","message":"..."}    언제든 나올 수 있고 이후에는 done 없이 끝난다
요청: POST /qa  {"question": "...", "reit_id": 15|null, "history": [{"question": "...", "answer": "..."}]}  (reit_id는 화면에서 고른 리츠, history는 같은 대화의 앞선 질문과 답, 최근 3개)
상태: GET /qa/status -> {"enabled": true, "chunks": 12345, "reits": 23, "model": "claude-opus-5-5", "daily_cost_cap_usd": 1.0, "spent_today_usd": 0.12}
"""
