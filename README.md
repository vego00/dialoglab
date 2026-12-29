# 대화나침반 (Daehwa Nachimban)

AI 코딩·대화 로그를 **인터랙티브 대화 트리**로 시각화하고, `create_deep_agent()` 기반 코치 에이전트가 스스로 조사 계획을 세워 내 대화 방식·프롬프트 습관을 진단·코칭해 주는 개인 에이전트 웹앱입니다.

## 핵심 구성 (제출 요건 충족)
- **HTML 기반 웹 UI** (`static/index.html`): 좌측 SVG 대화 트리 · 하네스 지표 · 턴 인스펙터 + 우측 실시간 에이전트 트레이스 코치 챗봇
- **Vercel 배포** (`app.py`, `vercel.json`): Python FastAPI ASGI 서버리스 + SSE 스트리밍 (`maxDuration: 180`)
- **`create_deep_agent()` + `gpt-5.4-mini`** (`agent_core/agent.py`): `ChatOpenAI(model="gpt-5.4-mini")` + `TodoListMiddleware()` + `StateBackend()`
- **커스텀 툴 5개 연결** (`agent_core/tools.py`):
  1. `get_tree(session_id)` — 대화 트리 분기·교정·도구 에러·지표 조회
  2. `inspect_turn(session_id, turn_id, radius)` — 선택 턴 전후 발화·답변·도구 에러 심층 조회
  3. `find_patterns(...)` — 전체 세션에서 교정·분기·반복 실패 패턴 탐색
  4. `compare_cases(case_ids, control_min_harness)` — 고성과 성공 대조군과 반례 비교
  5. `validate_coaching(draft_markdown, evidence_ids, session_id)` — 근거 턴 ID·원문 인용·필수 섹션·민감정보 유출 자체 검증
- **다양한 대화 불러오기** (`agent_core/store.py`): ChatGPT 복붙(`나의 말:`/`You said:`) · `conversations.json`, Claude `conversations.json`/`.jsonl`, Gemini `contents` JSON, OpenAI messages JSON, `.txt`/`.md` 지원

## 로컬 실행
```bash
python -m venv .venv
.venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
uvicorn app:app --reload --port 8510
```

## Vercel 배포 (GitHub 자동 CI/CD)
1. 이 폴더를 GitHub 새 저장소에 push
2. Vercel `Add New Project` → 저장소 선택 (Root Directory 기본값 `.` 그대로)
3. (선택) `Settings → Environment Variables`에 `OPENAI_API_KEY` 등록 (미등록 시 사용자가 화면에서 직접 BYOK 입력 가능)
4. Deploy — 이후 `git push` 시 자동 재배포됩니다.
