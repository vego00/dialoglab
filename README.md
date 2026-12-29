# DialogLab

LLM 멀티턴 대화 로그를 **인터랙티브 대화 트리**로 시각화하고, `create_deep_agent()` 기반 분석 에이전트가 스스로 조사 계획을 세워 대화 패턴·교정 원인·도구 실패를 진단하고 프롬프트 개선안을 도출하는 웹앱입니다.

## 핵심 구성 (제출 요건 충족)
- **HTML 기반 웹 UI** (`static/index.html`): 좌측 대화 목록 · 분기 선이 붙은 대화 보기(왼쪽 AI 답변, 오른쪽 내 요청) · 턴 상세 + 우측 실시간 에이전트 트레이스 코치 챗봇
- **빈 화면에서 시작**: 처음에는 아무 대화도 열지 않고, 가운데의 "내 대화 불러오기"나 "예시 대화 보기"로 시작. 목록 맨 위에도 불러오기 버튼이 있고, 왼쪽 위 DialogLab을 누르면 처음 화면으로 돌아감. 대화를 열기 전에는 분석 요청을 보내지 않음
- **예시 대화 1개** (`data/snapshot.json`): 실제로 나눈 대화 1개(21턴, 경로와 비공개 링크는 가림). 점수는 비어 있고, 불러온 대화를 분석할 때는 섞이지 않음
- **Vercel 배포** (`app.py`, `vercel.json`): Python FastAPI ASGI 서버리스 + SSE 스트리밍 (`maxDuration: 180`)
- **`create_deep_agent()` + `gpt-5.4-mini`** (`agent_core/agent.py`): `ChatOpenAI(model="gpt-5.4-mini")` + `TodoListMiddleware()` + `StateBackend()`
- **커스텀 툴 6개 연결** (`agent_core/tools.py`):
  1. `get_tree(session_id)` — 대화 트리 분기·교정·도구 에러·지표 조회
  2. `inspect_turn(session_id, turn_id, radius)` — 선택 턴 전후 발화·답변·도구 에러 심층 조회
  3. `find_patterns(...)` — 전체 세션에서 교정·분기·반복 실패 패턴 탐색
  4. `compare_cases(case_ids, control_min_harness)` — 점수가 있는 대조 대화와 비교. 대조할 대화가 없으면 없다고 알림
  5. `find_evidence(topics)` — 습관에 맞는 연구·공식 가이드 근거 카드와 반대 근거 조회 (`data/knowledge.json`)
  6. `validate_coaching(draft_markdown, evidence_ids, session_id)` — 근거 턴 ID·근거 카드 번호·원문 인용·필수 섹션·민감정보 유출 자체 검증
- **다양한 대화 불러오기** (`agent_core/store.py`): ChatGPT 복붙(`나의 말:`/`You said:`) · `conversations.json`, Claude `conversations.json`/`.jsonl`, Gemini `contents` JSON, OpenAI messages JSON, `.txt`/`.md` 지원
- **끌어다 놓기**: 대화 파일(여러 개 가능)이나 폴더를 창 어디에 놓아도 바로 불러옴
- **공유 링크로 불러오기** (`agent_core/share.py`): ChatGPT 공개 공유 링크(`https://chatgpt.com/share/...`)만 붙여넣으면 대화를 가져옴
- **저장 위치를 몰라도 불러오기**: Claude Code·Codex 폴더 경로를 안내하고, 폴더를 고르면 최근 대화 목록 표시. 큰 로그도 브라우저에서 질문·답변만 추려 전송

## 로컬 실행
```bash
python -m venv .venv
.venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
uvicorn app:app --reload --env-file .env --port 8510
```
`.env.example`을 `.env`로 복사하고 `OPENAI_API_KEY`를 넣으세요. `.env`는 git에 올라가지 않습니다. 키가 없으면 `--env-file .env`를 빼고 실행한 뒤 화면에서 직접 입력하세요.

## Vercel 배포 (GitHub 자동 CI/CD)
1. 이 폴더를 GitHub 새 저장소에 push
2. Vercel `Add New Project` → 저장소 선택 (Root Directory 기본값 `.` 그대로)
3. (선택) `Settings → Environment Variables`에 `OPENAI_API_KEY` 등록 (미등록 시 사용자가 화면에서 직접 BYOK 입력 가능)
4. Deploy — 이후 `git push` 시 자동 재배포됩니다.
