# 근거 카드 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 코칭의 각 습관에 미리 확인한 근거 카드(`[K1]`)를 붙이고, 누르면 출처와 한계를 보여준다.

**Architecture:** 카드는 `data/knowledge.json`에 두고 `agent_core/knowledge.py`가 읽는다. 에이전트는 `find_evidence`로 카드를 찾고 `validate_coaching`이 번호를 확인한다. 화면은 모델 출력이 아닌 `GET /api/knowledge`의 내용으로 카드를 그린다.

**Tech Stack:** Python, FastAPI, LangChain tools, 빌드 없는 HTML/JS, pytest

**Spec:** `docs/superpowers/specs/2026-12-29-evidence-cards-design.md`

## Global Constraints

- 새 의존성을 추가하지 않는다. `LEAK` 필터를 바꾸지 않는다.
- 인용 표기는 `[K1]` 또는 `[K1, K3]`. 근거가 없으면 `연구 근거 없음`.
- 공용 파일에는 다른 세션의 커밋되지 않은 변경이 있다. 필요한 줄만 고치고 커밋하지 않는다.
- 테스트 실행: `.venv/Scripts/python -m pytest -q`

## Review Focus

- 모델이 `evidence_ids`에 `K1`을 넣음 → 턴 ID 오류로 처리하지 않고 카드로 확인 (Task 2)
- 대화에 `K8s`, `K3` 같은 단어가 있음 → 대괄호가 없으면 카드로 보지 않음 (Task 2)
- 모르는 topic → 오류로 멈추지 않고 사용 가능한 목록을 돌려줌 (Task 1)
- 답변이 스트리밍되는 중에 카드를 펼침 → 다시 그려져도 펼친 상태 유지 (Task 3)
- 카드 API 실패 또는 없는 번호 → 앱은 정상 동작하고 번호는 일반 글자로 표시 (Task 3)

---

### Task 1: 카드 파일과 조회 도구

**Files:** Create `data/knowledge.json`, `agent_core/knowledge.py`, `tests/test_knowledge.py`. Modify `agent_core/tools.py`.

**Produces:** `load_knowledge() -> dict` (`topics: dict[str, str]`, `cards: list[dict]`), `card_ids() -> set[str]`, `find_cards(topics: list[str]) -> dict`, 도구 `find_evidence(topics: list[str]) -> dict`

- [x] 테스트: 카드 14장, ID 중복 없음, 필수 필드, `counter_ids`가 counter 카드를 가리킴, 모든 topic에 카드가 있음
- [x] 테스트: `scattered_requirements` → `K1` 다음 `K11`, `K12`. 모르는 topic → `unknown_topics`와 `available_topics`. 결과에 `source_url` 없음
- [x] 실패 확인 → 구현 → 통과 확인

### Task 2: 검증과 시스템 프롬프트

**Files:** Modify `agent_core/tools.py`(`validate_coaching`), `agent_core/agent.py`, `tests/test_agent_app.py`(`draft()`에 `[K1]` 추가). Test `tests/test_knowledge.py`.

- [x] 테스트: `[K1]`, `[K1, K3]`, `연구 근거 없음` 통과. `[K99]`, 표기 없음 실패. `evidence_ids=['U1', 'K1']` 통과. 대괄호 없는 `K99` 무시
- [x] 실패 확인 → 구현 → 통과 확인
- [x] 프롬프트에 조회 순서, 표기법, 지어내기 금지, 원인 턴 리라이트 규칙 추가

### Task 3: API와 화면

**Files:** Modify `app.py`(`GET /api/knowledge`), `static/index.html`, `README.md`. Test `tests/test_knowledge.py`.

- [x] 테스트: `/api/knowledge`가 카드 14장과 가려지지 않은 `https://` 링크를 돌려줌
- [x] `[K1]` 버튼(`aria-expanded`)과 펼침 카드: 강도, 원칙, 내용, 한계, 출처, 반대 근거
- [x] 화면과 README의 도구 개수 5 → 6
- [x] 브라우저 확인: 펼치기/접기, 스트리밍 중 유지, 없는 번호, 키보드, 좁은 화면, 다크 모드

### Task 4: 실제 모델 확인

- [ ] OpenAI 키가 있으면 예시 대화를 코칭해 카드 인용과 리라이트 대상(교정 턴이 아닌 앞 턴)을 확인한다. 없으면 확인하지 못했다고 보고한다.
