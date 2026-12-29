import re
from langchain_core.tools import tool
from .store import LEAK

TOOL_NAMES = ['get_tree', 'inspect_turn', 'find_patterns', 'compare_cases', 'validate_coaching']


def make_tools(sessions: dict):
    def get(session_id):
        return sessions.get(session_id)

    @tool
    def get_tree(session_id: str) -> dict:
        """Return a session tree, answer summaries, error count and observed harness metrics."""
        s = get(session_id)
        if not s:
            return {'error': 'unknown_session', 'session_id': session_id}
        return dict(session_id=session_id, turns=[{k: t.get(k) for k in ('id', 'topic', 'relation', 'parent', 'column', 'sentiment')} for t in s.get('turns', [])],
                    answers=[dict(id=a['id'], summary=' '.join(x.get('text', '') for x in a.get('segments', []))[:400]) for a in s.get('answers', [])],
                    tool_error_count=len(s.get('tool_errors', [])), metrics=s.get('metrics', {}))

    @tool
    def inspect_turn(session_id: str, turn_id: str, radius: int = 2) -> dict:
        """Read verbatim turns, answers and tool errors around a turn; report whether expansion reveals more."""
        s = get(session_id)
        if not s:
            return {'error': 'unknown_session'}
        turns = s.get('turns', [])
        index = next((i for i, t in enumerate(turns) if t['id'] == turn_id), None)
        if index is None:
            return {'error': 'unknown_turn'}
        radius = max(0, min(radius, 100))
        start, end = max(0, index-radius), min(len(turns), index+radius+1)
        selected = turns[start:end]
        ids = {t['id'] for t in selected}
        answers = []
        for i in range(start, end):
            t = turns[i]
            lo = int(t.get('after', i) or 0)
            hi = int(turns[i+1].get('after', lo+1) or 0) if i+1 < len(turns) else len(s.get('answers', []))
            for j, a in enumerate(s.get('answers', [])):
                if (a.get('after_turn') in ids if 'after_turn' in a else lo <= j < hi) and a not in answers:
                    answers.append(a)
        return dict(session_id=session_id, turns=selected, answers=answers,
                    tool_errors=[e for e in s.get('tool_errors', []) if e.get('after_turn') in ids],
                    more_before=start > 0, more_after=end < len(turns), can_expand=start > 0 or end < len(turns))

    @tool
    def find_patterns(agent: str = 'ALL', min_corrections: int = 0, thrashing_only: bool = False, keyword: str = '', limit: int = 8) -> dict:
        """Search loaded sessions for correction, branching, tool-error and long-session patterns with denominators."""
        population = [s for s in sessions.values() if agent == 'ALL' or s.get('agent') == agent]
        matched = []
        counts = dict(correction=0, branching=0, tool_error=0, long_session=0, thrashing=0)
        for s in population:
            m, turns = s.get('metrics', {}), s.get('turns', [])
            flags = dict(correction=(m.get('correction_turns') or 0) > 0,
                         branching=any((t.get('column') or 0) > 0 for t in turns),
                         tool_error=bool(s.get('tool_errors')), long_session=len(turns) >= 20,
                         thrashing=bool(m.get('is_thrashing')))
            for k, value in flags.items():
                counts[k] += int(value)
            haystack = s.get('title', '') + ' ' + ' '.join(t.get('text', '') for t in turns)
            if (m.get('correction_turns') or 0) >= min_corrections and (not thrashing_only or flags['thrashing']) and keyword.lower() in haystack.lower():
                matched.append(dict(session_id=s['id'], title=s.get('title'), metrics=m, patterns=flags,
                                    sample_turn_ids=[t['id'] for t in turns if t.get('sentiment') == 'correction' or '수정' in t.get('relation', '') or '교정' in t.get('relation', '')][:5] or [t['id'] for t in turns[:2]]))
        return dict(denominator=len(population), matched_count=len(matched), pattern_counts=counts,
                    cases=matched[:max(1, min(limit, 30))], caveat='관찰적 표본의 빈도이며 인과관계가 아닙니다.')

    @tool
    def compare_cases(case_ids: list[str], control_min_harness: float = 80.0) -> dict:
        """Compare selected cases with high-harness controls, prioritizing same agent and task vocabulary."""
        results = []
        for cid in case_ids[:20]:
            target = get(cid)
            if not target:
                results.append(dict(session_id=cid, error='unknown_session'))
                continue
            words = set(re.findall(r'\w+', target.get('title', '').lower()))
            controls = [s for s in sessions.values() if s['id'] not in case_ids and (s.get('metrics', {}).get('harness_score') or 0) >= control_min_harness]
            controls.sort(key=lambda s: (s.get('agent') == target.get('agent'), len(words & set(re.findall(r'\w+', s.get('title', '').lower())))), reverse=True)
            results.append(dict(session_id=cid, metrics=target.get('metrics', {}), controls=[dict(session_id=s['id'],
                same_agent=s.get('agent') == target.get('agent'), shared_task_words=sorted(words & set(re.findall(r'\w+', s.get('title', '').lower()))),
                metrics=s.get('metrics', {}), turn_ids=[t['id'] for t in s.get('turns', [])[:5]],
                counter_example='높은 harness 점수 사례의 실제 턴을 inspect_turn으로 확인하세요.') for s in controls[:3]],
                caveat='점수와 어휘 유사성은 인과 증거가 아니며 통제 사례가 없을 수 있습니다.'))
        return {'comparisons': results}

    @tool
    def validate_coaching(draft_markdown: str, evidence_ids: list[str], session_id: str) -> dict:
        """Validate turn citations, exact Before quotes, required Korean sections and secret/path leaks before final output."""
        issues, verified = [], []
        s = get(session_id)
        if not s:
            return dict(passed=False, issues=['unknown_session'], verified_ids=[])
        def ids_of(record):
            return {t['id'] for t in record.get('turns', [])} | {a['id'] for a in record.get('answers', [])} | {seg['id'] for a in record.get('answers', []) for seg in a.get('segments', [])}
        refs = set(evidence_ids) | set(re.findall(r'(?<![\w.])(?:[\w-]+:)?[UA]\d+(?:\.\d+)?\b', draft_markdown))
        if not refs:
            issues.append('근거 턴 ID가 필요합니다.')
        for ref in sorted(refs):
            sid, tid = ref.rsplit(':', 1) if ':' in ref else (session_id, ref)
            if sid in sessions and tid in ids_of(sessions[sid]):
                verified.append(ref)
            else:
                issues.append(f'존재하지 않는 근거: {ref}')
        for label, pattern in [('관찰된 습관', r'관찰된\s*(?:대화\s*)?습관'), ('근거 턴', r'근거\s*턴'), ('Before->After', r'Before[\s\S]*After'), ('다음 대화 규칙', r'다음\s*대화[\s\S]*규칙')]:
            if not re.search(pattern, draft_markdown, re.I):
                issues.append(f'필수 섹션 누락: {label}')
        before_matches = list(re.finditer(r'(?:^|\n)\s*(?:\*\*|[-*]\s*)?Before\s*(?:\*\*)?\s*[:：]\s*([\s\S]*?)(?=(?:^|\n)\s*(?:\*\*|[-*]\s*)?After\b|\Z)', draft_markdown, re.I))
        before_block = '\n'.join(m.group(1) for m in before_matches)
        if not before_block:
            fallback = re.search(r'Before\s*[:：]\s*([\s\S]*?)(?=After)', draft_markdown, re.I)
            before_block = fallback.group(1) if fallback else ''
        quotes = re.findall(r'["“](.+?)["”]|^\s*>\s*(.+)$|`([^`]+)`', before_block, re.M)
        real_text = [t.get('text', '') for t in s.get('turns', [])]
        extracted = [next(x for x in group if x).strip() for group in quotes]
        if not extracted or any(not q or not any(q in text for text in real_text) for q in extracted):
            issues.append('Before는 현재 세션 사용자 원문을 따옴표 또는 인용 블록으로 정확히 인용해야 합니다.')
        if LEAK.search(draft_markdown):
            issues.append('비밀 키 또는 로컬 경로 노출 가능성')
        return dict(passed=not issues, issues=issues, verified_ids=verified)

    return [get_tree, inspect_turn, find_patterns, compare_cases, validate_coaching]
