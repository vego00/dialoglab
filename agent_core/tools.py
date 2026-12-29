import re
from langchain_core.tools import tool
from .knowledge import NO_EVIDENCE, card_ids, cited_cards, find_cards, load_knowledge
from .store import LEAK

TOOL_NAMES = ['get_tree', 'inspect_turn', 'find_patterns', 'compare_cases', 'find_evidence', 'validate_coaching']

TOOL_WORD = re.compile(r'도구|툴|명령|실행|\b(?:tool|command)', re.I)
ERROR_WORD = re.compile(r'에러|오류|실패|\b(?:error|fail)', re.I)
# What a person says when they saw something break. Broad on purpose: a miss here would reject a fair habit.
USER_ERROR = re.compile(r'에러|오류|실패|버그|깨[졌지진]|멈[춰췄추]|작동|안\s*(?:돼|되|됨|됐|된|열|나와|나오|떠|뜨|보여|보이)|못\s*(?:찾|읽|불러)|'
                        r'error|fail|exception|traceback|exit code|not found|crash|\bbugs?\b', re.I)


def _squash(text: str) -> str:
    return ' '.join(text.split())


def _before_blocks(draft: str) -> list[str]:
    """Text between each Before: and the After that follows it."""
    blocks = re.findall(r'(?:^|\n)[-*# \t]*Before\s*(?:\*\*\s*)?[:：]\s*([\s\S]*?)(?=\n[-*# \t]*After\b|\Z)', draft, re.I)
    if blocks:
        return blocks
    found = re.search(r'Before\s*[:：]', draft, re.I)
    rest = draft[found.end():] if found else ''
    after = re.search('After', rest, re.I)
    return [rest[:after.start()]] if after else []


def _real_quotes(block: str, texts: list[str]) -> list[str]:
    """The quotes in a Before block, or [] unless all of them are in the user's turns. Whitespace is ignored."""
    block = block.replace('\\"', '"')  # models escape quotes inside a quote
    marked = [line.lstrip()[1:] for line in block.split('\n') if line.lstrip().startswith('>')]
    readings = [
        [block] if re.match(r'[\s*]*["“`]', block) else [],  # the whole block, as the original may contain quotes itself
        ['\n'.join(marked)],
        marked,
        [] if marked else re.findall(r'["“]([^"“”]+)["”]', block) + re.findall(r'`([^`]+)`', block),
    ]
    for reading in readings:
        quotes = [q for q in dict.fromkeys(_squash(x).strip('"“”`* ') for x in reading) if q]
        if quotes and all(any(q in text for text in texts) for q in quotes):
            return quotes
    return []


def _habits(draft: str) -> list[str]:
    """Each habit in section 1, together with the evidence lines under it."""
    start = re.search(r'관찰된\s*(?:대화\s*)?습관', draft)
    section = draft[start.end():] if start else ''
    end = re.search('Before', section, re.I)
    habits = []
    for line in (section[:end.start()] if end else section).split('\n'):
        if not line.strip():
            continue
        belongs = line[0].isspace() or re.match(r'[-*•\s]*(?:근거\s*턴|\[K\d|연구 근거)', line)
        if habits and belongs:
            habits[-1] += ' ' + line
        else:
            habits.append(line)
    return habits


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
        if any(r.get('controls') for r in results):
            return {'comparisons': results}
        return {'comparisons': results, 'note': '점수가 있는 대조 대화가 없습니다. 성공 사례와 비교했다고 쓰지 마세요. '
                                                '다른 대화가 있으면 find_patterns와 inspect_turn으로 직접 비교하세요.'}

    topic_guide = '\n'.join(f'- {name}: {label}' for name, label in load_knowledge()['topics'].items())

    @tool(description='Look up curated research and vendor-guide cards for coaching habits, with counter-evidence. '
                      f'Cite them as [K1]. topics must come from this list:\n{topic_guide}')
    def find_evidence(topics: list[str]) -> dict:
        return find_cards(topics)

    @tool
    def validate_coaching(draft_markdown: str, evidence_ids: list[str], session_id: str) -> dict:
        """Validate turn citations, [K1] evidence cards, exact Before quotes, required Korean sections and secret/path leaks before final output."""
        issues, verified = [], []
        s = get(session_id)
        if not s:
            return dict(passed=False, issues=['unknown_session'], verified_ids=[])
        def ids_of(record):
            return {t['id'] for t in record.get('turns', [])} | {a['id'] for a in record.get('answers', [])} | {seg['id'] for a in record.get('answers', []) for seg in a.get('segments', [])}
        def user_text(ref):
            sid, tid = ref.rsplit(':', 1) if ':' in ref else (session_id, ref)
            return next((t.get('text', '') for t in sessions.get(sid, {}).get('turns', []) if t['id'] == tid), '')
        listed = {ref.strip(' []') for ref in evidence_ids}
        listed_cards = {ref for ref in listed if re.fullmatch(r'K\d+', ref)}
        refs = (listed - listed_cards) | set(re.findall(r'(?<![\w.])(?:[\w-]{1,64}:)?[UA]\d+(?:\.\d+)?\b', draft_markdown))
        if not refs:
            issues.append('근거 턴 ID가 필요합니다.')
        for ref in sorted(refs):
            sid, tid = ref.rsplit(':', 1) if ':' in ref else (session_id, ref)
            if sid in sessions and tid in ids_of(sessions[sid]):
                verified.append(ref)
            else:
                issues.append(f'존재하지 않는 근거: {ref}')
        cited = cited_cards(draft_markdown)
        for ref in sorted(cited | listed_cards):
            if ref in card_ids():
                verified.append(ref)
            else:
                issues.append(f'존재하지 않는 근거 카드: {ref}')
        if not cited and NO_EVIDENCE not in draft_markdown:
            issues.append(f'습관마다 [K1] 형식의 근거 카드 또는 "{NO_EVIDENCE}"을 표시해야 합니다.')
        for label, first, then in [('관찰된 습관', r'관찰된\s*(?:대화\s*)?습관', ''), ('근거 턴', r'근거\s*턴', ''), ('Before->After', 'Before', 'After'), ('다음 대화 규칙', r'다음\s*대화', '규칙')]:
            found = re.search(first, draft_markdown, re.I)
            if not found or not re.search(then, draft_markdown[found.end():], re.I):
                issues.append(f'필수 섹션 누락: {label}')
        turns = s.get('turns', [])
        texts = [_squash(t.get('text', '')) for t in turns]
        quotes = [_real_quotes(block, texts) for block in _before_blocks(draft_markdown)]
        if not quotes or not all(quotes):
            issues.append(f'Before는 지금 받은 요청이 아니라 {session_id}의 사용자 턴 원문을 따옴표 또는 인용 블록으로 정확히 인용해야 합니다.')
        # Imported sessions get this label from a rough word match, so only bundled ones are held to it
        if s.get('source') not in ('pasted', 'imported'):
            for q in (q for found in quotes for q in found):
                hits = [i for i, text in enumerate(texts) if q in text]
                if hits and all(turns[i].get('relation') == '교정' for i in hits):
                    cause = next((t['id'] for t in reversed(turns[:hits[0]]) if t.get('relation') != '교정'), None)
                    if cause:
                        issues.append(f'{turns[hits[0]]["id"]}은 앞 발화를 바로잡은 턴이라 Before로 쓸 수 없습니다. 원인이 된 앞 턴({cause})을 고치세요.')
        for habit in _habits(draft_markdown):
            if ERROR_WORD.search(habit) and TOOL_WORD.search(habit):
                cited_turns = re.findall(r'(?<![\w.])(?:[\w-]{1,64}:)?U\d+', habit)
                if not any(USER_ERROR.search(user_text(ref)) for ref in cited_turns):
                    issues.append(f'도구 에러를 사용자 습관으로 적었지만 근거 턴({", ".join(cited_turns) or "없음"})에서 사용자는 에러를 말하지 않았습니다. 이 습관을 빼세요.')
        if LEAK.search(re.sub(r'\b(?:https?|file)://', '', draft_markdown)):  # the filter reads "s:/" as a drive path
            issues.append('비밀 키 또는 로컬 경로 노출 가능성')
        return dict(passed=not issues, issues=issues, verified_ids=verified)

    return [get_tree, inspect_turn, find_patterns, compare_cases, find_evidence, validate_coaching]
