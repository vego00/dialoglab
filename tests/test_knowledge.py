import pytest
from fastapi.testclient import TestClient

import app as module
from agent_core.knowledge import find_cards, load_knowledge
from agent_core.store import parse_chat
from agent_core.tools import make_tools

FIELDS = {'id', 'kind', 'topics', 'strength', 'principle', 'finding', 'limits', 'source_title', 'source_url', 'checked_at', 'counter_ids'}


def draft(evidence):
    return f'## 관찰된 대화 습관\n조건을 나눠 말함. 근거 턴 U1 {evidence}\n## Before → After\nBefore: "버튼을 만들어 줘"\nAfter: 파란 버튼\n## 다음 대화 개인 규칙\n조건을 모은다.'


def validate(evidence, ids=('U1',)):
    session = parse_chat('User: 버튼을 만들어 줘\nAssistant: 네')
    tool = next(t for t in make_tools({'s': {**session, 'id': 's'}}) if t.name == 'validate_coaching')
    return tool.invoke(dict(draft_markdown=draft(evidence), evidence_ids=list(ids), session_id='s'))


def test_cards_are_consistent():
    data = load_knowledge()
    cards = {c['id']: c for c in data['cards']}
    assert len(cards) == len(data['cards']) == 14
    for card in cards.values():
        assert set(card) == FIELDS
        assert card['strength'] in ('강함', '중간', '약함') and card['source_url'].startswith('https://')
        assert all(cards[i]['kind'] == 'counter' for i in card['counter_ids'])
        assert bool(card['topics']) == (card['kind'] == 'principle')
    assert {t for c in cards.values() for t in c['topics']} == set(data['topics'])


def test_find_cards_includes_counter_evidence():
    result = find_cards(['scattered_requirements'])
    assert [c['id'] for c in result['cards']] == ['K1', 'K11', 'K12']
    assert 'source_url' not in result['cards'][0]
    assert [c['id'] for c in find_cards(['bare_recheck', 'tool_error'])['cards']] == ['K9', 'K14']


def test_find_cards_unknown_topic():
    result = find_cards(['없는 상황', ' long_context '])
    assert result['unknown_topics'] == ['없는 상황']
    assert 'tool_error' in result['available_topics']
    assert result['cards'][0]['id'] == 'K7'


def test_find_evidence_tool_lists_topics_for_the_model():
    tool = next(t for t in make_tools({}) if t.name == 'find_evidence')
    assert all(topic in tool.description for topic in load_knowledge()['topics'])
    assert tool.invoke({'topics': ['ambiguous_request']})['cards'][0]['id'] == 'K3'


@pytest.mark.parametrize('evidence', ['[K1]', '[K1, K3]', '연구 근거 없음, 대화 관찰에 따른 제안', '[K1] 참고로 K99 모델과 K8s'])
def test_validate_accepts_evidence(evidence):
    assert validate(evidence)['issues'] == []


@pytest.mark.parametrize('evidence', ['[K99]', '[K1, K99]', '', 'K1'])
def test_validate_rejects_bad_evidence(evidence):
    assert not validate(evidence)['passed']


def test_validate_accepts_card_ids_in_evidence_ids():
    result = validate('[K1]', ['U1', 'K1', '[K3]'])
    assert result['passed'] and {'U1', 'K1', 'K3'} <= set(result['verified_ids'])
    assert not validate('[K1]', ['U1', 'K99'])['passed']


def test_knowledge_api_keeps_links():
    cards = TestClient(module.app).get('/api/knowledge').json()['cards']
    assert len(cards) == 14 and cards[0]['source_url'] == 'https://arxiv.org/abs/2505.06120'
