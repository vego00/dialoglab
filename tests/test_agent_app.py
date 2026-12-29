import asyncio
import copy
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as module
from agent_core import agent, share
from agent_core.store import CHATGPT_MARKUP, _build_session, parse_chat, normalize_pasted
from agent_core.tools import make_tools, TOOL_NAMES


@pytest.fixture
def store():
    a = parse_chat('User: 버튼을 만들어 줘\nAssistant: 만들었습니다\nUser: 아니 색상이 빠졌어\nAssistant: 수정했습니다\nUser: 결과를 보여줘\nAssistant: 결과입니다', '버튼 UI')
    a.update(id='sess-01', agent='Codex')
    a['metrics'].update(harness_score=55, tool_errors=1)
    a['tool_errors'] = [{'tool': 'Bash', 'snippet': 'failed', 'after_turn': 'U2'}]
    b = copy.deepcopy(a)
    b.update(id='sess-02', title='버튼 UI control')
    b['metrics'].update(harness_score=95, correction_turns=0)
    return {a['id']: a, b['id']: b}


@pytest.fixture
def tools(store):
    return {t.name: t for t in make_tools(store)}


@pytest.fixture
def client(monkeypatch, store):
    monkeypatch.setattr(module, 'sessions', lambda: copy.deepcopy(store))
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    module._requests.clear()
    module._share_requests.clear()
    return TestClient(module.app)


def draft():
    return '## 관찰된 대화 습관\n근거 턴 U1, A1.1 [K1]\n## Before → After\nBefore: "버튼을 만들어 줘"\nAfter: 버튼을 만들어 줘. 색상은 [확인 필요]\n## 다음 대화 개인 규칙\n조건을 먼저 확인한다.'


def test_get_tree(tools):
    result = tools['get_tree'].invoke({'session_id': 'sess-01'})
    assert result['turns'][0]['id'] == 'U1'
    assert result['tool_error_count'] == 1
    assert result['metrics']['harness_score'] == 55
    assert tools['get_tree'].invoke({'session_id': 'bad'})['error'] == 'unknown_session'


def test_inspect(tools):
    result = tools['inspect_turn'].invoke({'session_id': 'sess-01', 'turn_id': 'U2', 'radius': 0})
    assert result['turns'][0]['text'] == '아니 색상이 빠졌어'
    assert result['answers'][0]['segments'][0]['text'] == '수정했습니다'
    assert len(result['tool_errors']) == 1 and result['can_expand']
    assert not tools['inspect_turn'].invoke({'session_id': 'sess-01', 'turn_id': 'U2', 'radius': 10})['can_expand']
    assert tools['inspect_turn'].invoke({'session_id': 'sess-01', 'turn_id': 'U99'})['error']
    assert tools['inspect_turn'].invoke({'session_id': 'bad', 'turn_id': 'U1'})['error']


def test_patterns(tools):
    result = tools['find_patterns'].invoke({'agent': 'Codex', 'min_corrections': 1, 'keyword': '색상'})
    assert result['denominator'] == 2 and result['matched_count'] == 1
    assert result['pattern_counts']['tool_error'] == 2
    assert tools['find_patterns'].invoke({'thrashing_only': True})['matched_count'] == 0
    assert tools['find_patterns'].invoke({'agent': 'missing'})['denominator'] == 0


def test_compare(tools):
    result = tools['compare_cases'].invoke({'case_ids': ['sess-01', 'bad']})['comparisons']
    assert result[0]['controls'][0]['session_id'] == 'sess-02'
    assert result[0]['controls'][0]['turn_ids'] == ['U1', 'U2', 'U3']
    assert result[1]['error'] == 'unknown_session'
    assert not tools['compare_cases'].invoke({'case_ids': ['sess-01'], 'control_min_harness': 100})['comparisons'][0]['controls']


def test_validate_pass(tools):
    result = tools['validate_coaching'].invoke(dict(draft_markdown=draft() + '\n반례 sess-02:U1', evidence_ids=['U1'], session_id='sess-01'))
    assert result['passed'] and 'sess-02:U1' in result['verified_ids']


@pytest.mark.parametrize('text', [draft() + ' U99', draft().replace('버튼을 만들어 줘"', '없는 원문"'), draft() + ' C:\\Users\\private', draft() + ' sk-abcdefghijklmnop', '근거 U1', draft() + ' sess-02:A99.1'])
def test_validate_fail(tools, text):
    assert not tools['validate_coaching'].invoke(dict(draft_markdown=text, evidence_ids=[], session_id='sess-01'))['passed']


@pytest.mark.parametrize('raw', ['User: hello\nAssistant: hi\nUser: wrong, try again', '나: 안녕\nAI: 네\n나: 아니 다시', 'Q: hello\nA: hi\nQ: incorrect', 'Human: hello\nAssistant: hi\nHuman: you missed it', 'hello\n\nhi\n\nfix this'])
def test_parse_formats(client, raw):
    response = client.post('/api/pasted/parse', json={'raw_text': raw})
    assert response.status_code == 200
    s = response.json()
    assert s['id'] == 'pasted-custom' and len(s['turns']) == 2
    assert s['metrics']['correction_turns'] == 1
    assert s['turns'][1]['parent'] == 'U1'
    assert s['metrics']['harness_score'] is None


def test_normalization(store):
    result = normalize_pasted(store['sess-01'])
    assert result['id'] == 'pasted-custom'
    assert result['metrics']['harness_score'] is None


def test_builder(monkeypatch, store):
    model, builder = Mock(), Mock(return_value='agent')
    monkeypatch.setattr(agent, 'ChatOpenAI', model)
    monkeypatch.setattr(agent, 'create_deep_agent', builder)
    assert agent.build_agent('test-key', store) == 'agent'
    model.assert_called_once_with(model='gpt-5.4-mini', api_key='test-key', streaming=True, timeout=60, max_retries=1)
    kwargs = builder.call_args.kwargs
    assert [t.name for t in kwargs['tools']] == TOOL_NAMES
    assert isinstance(kwargs['backend'], agent.StateBackend)
    assert isinstance(kwargs['middleware'][0], agent.TodoListMiddleware)


def test_actual_graph_build(store):
    graph = agent.build_agent('sk-test-not-real', store)
    assert hasattr(graph, 'astream_events')
    assert 'tools' in graph.get_graph().nodes


def test_routes(client):
    assert client.get('/').status_code == 200
    h = client.get('/api/health').json()
    assert h['session_count'] == 2 and h['engine'] == 'create_deep_agent'
    assert not h['has_server_key']
    assert client.get('/api/sessions').json()[0]['turn_count'] == 3
    assert client.get('/api/sessions/sess-01').json()['answers']
    assert client.get('/api/sessions/nope').status_code == 404


def events(response):
    assert response.headers['content-type'].startswith('text/event-stream')
    return [(block.splitlines()[0][7:], json.loads(block.splitlines()[1][6:])) for block in response.text.strip().split('\n\n')]


def test_no_key(client):
    result = events(client.post('/api/chat/stream', json={'message': '분석', 'session_id': 'sess-01'}))
    assert [e[0] for e in result] == ['meta', 'error', 'done']
    assert result[1][1]['code'] == 'missing_api_key'


class FakeAgent:
    async def astream_events(self, inputs, config, version):
        assert config['recursion_limit'] == module.RECURSION_LIMIT and config['recursion_limit'] >= 80 and version == 'v2'
        for event in [
            dict(event='on_tool_start', name='write_todos', run_id='r1', data={'input': {'todos': [{'content': '분석', 'status': 'in_progress'}]}}),
            dict(event='on_tool_end', name='write_todos', run_id='r1', data={'output': 'ok'}),
            dict(event='on_tool_end', name='validate_coaching', run_id='r2', data={'output': SimpleNamespace(content=json.dumps({'passed': True, 'issues': [], 'verified_ids': ['U1']}))}),
            dict(event='on_chat_model_stream', data={'chunk': SimpleNamespace(content='한국어 코칭\n두 줄')}),
            dict(event='on_chain_end', data={'output': {'files': {'/AGENTS.md': {'content': '규칙'}, '/regression-evals.jsonl': {'content': ['{}']}}}}),
        ]:
            yield event


def test_stream(client, monkeypatch):
    factory = Mock(return_value=FakeAgent())
    monkeypatch.setattr(module, 'build_agent', factory)
    result = events(client.post('/api/chat/stream', json={'message': '분석', 'api_key': 'private-key', 'session_id': 'sess-01'}))
    assert [e[0] for e in result] == ['meta', 'tool_start', 'todo', 'tool_end', 'tool_end', 'validation', 'delta', 'artifacts', 'done']
    assert result[-2][1]['files'][0] == {'path': '/AGENTS.md', 'content': '규칙'}
    assert result[-1][1] == {'ok': True}
    assert factory.call_args.args[0] == 'private-key'
    assert 'private-key' not in str(result)


def test_rate_limit_and_byok(client, monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'server-key')
    monkeypatch.setattr(module, 'RATE_LIMIT', 1)
    monkeypatch.setattr(module, 'build_agent', lambda *a: FakeAgent())
    assert client.post('/api/chat/stream', json={'message': '분석', 'session_id': 'sess-01'}).status_code == 200
    assert client.post('/api/chat/stream', json={'message': '분석', 'session_id': 'sess-01'}).status_code == 429
    assert client.post('/api/chat/stream', json={'message': '분석', 'session_id': 'sess-01', 'api_key': 'byok-key'}).status_code == 200


def test_invalid_body_does_not_echo_key(client):
    response = client.post('/api/chat/stream', json={'message': [], 'api_key': 'private-value'})
    assert response.status_code == 422 and 'private-value' not in response.text


def test_stream_failure(client, monkeypatch):
    def broken(*args):
        raise ValueError('secret-key')
    monkeypatch.setattr(module, 'build_agent', broken)
    result = events(client.post('/api/chat/stream', json={'message': '분석', 'session_id': 'sess-01', 'api_key': 'secret-key'}))
    assert result[-2][1]['code'] == 'agent_error'
    assert 'secret-key' not in str(result)


def test_timeout(client, monkeypatch):
    import asyncio
    class SlowAgent:
        async def astream_events(self, *a, **kw):
            await asyncio.sleep(.1)
            yield {}
    monkeypatch.setattr(module, 'BUDGET_SECONDS', .01)
    monkeypatch.setattr(module, 'build_agent', lambda *a: SlowAgent())
    result = events(client.post('/api/chat/stream', json={'message': '분석', 'session_id': 'sess-01', 'api_key': 'key'}))
    assert result[-2][1]['code'] == 'timeout'


def test_multiformat_chatgpt_korean_and_english_text(client):
    ko = "나의 말:\nFastAPI 만들어줘\nChatGPT의 말:\n만들었습니다\n나의 말:\n아니 테스트 빠졌어 다시 고쳐줘\nChatGPT의 말:\n추가했습니다"
    r1 = client.post('/api/pasted/parse', json={'raw_text': ko})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1['detected_format'] == 'chatgpt_text' and d1['agent'] == 'ChatGPT'
    assert len(d1['turns']) == 2 and d1['metrics']['correction_turns'] == 1

    en = "You said:\nBuild a chart\nChatGPT said:\nDone\nYou said:\nThat is wrong, fix axis\nChatGPT said:\nFixed"
    r2 = client.post('/api/pasted/parse', json={'raw_text': en})
    assert r2.status_code == 200 and r2.json()['agent'] == 'ChatGPT' and len(r2.json()['turns']) == 2


def test_multiformat_chatgpt_export_json_multi_sessions(client):
    export = [
        {
            "title": "첫 대화",
            "current_node": "n3",
            "mapping": {
                "n1": {"parent": None, "message": {"author": {"role": "user"}, "content": {"parts": ["API 만들어줘"]}}},
                "n2": {"parent": "n1", "message": {"author": {"role": "assistant"}, "content": {"parts": ["완료"]}}},
                "n3": {"parent": "n2", "message": {"author": {"role": "user"}, "content": {"parts": ["아니 에러 처리 누락"]}}},
            },
        },
        {
            "title": "둘째 대화",
            "current_node": "m2",
            "mapping": {
                "m1": {"parent": None, "message": {"author": {"role": "user"}, "content": {"parts": ["SQL 최적화해줘"]}}},
                "m2": {"parent": "m1", "message": {"author": {"role": "assistant"}, "content": {"parts": ["인덱스 추가"]}}},
            },
        },
    ]
    res = client.post('/api/pasted/parse', json={'raw_text': json.dumps(export), 'filename': 'conversations.json'})
    assert res.status_code == 200
    body = res.json()
    assert body['detected_format'] == 'chatgpt_export'
    assert len(body['sessions']) == 2
    assert body['sessions'][0]['id'] == 'import-01' and body['sessions'][0]['agent'] == 'ChatGPT'
    assert body['sessions'][1]['id'] == 'import-02'


def test_multiformat_claude_export_and_jsonl_and_openai_array(client):
    claude_export = [
        {
            "name": "클로드 설계",
            "chat_messages": [
                {"sender": "human", "text": "아키텍처 짜줘"},
                {"sender": "assistant", "text": "초안입니다"},
                {"sender": "human", "text": "다시 수정해줘"},
            ],
        }
    ]
    r_c = client.post('/api/pasted/parse', json={'raw_text': json.dumps(claude_export)})
    assert r_c.status_code == 200 and r_c.json()['detected_format'] == 'claude_export'
    assert r_c.json()['sessions'][0]['agent'] == 'Claude' and len(r_c.json()['sessions'][0]['turns']) == 2

    jsonl = '\n'.join([
        json.dumps({"type": "user", "message": {"role": "user", "content": "테스트 실행해줘"}}),
        json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "실행 완료"}]}}),
        json.dumps({"type": "user", "message": {"role": "user", "content": "틀렸어 다시 해줘"}}),
    ])
    r_j = client.post('/api/pasted/parse', json={'raw_text': jsonl, 'filename': 'session.jsonl'})
    assert r_j.status_code == 200 and r_j.json()['detected_format'] == 'session_jsonl'
    assert len(r_j.json()['turns']) == 2

    arr = [
        {"role": "user", "content": "제미나이 질문"},
        {"role": "model", "content": "답변입니다"},
    ]
    r_a = client.post('/api/pasted/parse', json={'raw_text': json.dumps(arr)})
    assert r_a.status_code == 200 and r_a.json()['detected_format'] == 'messages_json'
    assert r_a.json()['agent'] == 'Gemini'


def test_stream_accepts_multiple_imported_sessions(client, monkeypatch):
    captured = {}
    def fake_build(key, store):
        captured['ids'] = set(store.keys())
        return FakeAgent()
    monkeypatch.setattr(module, 'build_agent', fake_build)
    s1 = parse_chat('User: 첫번째\nAssistant: 답', '하나')
    s1['id'] = 'import-01'
    s2 = parse_chat('User: 두번째\nAssistant: 답', '둘')
    s2['id'] = 'import-02'
    r = client.post('/api/chat/stream', json={'message': '비교해줘', 'api_key': 'k', 'session_id': 'import-02', 'pasted_sessions': [s1, s2]})
    assert r.status_code == 200
    assert {'import-01', 'import-02'}.issubset(captured['ids'])


def test_safe_payload_masks_arbitrary_objects():
    class FakeCommand:
        def __str__(self):
            return "Command(update={'todos': [{'content': 'check sk-secret1234567890abcd'}]})"
    out = module.safe_payload(FakeCommand(), 'my-live-key')
    assert isinstance(out, str) and 'sk-secret1234567890abcd' not in out and '[REDACTED]' in out


def test_normalize_pasted_preserves_multiple_answers_per_turn():
    raw = {
        'title': 'multi-ans',
        'turns': [{'id': 'U1', 'text': '질문1'}, {'id': 'U2', 'text': '질문2'}],
        'answers': [
            {'id': 'A1', 'after_turn': 'U1', 'segments': [{'id': 'A1.1', 'text': '답1-1'}]},
            {'id': 'A2', 'after_turn': 'U1', 'segments': [{'id': 'A2.1', 'text': '답1-2'}]},
            {'id': 'A3', 'after_turn': 'U2', 'segments': [{'id': 'A3.1', 'text': '답2-1'}]},
        ],
    }
    norm = normalize_pasted(raw)
    assert len(norm['answers']) == 3
    assert [a['after_turn'] for a in norm['answers']] == ['U1', 'U1', 'U2']
    assert norm['turns'][1]['after'] == 2


def test_jsonl_skips_tool_results_and_codex_environment_context(client):
    lines = [
        json.dumps({'type': 'response_item', 'payload': {'role': 'user', 'content': '<environment_context>cwd</environment_context>'}}),
        json.dumps({'type': 'response_item', 'payload': {'role': 'user', 'content': '진짜 첫 질문'}}),
        json.dumps({'type': 'user', 'message': {'role': 'user', 'content': [{'type': 'tool_result', 'content': 'ignored output'}]}}),
        json.dumps({'type': 'response_item', 'payload': {'role': 'assistant', 'content': '답변'}}),
    ]
    res = client.post('/api/pasted/parse', json={'raw_text': '\n'.join(lines), 'filename': 'trace.jsonl'})
    assert res.status_code == 200
    assert [t['text'] for t in res.json()['turns']] == ['진짜 첫 질문']


def test_gemini_contents_and_malformed_json_no_500(client):
    gem = {'contents': [{'role': 'user', 'parts': [{'text': '제미나이 질문'}]}, {'role': 'model', 'parts': [{'text': '제미나이 답변'}]}]}
    r_g = client.post('/api/pasted/parse', json={'raw_text': json.dumps(gem)})
    assert r_g.status_code == 200 and r_g.json()['detected_format'] == 'gemini_json'

    bad_map = {'title': 'broken', 'current_node': 'n1', 'mapping': {'n1': None, 'n2': {'message': None}}}
    assert client.post('/api/pasted/parse', json={'raw_text': json.dumps(bad_map)}).status_code == 422

    unknown_json = {'foo': 'bar', 'nested': [1, 2, 3]}
    assert client.post('/api/pasted/parse', json={'raw_text': json.dumps(unknown_json)}).status_code == 422


def test_real_deep_agent_handles_eight_sequential_tool_calls(store):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    class ToolCallingFakeChat(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    replies = [
        AIMessage(content='', tool_calls=[{'id': 'c1', 'name': 'write_todos', 'args': {'todos': [{'content': 'step1', 'status': 'in_progress'}]}}]),
        AIMessage(content='', tool_calls=[{'id': 'c2', 'name': 'get_tree', 'args': {'session_id': 'sess-01'}}]),
        AIMessage(content='', tool_calls=[{'id': 'c3', 'name': 'inspect_turn', 'args': {'session_id': 'sess-01', 'turn_id': 'U1', 'radius': 1}}]),
        AIMessage(content='', tool_calls=[{'id': 'c4', 'name': 'find_patterns', 'args': {'agent': 'ALL'}}]),
        AIMessage(content='', tool_calls=[{'id': 'c5', 'name': 'compare_cases', 'args': {'case_ids': ['sess-01']}}]),
        AIMessage(content='', tool_calls=[{'id': 'c6', 'name': 'validate_coaching', 'args': {'draft_markdown': 'bad draft', 'evidence_ids': [], 'session_id': 'sess-01'}}]),
        AIMessage(content='', tool_calls=[{'id': 'c7', 'name': 'validate_coaching', 'args': {'draft_markdown': draft(), 'evidence_ids': ['U1'], 'session_id': 'sess-01'}}]),
        AIMessage(content='', tool_calls=[{'id': 'c8', 'name': 'write_file', 'args': {'file_path': '/AGENTS.md', 'content': '# Rule\nAlways check constraints.'}}]),
        AIMessage(content=draft()),
    ]
    fake_model = ToolCallingFakeChat(messages=iter(replies))
    graph = agent.create_deep_agent(
        model=fake_model,
        tools=make_tools(store),
        system_prompt=agent.SYSTEM_PROMPT,
        middleware=[agent.TodoListMiddleware()],
        backend=agent.StateBackend(),
    )
    out = graph.invoke({'messages': [('user', '분석해줘')]}, config={'recursion_limit': module.RECURSION_LIMIT})
    assert '관찰된 대화 습관' in out['messages'][-1].content
    assert '/AGENTS.md' in out.get('files', {})


@pytest.mark.parametrize('quoted', ['@"노트.txt" 이걸로 "버튼"을 만들어 줘', '@\\"노트.txt\\" 이걸로 \\"버튼\\"을 만들어 줘'])
def test_validate_accepts_before_that_contains_quotes(store, quoted):
    store['sess-01']['turns'][0]['text'] = '@"노트.txt" 이걸로 "버튼"을 만들어 줘'
    validate = next(t for t in make_tools(store) if t.name == 'validate_coaching')
    text = draft().replace('버튼을 만들어 줘"', quoted + '"', 1)
    assert validate.invoke(dict(draft_markdown=text, evidence_ids=['U1'], session_id='sess-01'))['issues'] == []
    changed = text.replace('이걸로', '그걸로')
    assert not validate.invoke(dict(draft_markdown=changed, evidence_ids=['U1'], session_id='sess-01'))['passed']


def validate_before(store, quote):
    validate = next(t for t in make_tools(store) if t.name == 'validate_coaching')
    text = draft().replace('버튼을 만들어 줘"', quote + '"', 1)
    return validate.invoke(dict(draft_markdown=text, evidence_ids=['U1'], session_id='sess-01'))['issues']


def test_validate_rejects_rewriting_a_correcting_turn(store):
    store['sess-01']['source'] = 'log'
    issues = validate_before(store, '아니 색상이 빠졌어')
    assert len(issues) == 1 and 'U2' in issues[0] and 'U1' in issues[0]
    assert validate_before(store, '버튼을 만들어 줘') == []


@pytest.mark.parametrize('source', ['pasted', 'imported'])
def test_validate_does_not_trust_correction_labels_of_imported_sessions(store, source):
    store['sess-01']['source'] = source
    assert validate_before(store, '아니 색상이 빠졌어') == []


def test_validate_allows_correcting_first_turn(store):
    store['sess-01'].update(source='log', turns=store['sess-01']['turns'][1:])
    validate = next(t for t in make_tools(store) if t.name == 'validate_coaching')
    text = draft().replace('버튼을 만들어 줘"', '아니 색상이 빠졌어"', 1).replace('U1', 'U2')
    assert validate.invoke(dict(draft_markdown=text, evidence_ids=['U2'], session_id='sess-01'))['issues'] == []


def test_claude_code_jsonl_skips_api_request_copies(client):
    rows = [
        {'type': 'user', 'message': {'role': 'user', 'content': '버튼 만들어줘'}},
        {'type': 'api-request-blob', 'message': {'role': 'user', 'content': '버튼 만들어줘'}},
        {'type': 'assistant', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': '만들었습니다'}]}},
    ]
    raw = '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)
    s = client.post('/api/pasted/parse', json={'raw_text': raw, 'filename': 'x.jsonl'}).json()
    assert [t['text'] for t in s['turns']] == ['버튼 만들어줘']
    assert len(s['answers']) == 1


SHARE_ID = '01234567-89ab-4cde-8f01-23456789abcd'


def shared_conversation():
    def node(parent, role, text, **extra):
        return {'parent': parent, 'message': {'author': {'role': role}, 'content': {'parts': [text]}, **extra}}
    return {'title': '눈길 여행', 'current_node': 'e', 'mapping': {
        'a': node(None, 'user', '눈 오는데 괜찮을까'),
        'b': node('a', 'assistant', 'search("눈 예보")', recipient='web.run'),
        'c': node('b', 'assistant', '숨긴 내용', metadata={'is_visually_hidden_from_conversation': True}),
        'd': node('c', 'assistant', '괜찮습니다 \ue200cite\ue202turn1\ue201', recipient='all'),
        'e': node('d', 'user', '아니 저녁에'),
    }}


def use_share_response(monkeypatch, handler):
    monkeypatch.setattr(module, 'fetch_share', lambda url: share.fetch_share(url, httpx.MockTransport(handler)))


def test_share_link_import(client, monkeypatch):
    seen = []
    use_share_response(monkeypatch, lambda r: seen.append(str(r.url)) or httpx.Response(200, json=shared_conversation()))
    response = client.post('/api/share/import', json={'url': f' https://chatgpt.com/share/{SHARE_ID}?utm=x '})
    assert response.status_code == 200
    assert seen == [f'https://chatgpt.com/backend-anon/share/{SHARE_ID}']
    s = response.json()['session']
    assert s['title'] == '눈길 여행' and [t['text'] for t in s['turns']] == ['눈 오는데 괜찮을까', '아니 저녁에']
    assert [a['segments'][0]['text'] for a in s['answers']] == ['괜찮습니다']


@pytest.mark.parametrize('url', [
    'https://claude.ai/share/' + SHARE_ID, 'http://169.254.169.254/share/' + SHARE_ID,
    f'https://chatgpt.com.evil.test/share/{SHARE_ID}', f'https://evil.test/?https://chatgpt.com/share/{SHARE_ID}',
    f'https://chatgpt.com/share/{SHARE_ID}/../../x', 'https://chatgpt.com/share/abc'])
def test_share_link_rejects_other_urls(client, monkeypatch, url):
    use_share_response(monkeypatch, lambda r: pytest.fail('must not fetch'))
    assert client.post('/api/share/import', json={'url': url}).status_code == 422


@pytest.mark.parametrize('reply', [
    httpx.Response(404), httpx.Response(403, text='<html>'), httpx.Response(302, headers={'location': 'http://127.0.0.1/'}),
    httpx.Response(200, text='<html>'), httpx.Response(200, json={}), httpx.Response(200, content=b' ' * (share.MAX_BYTES + 1))])
def test_share_link_failures(client, monkeypatch, reply):
    use_share_response(monkeypatch, lambda r: reply)
    response = client.post('/api/share/import', json={'url': f'https://chatgpt.com/share/{SHARE_ID}'})
    assert response.status_code == 502 and '주세요' in response.json()['detail']


def test_share_link_rate_limit(client, monkeypatch):
    use_share_response(monkeypatch, lambda r: httpx.Response(200, json=shared_conversation()))
    codes = [client.post('/api/share/import', json={'url': f'https://chatgpt.com/share/{SHARE_ID}'}).status_code for _ in range(21)]
    assert codes == [200] * 20 + [429]


def test_share_link_bad_urls_do_not_use_up_the_limit(client, monkeypatch):
    use_share_response(monkeypatch, lambda r: httpx.Response(200, json=shared_conversation()))
    for _ in range(25):
        assert client.post('/api/share/import', json={'url': 'https://chatgpt.com/share/abc'}).status_code == 422
    assert client.post('/api/share/import', json={'url': f'https://chatgpt.com/share/{SHARE_ID}'}).status_code == 200


def test_share_limit_does_not_fill_the_chat_limit(monkeypatch):
    monkeypatch.setattr(module, '_share_requests', {f'ip{i}': module.deque([time.monotonic()]) for i in range(10_000)})
    monkeypatch.setattr(module, '_requests', {})
    assert not module.allow_request('new', module._share_requests)
    assert module.allow_request('new')


def test_share_link_total_time_is_limited(monkeypatch):
    class Drip(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(100):
                await asyncio.sleep(0.05)
                yield b' '
    monkeypatch.setattr(share, 'MAX_SECONDS', 0.3)
    started = time.perf_counter()
    with pytest.raises(share.ShareUnavailable):
        share.fetch_share(f'https://chatgpt.com/share/{SHARE_ID}', httpx.MockTransport(lambda r: httpx.Response(200, stream=Drip())))
    assert time.perf_counter() - started < 3


@pytest.mark.parametrize('raw', ['x' + '\n' * 8000 + 'x', '\n' * 8000 + 'x'])
def test_blank_lines_do_not_stall_parsing(raw):
    started = time.perf_counter()
    parse_chat(raw)
    assert time.perf_counter() - started < 2


def test_unclosed_chatgpt_markup_does_not_stall_and_keeps_text():
    started = time.perf_counter()
    CHATGPT_MARKUP.sub('', '\ue200' * 100_000)
    assert time.perf_counter() - started < 2
    assert CHATGPT_MARKUP.sub('', '앞 \ue200cite 본문 \ue200cite\ue202turn1\ue201 뒤') == '앞 \ue200cite 본문  뒤'


@pytest.mark.parametrize('text', ['\n' * 8000, 'Before' + ' ' * 8000, 'x Before:' * 3000, '다음 대화' * 3000, '-' * 20_000, 'Before: ' + '“' * 20_000, 'Before: "a' + '\n' * 8000])
def test_validate_does_not_stall(tools, text):
    started = time.perf_counter()
    tools['validate_coaching'].invoke(dict(draft_markdown='x' + text + 'x', evidence_ids=['U1'], session_id='sess-01'))
    assert time.perf_counter() - started < 2


def parse(client, data, filename='x.json'):
    raw = data if isinstance(data, str) else json.dumps(data)
    return client.post('/api/pasted/parse', json={'raw_text': raw, 'filename': filename})


def test_half_emoji_is_replaced(client):
    conv = shared_conversation()
    conv['title'] = '여행 \ud83d'
    conv['mapping']['a']['message']['content']['parts'] = ['끝 \ud83d']
    session = parse(client, conv).json()['session']
    assert session['title'] == '여행 \ufffd' and session['turns'][0]['text'] == '끝 \ufffd'


@pytest.mark.parametrize('metadata', [['x'], 'x', 1])
def test_chatgpt_metadata_of_any_type(client, metadata):
    conv = shared_conversation()
    conv['mapping']['a']['message']['metadata'] = metadata
    assert parse(client, conv).status_code == 200


@pytest.mark.parametrize('created', ['[1]', '1' + '0' * 400, '"x"'])
def test_chatgpt_create_time_of_any_type(client, created):
    conv = shared_conversation()
    del conv['current_node']
    conv['mapping']['a']['message']['create_time'] = '@@'
    assert parse(client, json.dumps(conv).replace('"@@"', created)).status_code == 200


@pytest.mark.parametrize('content, expected', [
    ('<pasted_content id="a1">긴 로그</pasted_content id="a1">\n이게 왜 이래?', '이게 왜 이래?'),
    ('<pasted_content id="a1">이것만 붙였어</pasted_content id="a1">', '이것만 붙였어'),
    ('<div> 가 왜 안 보여?', '<div> 가 왜 안 보여?'),
    ('<command-name>/x</command-name>\n<command-args>a</command-args> 이어서 해줘', '이어서 해줘'),
    ([{'type': 'text', 'text': '<system-reminder>규칙</system-reminder>'}, {'type': 'text', 'text': '고쳐줘'}], '고쳐줘'),
    ([{'type': 'text', 'text': '고쳐줘'}, {'type': 'text', 'text': '<ide_selection>코드</ide_selection>'}], '고쳐줘'),
    ([{'type': 'input_text', 'text': '<image name=[Image #1]>'}, {'type': 'input_text', 'text': '</image>'}, {'type': 'input_text', 'text': '이 화면'}], '이 화면'),
    ('<system-reminder>닫히지 않음', None), ('<task-notification>끝</task-notification>', None), ('# AGENTS.md instructions for x', None)])
def test_log_system_tags(client, content, expected):
    rows = [{'type': 'user', 'message': {'role': 'user', 'content': '첫 질문'}}, {'type': 'user', 'message': {'role': 'user', 'content': content}}]
    codex = [{'type': 'response_item', 'payload': r['message']} for r in rows]
    for log in (rows, codex):
        turns = parse(client, '\n'.join(json.dumps(r) for r in log), 'x.jsonl').json()['turns']
        assert [t['text'] for t in turns] == ['첫 질문'] + ([expected] if expected else [])


def test_log_skips_compact_summary(client):
    rows = [{'type': 'user', 'isCompactSummary': True, 'message': {'role': 'user', 'content': 'the wrong summary'}},
            {'type': 'user', 'message': {'role': 'user', 'content': '이어서'}}]
    turns = parse(client, '\n'.join(json.dumps(r) for r in rows), 'x.jsonl').json()['turns']
    assert [t['text'] for t in turns] == ['이어서']


@pytest.mark.parametrize('messages, cut', [([('user', 'a')], False), ([('user', 'a' * 2001)], True), ([('user', 'a'), ('assistant', 'b' * 1201)], True),
                                           ([('user', 'a')] * 81, True), ([('user', 'a')] + [('assistant', 'b')] * 121, True)])
def test_session_reports_when_it_was_cut(messages, cut):
    assert _build_session(messages)['truncated'] is cut


def test_only_the_cut_answer_is_marked():
    answers = _build_session([('user', 'q'), ('assistant', 'a' * 1200), ('assistant', 'a' * 1201)])['answers']
    assert [a['truncated'] for a in answers] == [False, True]


SHIPPED = next(iter(module.sessions().values()))
# Invented turns that are hard to quote exactly
HARD_TEXTS = {
    'line-breaks': '표를 두 개로 나눠줘\n\n첫 표는 과목별\n둘째 표는 요일별',
    'double-quotes': '@"[LOCAL_PATH] 시간표.csv" 열어서 "합계" 칸은 빼고 "평균"만 남겨줘',
    'ends-with-quote': '버튼 이름을 "저장하고 닫기"',
    'web-link': 'https://docs.example.test/guide?page=2 여기 나온 순서대로 해줘\nhttp://example.test 는 무시하고',
    'file-link': '메모는 file://[LOCAL_PATH]/메모.txt 에 있어',
    'placeholders': '[Image #1] 1. [안내문]([LINK_DOCS])   2. [](https://img.example.test/a?b=1&c=2) 이 둘만 써',
    'own-blockquote': '> 어제 받은 답변\n이 부분이 이해가 안 가',
    'markdown': '# 제목\n- `print("hi")` 줄은 **그대로** 두고\n- 나머지는 지워줘',
    'spacing': '칸을\t\t맞춰서   세 줄로  \n   써줘',
    'curly-quotes': '“둥근 따옴표”로 바꿔줘',
    'after-line': '순서를 바꿔줘\nAfter 라는 줄이 위로 오게',
}
def bundled(session_id, texts, corrections=()):
    turns = [dict(id=f'U{i}', text=text, after=i - 1, topic='시험', relation='교정' if f'U{i}' in corrections else '이어감',
                  target=None, parent=None, column=0, sentiment='neutral') for i, text in enumerate(texts, 1)]
    metrics = dict(correction_turns=len(corrections), harness_score=None, satisfaction_score=None, tool_success_rate=None)
    return dict(id=session_id, title='시험 대화', agent='Claude', source='example', turns=turns, answers=[], tool_errors=[], metrics=metrics)


HARD = bundled('sess-01', HARD_TEXTS.values())
SMALL = bundled('small', ['책 목록을 정리해줘', '빌린 날 기준으로 세어줘', '아 빌린 날 아니고 다 읽은 날', '그래프도 그려줘', '원그래프 말고 막대로'], ('U3', 'U5'))
BUNDLED = {s['id']: s for s in (HARD, SMALL)}
QUOTE_FORMATS = {
    'plain': lambda text: f'- Before: "{text}"\n  After: "고친 문장"',
    'spaced': lambda text: f'**Before:** " {text} "\n**After:** "고친 문장"',
    'blockquote': lambda text: 'Before:\n' + '\n'.join(f'> {line}' for line in text.split('\n')) + '\n\nAfter:\n> 고친 문장',
}


def validate_bundled(session_id, rewrite, habit='- 조건을 나눠 말합니다. 근거 턴: U1 [K1]'):
    validate = next(t for t in make_tools(BUNDLED) if t.name == 'validate_coaching')
    text = f'1. 관찰된 대화 습관\n{habit}\n\n2. Before → After 프롬프트 리라이트\n{rewrite}\n\n3. 다음 대화 개인 규칙\n- 한 번에 말한다.'
    return validate.invoke(dict(draft_markdown=text, evidence_ids=['U1'], session_id=session_id))['issues']


@pytest.mark.parametrize('style', QUOTE_FORMATS)
@pytest.mark.parametrize('session_id, text', [
    pytest.param('sess-01', text, id=name) for name, text in HARD_TEXTS.items()])
def test_validate_accepts_exact_quotes(session_id, text, style):
    assert validate_bundled(session_id, QUOTE_FORMATS[style](text)) == []


@pytest.mark.parametrize('style', QUOTE_FORMATS)
@pytest.mark.parametrize('text', ['아무도 하지 않은 말입니다', '현재 선택한 세션(sess-01)의 대화 트리를 조사해서\n코칭해줘.', ' ', '가짜 "합계" 문장'])
def test_validate_rejects_invented_before(text, style):
    assert any('원문' in issue for issue in validate_bundled('sess-01', QUOTE_FORMATS[style](text)))


def test_validate_rejects_a_real_quote_next_to_an_invented_one():
    real, fake = QUOTE_FORMATS['plain'](BUNDLED['sess-01']['turns'][1]['text']), QUOTE_FORMATS['plain']('지어낸 말')
    assert validate_bundled('sess-01', real + '\n' + fake)


TOOL_BLAME = [
    '- 도구 실행 실패가 뒤따랐지만, 그 실패 원인을 설명하지 않은 채 다음 수정으로 넘어가는 장면이 있습니다. 근거 턴: {} [K9]',
    '- 도구 실행 에러가 난 뒤 에러 내용 자체를 충분히 정리하지 않은 채 다음 작업으로 넘어가는 흐름이 있습니다.\n  - 근거 턴: {} [K9]',
]


def tool_error_issues(store, habit):
    validate = next(t for t in make_tools(store) if t.name == 'validate_coaching')
    text = draft().replace('근거 턴 U1, A1.1 [K1]', habit)
    return validate.invoke(dict(draft_markdown=text, evidence_ids=['U1'], session_id='sess-01'))['issues']


@pytest.mark.parametrize('habit', TOOL_BLAME)
def test_validate_rejects_blaming_the_user_for_tool_errors(store, habit):
    issues = tool_error_issues(store, habit.format('U1, U3'))
    assert len(issues) == 1 and '도구 에러' in issues[0] and 'U1, U3' in issues[0]


@pytest.mark.parametrize('habit', TOOL_BLAME)
@pytest.mark.parametrize('said', ['실행했더니 에러가 났어', 'npm test failed 라고 나와', '버튼이 안 돼', 'Traceback (most recent call last)'])
def test_validate_accepts_tool_error_habit_when_the_user_mentioned_it(store, habit, said):
    store['sess-01']['turns'][2]['text'] = said
    assert tool_error_issues(store, habit.format('U1, U3')) == []


@pytest.mark.parametrize('habit', ['- 답변의 오류를 짧게만 지적합니다. 근거 턴: U1 [K9]', '- 도구를 지정하지 않습니다. 근거 턴: U1 [K5]\n- 다시 확인하라고만 합니다. 근거 턴: U2 [K9]'])
def test_validate_leaves_other_habits_alone(store, habit):
    assert tool_error_issues(store, habit) == []


@pytest.mark.parametrize('leak', ['C:\\Users\\x', 'file:///D:/work', '/home/x/', 'https://a.test/?api_key=abcdef123'])
def test_validate_still_reports_leaks(store, leak):
    issues = tool_error_issues(store, f'- 습관. 근거 턴: U1 [K1] {leak}')
    assert issues == ['비밀 키 또는 로컬 경로 노출 가능성']


@pytest.mark.parametrize('text', ['\nBefore: "' * 2000, 'Before: "a' + '"b' * 10_000, 'Before:' + '\n> ' * 6000, 'Before: "' + '\n' * 20_000, '관찰된 습관' + '\n근거 턴 U1 도구 실패' * 1000])
def test_validate_quotes_and_habits_do_not_stall(tools, text):
    started = time.perf_counter()
    tools['validate_coaching'].invoke(dict(draft_markdown=text, evidence_ids=['U1'], session_id='sess-01'))
    assert time.perf_counter() - started < 2


def test_only_one_example_is_bundled(client, monkeypatch):
    monkeypatch.undo()
    listed = client.get('/api/sessions').json()
    assert len(listed) == 1 and listed[0]['title'].startswith('예시') and listed[0]['source'] == 'example'
    assert [listed[0]['metrics'][k] for k in ('harness_score', 'satisfaction_score', 'tool_success_rate')] == [None] * 3


def test_example_is_consistent():
    # Holds for any example: every link in the tree leads somewhere and the counts match
    turns, answers = SHIPPED['turns'], SHIPPED['answers']
    ids = [t['id'] for t in turns]
    assert ids == [f'U{i}' for i in range(1, len(turns) + 1)] and SHIPPED['open_at'] in ids
    known = set(ids) | {a['id'] for a in answers}
    assert all(t['parent'] in ids for t in turns if t['parent']) and all(a['after_turn'] in ids for a in answers)
    assert all(t['target'].split('.')[0] in known for t in turns if t['target'])
    m = SHIPPED['metrics']
    assert m['correction_turns'] == sum(t['relation'] == '교정' for t in turns) and m['human_turns'] == len(turns)
    assert m['correction_rate'] == round(100 * m['correction_turns'] / len(turns), 1)


def test_example_holds_no_account_or_home_path():
    text = json.dumps(SHIPPED, ensure_ascii=False)
    assert not re.search(r'[\w.]+@[\w.]+\.\w+|(?<![a-z])[A-Za-z]:[\\/]|/(?:Users|home)/|faviconV2', text)


@pytest.mark.parametrize('turn, cause', [('U3', 'U2'), ('U5', 'U4')])
def test_corrections_point_to_the_turn_before(turn, cause):
    text = next(t['text'] for t in SMALL['turns'] if t['id'] == turn)
    issues = validate_bundled('small', QUOTE_FORMATS['plain'](text))
    assert len(issues) == 1 and f'({cause})' in issues[0]


def test_tools_work_with_a_single_unscored_session():
    tools = {t.name: t for t in make_tools({'small': SMALL})}
    assert tools['get_tree'].invoke({'session_id': 'small'})['metrics']['harness_score'] is None
    patterns = tools['find_patterns'].invoke({'min_corrections': 1})
    assert patterns['denominator'] == patterns['matched_count'] == 1
    result = tools['compare_cases'].invoke({'case_ids': ['small']})
    assert result['comparisons'][0]['controls'] == [] and '비교' in result['note']


def test_compare_cases_has_no_note_when_controls_exist(tools):
    assert 'note' not in tools['compare_cases'].invoke({'case_ids': ['sess-01']})


@pytest.fixture
def agent_store(client, monkeypatch):
    seen = {}

    class FakeAgent:
        async def astream_events(self, *args, **kwargs):
            return
            yield
    monkeypatch.setattr(module, 'build_agent', lambda key, sessions: seen.update(sessions) or FakeAgent())
    return seen


def test_chat_without_a_conversation_does_not_pick_one(client, agent_store):
    response = client.post('/api/chat/stream', json={'message': '분석', 'api_key': 'k'})
    assert response.status_code == 422 and '대화' in response.json()['detail']
    assert agent_store == {}


@pytest.mark.parametrize('active, expected', [('import-01', {'import-01'}), (None, {'import-01'}), ('sess-01', {'sess-01', 'sess-02'})])
def test_imported_conversations_are_not_mixed_with_bundled_ones(client, agent_store, active, expected):
    mine = {**parse_chat('User: 안녕\nAssistant: 네'), 'id': 'import-01'}
    response = client.post('/api/chat/stream', json={'message': '분석', 'api_key': 'k', 'session_id': active, 'pasted_sessions': [mine]})
    assert response.status_code == 200 and set(agent_store) == expected
