import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as module
from agent_core import agent
from agent_core.store import parse_chat, normalize_pasted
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
    return TestClient(module.app)


def draft():
    return '## 관찰된 대화 습관\n근거 턴 U1, A1.1\n## Before → After\nBefore: "버튼을 만들어 줘"\nAfter: 버튼을 만들어 줘. 색상은 [확인 필요]\n## 다음 대화 개인 규칙\n조건을 먼저 확인한다.'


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
    result = events(client.post('/api/chat/stream', json={'message': '분석'}))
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
    assert client.post('/api/chat/stream', json={'message': '분석'}).status_code == 200
    assert client.post('/api/chat/stream', json={'message': '분석'}).status_code == 429
    assert client.post('/api/chat/stream', json={'message': '분석', 'api_key': 'byok-key'}).status_code == 200


def test_invalid_body_does_not_echo_key(client):
    response = client.post('/api/chat/stream', json={'message': [], 'api_key': 'private-value'})
    assert response.status_code == 422 and 'private-value' not in response.text


def test_stream_failure(client, monkeypatch):
    def broken(*args):
        raise ValueError('secret-key')
    monkeypatch.setattr(module, 'build_agent', broken)
    result = events(client.post('/api/chat/stream', json={'message': '분석', 'api_key': 'secret-key'}))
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
    result = events(client.post('/api/chat/stream', json={'message': '분석', 'api_key': 'key'}))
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
