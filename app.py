import asyncio
import json
import logging
import os
import time
from collections import deque
from pathlib import Path
from threading import Lock

logger = logging.getLogger('dialoglab')

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, SecretStr
from langsmith import tracing_context

try:
    from .agent_core.agent import MODEL, build_agent
    from .agent_core.knowledge import load_knowledge
    from .agent_core.share import ShareUnavailable, fetch_share, share_id
    from .agent_core.store import LEAK, load_sessions, normalize_pasted, parse_chat, parse_import
    from .agent_core.tools import TOOL_NAMES
except ImportError:
    from agent_core.agent import MODEL, build_agent
    from agent_core.knowledge import load_knowledge
    from agent_core.share import ShareUnavailable, fetch_share, share_id
    from agent_core.store import LEAK, load_sessions, normalize_pasted, parse_chat, parse_import
    from agent_core.tools import TOOL_NAMES

ROOT = Path(__file__).resolve().parent
app = FastAPI(title='DialogLab')
BUDGET_SECONDS = 160
RECURSION_LIMIT = 80
RATE_LIMIT = 20
_requests = {}
_share_requests = {}
_rate_lock = Lock()


def sessions():
    return load_sessions(ROOT / 'data' / 'snapshot.json')


class ParseRequest(BaseModel):
    raw_text: str = Field(min_length=1, max_length=2_000_000)
    filename: str = Field(default='', max_length=200)
    title: str = Field(default='', max_length=200)


class ShareRequest(BaseModel):
    url: str = Field(min_length=1, max_length=500)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12_000)
    history: list[dict] = Field(default_factory=list, max_length=30)
    session_id: str | None = Field(default=None, max_length=200)
    turn_id: str | None = Field(default=None, max_length=50)
    pasted_session: dict | None = None
    pasted_sessions: list[dict] | None = None
    api_key: SecretStr | None = None


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    # Pydantic errors normally echo input, which may contain a BYOK secret.
    return JSONResponse(status_code=422, content={'detail': '요청 형식 또는 길이를 확인하세요.'})


@app.get('/')
def index():
    path = ROOT / 'static' / 'index.html'
    return FileResponse(path) if path.exists() else {'app': 'DialogLab', 'status': 'frontend_pending'}


@app.get('/api/health')
def health():
    return dict(ok=True, app='DialogLab', model=MODEL, engine='create_deep_agent', tools=TOOL_NAMES,
                has_server_key=bool(os.getenv('OPENAI_API_KEY')), session_count=len(sessions()))


@app.get('/api/knowledge')
def knowledge():
    return {'cards': load_knowledge()['cards']}


@app.get('/api/sessions')
def session_list():
    return [{**{k: s.get(k) for k in ('id', 'agent', 'model', 'workspace', 'title', 'source', 'started_at', 'metrics')},
             'turn_count': len(s.get('turns', []))} for s in sessions().values()]


@app.get('/api/sessions/{session_id}')
def session_detail(session_id: str):
    result = sessions().get(session_id)
    if result is None:
        raise HTTPException(404, 'Session not found')
    return result


@app.post('/api/pasted/parse')
def pasted_parse(body: ParseRequest):
    try:
        parsed = parse_import(body.raw_text, body.filename, body.title)
    except ValueError as err:
        raise HTTPException(422, str(err))
    first = parsed['session']
    if not first['turns']:
        raise HTTPException(422, '사용자 턴이 필요합니다.')
    return {**first, 'detected_format': parsed['detected_format'], 'session': first, 'sessions': parsed['sessions']}


@app.post('/api/share/import')
def share_import(body: ShareRequest, request: Request):
    try:
        share_id(body.url)
    except ValueError as err:
        raise HTTPException(422, str(err))
    if not allow_request(client_ip(request), _share_requests):
        raise HTTPException(429, '공유 링크는 한 시간에 20번까지 불러올 수 있습니다.', headers={'Retry-After': '3600'})
    try:
        session = fetch_share(body.url)
    except ShareUnavailable as err:
        raise HTTPException(502, str(err))
    return {'detected_format': 'chatgpt_share', 'session': session, 'sessions': [session]}


def client_ip(request: Request) -> str:
    # Vercel overwrites this header. Outside Vercel trust the direct peer only.
    ip = request.headers.get('x-vercel-forwarded-for', '').split(',')[0].strip() if os.getenv('VERCEL') else ''
    return ip or (request.client.host if request.client else 'unknown')


def allow_request(ip: str, requests: dict | None = None) -> bool:
    requests = _requests if requests is None else requests
    now = time.monotonic()
    with _rate_lock:
        for key in list(requests):
            queue = requests[key]
            while queue and queue[0] <= now - 3600:
                queue.popleft()
            if not queue:
                del requests[key]
        if ip not in requests and len(requests) >= 10_000:
            return False
        queue = requests.setdefault(ip, deque())
        if len(queue) >= RATE_LIMIT:
            return False
        queue.append(now)
        return True


def sse(event, data):
    return f'event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n'


def tool_output(value):
    value = getattr(value, 'content', value)
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def safe_payload(value, key):
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        return {k: safe_payload(v, key) for k, v in value.items() if k not in ('api_key', 'authorization')}
    if isinstance(value, (list, tuple)):
        return [safe_payload(v, key) for v in value]
    text = value if isinstance(value, str) else str(value)
    return LEAK.sub('[REDACTED]', text.replace(key, '[REDACTED]')) if key else LEAK.sub('[REDACTED]', text)


@app.post('/api/chat/stream')
async def chat_stream(body: ChatRequest, request: Request):
    byok = body.api_key.get_secret_value().strip() if body.api_key else ''
    effective_key = byok or os.getenv('OPENAI_API_KEY', '').strip()
    store = sessions()
    imported_ids: list[str] = []
    if body.pasted_sessions:
        for idx, raw_s in enumerate(body.pasted_sessions[:12], 1):
            try:
                raw_id = str(raw_s.get('id') or '') if isinstance(raw_s, dict) else ''
                safe_id = raw_id if raw_id in ('pasted-custom',) or (raw_id.startswith('import-') and raw_id[7:].isdigit()) else f'import-{idx:02d}'
                pasted = normalize_pasted(raw_s, override_id=safe_id)
            except (ValueError, TypeError, AttributeError):
                raise HTTPException(422, '불러온 대화 형식이 올바르지 않습니다.')
            store[pasted['id']] = pasted
            imported_ids.append(pasted['id'])
    elif body.pasted_session:
        try:
            pasted = normalize_pasted(body.pasted_session)
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(422, '붙여넣은 대화 형식이 올바르지 않습니다.')
        store[pasted['id']] = pasted
        imported_ids.append(pasted['id'])
    active_id = body.session_id or (imported_ids[0] if imported_ids else None)
    if not active_id:
        raise HTTPException(422, '먼저 대화를 불러오거나 예시 대화를 열어 주세요.')
    if active_id not in store:
        raise HTTPException(404, 'Session not found')
    # The bundled example is not the visitor's, so it must not count towards patterns in their own conversations
    store = {sid: s for sid, s in store.items() if (sid in imported_ids) == (active_id in imported_ids)}
    if effective_key and not byok:
        if not allow_request(client_ip(request)):
            raise HTTPException(429, '서버 키 사용은 IP당 시간당 20회로 제한됩니다.', headers={'Retry-After': '3600'})

    async def generate():
        def emit(event, value):
            return sse(event, safe_payload(value, effective_key))
        yield emit('meta', dict(model=MODEL, engine='create_deep_agent', session_id=active_id, tools=TOOL_NAMES))
        if not effective_key:
            yield emit('error', dict(code='missing_api_key', message='OpenAI API 키를 입력하거나 서버 키를 설정하세요.'))
            yield emit('done', dict(ok=False))
            return
        files, validated = {}, False
        try:
            async with asyncio.timeout(BUDGET_SECONDS):
                # Disable optional tracing for this request without mutating process environment.
                with tracing_context(enabled=False):
                    agent = build_agent(effective_key, store)
                    history = [dict(role=h['role'], content=str(h.get('content', ''))[:12_000]) for h in body.history if h.get('role') in ('user', 'assistant')]
                    messages = history + [dict(role='user', content=f'활성 session_id: {active_id}; turn_id: {body.turn_id or "첫 턴"}\n요청: {body.message}')]
                    async for event in agent.astream_events({'messages': messages}, config={'recursion_limit': RECURSION_LIMIT, 'callbacks': []}, version='v2'):
                        if await request.is_disconnected():
                            return
                        kind, name, data = event.get('event'), event.get('name', ''), event.get('data', {})
                        run_id = str(event.get('run_id', ''))
                        if kind == 'on_tool_start':
                            inputs = data.get('input', {})
                            yield emit('tool_start', dict(name=name, run_id=run_id, input=inputs))
                            if name == 'write_todos':
                                yield emit('todo', dict(todos=inputs.get('todos', []) if isinstance(inputs, dict) else []))
                        elif kind == 'on_tool_end':
                            output = tool_output(data.get('output'))
                            yield emit('tool_end', dict(name=name, run_id=run_id, output=output))
                            if name == 'validate_coaching':
                                validated = isinstance(output, dict) and output.get('passed') is True
                                yield emit('validation', output)
                        elif kind == 'on_chat_model_stream':
                            chunk = data.get('chunk')
                            content = getattr(chunk, 'content', '')
                            text = content if isinstance(content, str) else ''.join(c.get('text', '') for c in content if isinstance(c, dict) and c.get('type') == 'text')
                            if text:
                                yield emit('delta', dict(text=text))
                        elif kind == 'on_chain_end':
                            output = data.get('output')
                            if isinstance(output, dict) and isinstance(output.get('files'), dict):
                                files.update(output['files'])
            artifacts = []
            for path, value in files.items():
                if value is None:
                    continue
                content = value.get('content', '') if isinstance(value, dict) else str(value)
                artifacts.append(dict(path=path, content='\n'.join(content) if isinstance(content, list) else content))
            yield emit('artifacts', dict(files=artifacts))
            if not validated:
                yield emit('error', dict(code='validation_required', message='근거 검증이 완료되지 않았습니다. 결과를 확정된 코칭으로 사용하지 마세요.'))
            yield emit('done', dict(ok=validated))
        except TimeoutError:
            yield emit('error', dict(code='timeout', message='실행 시간 제한에 도달했습니다. 범위를 줄여 다시 요청하세요.'))
            yield emit('done', dict(ok=False))
        except Exception as exc:
            # Log only exception class name so secrets/prompts are never written to logs.
            logger.warning('agent_stream_failed: %s', type(exc).__name__)
            yield emit('error', dict(code='agent_error', message='에이전트 실행을 완료하지 못했습니다. 키와 요청을 확인하세요.'))
            yield emit('done', dict(ok=False))

    return StreamingResponse(generate(), media_type='text/event-stream', headers={'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no'})
