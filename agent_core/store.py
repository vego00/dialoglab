import json
import re
from datetime import datetime, timezone
from pathlib import Path

CORRECTION = re.compile(
    r"아니(?!면)|다시(?!\s*한번\s*고마)|틀렸|누락|빠졌|하지\s*말|수정해|고쳐|원한\s*게|"
    r"\b(?:not what|incorrect|wrong|instead|you missed|try again|fix)\b",
    re.I,
)
LEAK = re.compile(
    r"sk-[A-Za-z0-9_-]{12,}|(?:api[_ -]?key|password|secret)\s*[:=]\s*[^\s\[<]{6,}|[A-Za-z]:[\\/]|/(?:Users|home|private|etc)/",
    re.I,
)

# Multi-format speaker prefixes (ChatGPT KO/EN, Claude, Gemini, Generic, Markdown headings)
SPEAKER_RE = re.compile(
    r"^[^\S\n]*(?:#{1,4}\s*)?(?:\*\*)?"  # not \s: runs of blank lines would take quadratic time
    r"(나의\s*말|ChatGPT의\s*말|You\s+said|ChatGPT\s+said|Claude\s+said|Gemini\s+said|"
    r"User|Assistant|Human|Model|ChatGPT|Claude|Gemini|Codex|나|AI|질문|답변|Q|A)"
    r"(?:\*\*)?\s*(?:[:：]|$)\s*",
    re.I | re.M,
)

# ChatGPT wraps citations and widgets in private-use characters that only its own UI renders
CHATGPT_MARKUP = re.compile("\ue200[^\ue200\ue201]*\ue201")
LONE_SURROGATE = re.compile("[\ud800-\udfff]")  # half an emoji, which cannot be sent as UTF-8

# Blocks that Claude Code and Codex put in front of what the person typed. static/index.html has the same list.
SYSTEM_TAG = re.compile(
    r"\s*<(/?)(system-reminder|command-(?:name|message|args|contents)|local-command-(?:stdout|stderr|caveat)|"
    r"bash-(?:input|stdout|stderr)|task-notification|subagent_notification|user-prompt-submit-hook|"
    r"ide_(?:opened_file|selection|diagnostics)|browser_instruction|environment_context|user_instructions|"
    r"INSTRUCTIONS|user_shell_command|turn_aborted|image|pasted_content)\b[^>]*>"
)

USER_SPEAKERS = {"나의 말", "you said", "user", "human", "나", "질문", "q"}


def load_sessions(path: Path) -> dict:
    if not path.exists():
        return {}
    return {s["id"]: s for s in json.loads(path.read_text(encoding="utf-8-sig")).get("sessions", [])}


def _build_session(
    messages: list[tuple[str, str]],
    *,
    session_id: str = "pasted-custom",
    title: str = "",
    agent: str = "사용자 입력",
    source: str = "pasted",
    workspace: str = "imported",
) -> dict:
    turns, answers = [], []
    truncated = False
    clean_title = LONE_SURROGATE.sub("\ufffd", title).strip()[:120]
    topic_label = clean_title[:28] if clean_title else (agent if agent != "사용자 입력" else "불러온 대화")
    budget_chars = 55_000
    used_chars = 0

    for role, raw in messages:
        text = LONE_SURROGATE.sub("\ufffd", str(raw or "")).strip()
        if not text:
            continue
        if used_chars >= budget_chars:
            truncated = True
            break
        if role == "user":
            if len(turns) >= 80:
                truncated = True
                break
            n = len(turns) + 1
            clipped = text[:2000]
            truncated = truncated or len(text) > 2000
            used_chars += len(clipped)
            correction = bool(CORRECTION.search(clipped))
            turns.append(
                dict(
                    id=f"U{n}",
                    text=clipped,
                    after=len(answers),
                    topic=topic_label,
                    relation="교정" if correction else ("새 주제" if n == 1 else "이어감"),
                    target=f"U{n - 1}" if n > 1 else None,
                    parent=f"U{n - 1}" if n > 1 else None,
                    column=0,
                    confidence="규칙",
                    reason="대화 순서와 교정 어휘 기반 휴리스틱",
                    sentiment="correction" if correction else "neutral",
                )
            )
        else:
            if len(answers) >= 120:
                truncated = True
                continue
            n = len(answers) + 1
            clipped = text[:1200]
            truncated = truncated or len(text) > 1200
            used_chars += len(clipped)
            answers.append(
                dict(
                    id=f"A{n}",
                    after_turn=turns[-1]["id"] if turns else None,
                    segments=[dict(id=f"A{n}.1", text=clipped)],
                    truncated=len(text) > 1200,
                )
            )

    corrections = sum(t["sentiment"] == "correction" for t in turns)
    count = len(turns)
    auto_title = turns[0]["text"].replace("\n", " ").strip()[:64] if turns else "불러온 대화"
    return dict(
        id=session_id,
        agent=agent,
        model="imported",
        workspace=workspace,
        session_kind="direct",
        started_at=datetime.now(timezone.utc).isoformat(),
        title=clean_title or auto_title,
        source=source,
        turns=turns,
        answers=answers,
        tool_errors=[],
        truncated=truncated,
        metrics=dict(
            turn_count=count,
            human_turns=count,
            correction_turns=corrections,
            correction_rate=round(100 * corrections / max(count, 1), 1),
            is_thrashing=corrections >= 3 and corrections / max(count, 1) >= 0.3,
            tool_calls=0,
            tool_errors=0,
            tool_success_rate=None,
            satisfaction_score=None,
            harness_score=None,
            skills_used=[],
            estimated=True,
        ),
    )


def _extract_text(content, *, skip_tool_results: bool = False) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        if skip_tool_results and content.get("type") == "tool_result":
            return ""
        if "parts" in content and isinstance(content["parts"], list):
            parts = []
            for p in content["parts"]:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict) and isinstance(p.get("text"), str):
                    parts.append(p["text"])
            return "\n".join(parts).strip()
        if isinstance(content.get("text"), str):
            return content["text"].strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if skip_tool_results and itype in ("tool_result", "tool_use", "thinking"):
                    continue
                if itype in (None, "text", "input_text", "output_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif not skip_tool_results and isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(parts).strip()
    return ""


def _strip_system_tags(text: str) -> str:
    """Drop leading system blocks and keep what the person typed after them."""
    if text.lstrip().startswith("# AGENTS.md"):
        return ""
    pos, pasted = 0, ""
    while match := SYSTEM_TAG.match(text, pos):
        pos = match.end()
        if match[1]:
            continue
        end = text.find(f"</{match[2]}", pos)
        close = text.find(">", end) if end >= 0 else -1
        if close < 0:
            return ""
        if match[2] == "pasted_content":
            pasted = text[pos:end]
        pos = close + 1
    return text[pos:].strip() or pasted.strip()


def _log_text(content) -> str:
    items = content if isinstance(content, list) else [content]
    parts = [_strip_system_tags(_extract_text([x] if isinstance(content, list) else x, skip_tool_results=True)) for x in items]
    return "\n".join(p for p in parts if p)


def _created_at(node: dict) -> float:
    msg = node.get("message")
    try:
        return float(msg.get("create_time") or 0) if isinstance(msg, dict) else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _parse_chatgpt_conv(conv: dict) -> tuple[str, list[tuple[str, str]]]:
    mapping = conv.get("mapping")
    if not isinstance(mapping, dict):
        return "", []
    ordered_nodes = []
    cur_id = conv.get("current_node")
    if isinstance(cur_id, str) and isinstance(mapping.get(cur_id), dict):
        seen = set()
        while isinstance(cur_id, str) and isinstance(mapping.get(cur_id), dict) and cur_id not in seen:
            seen.add(cur_id)
            node = mapping[cur_id]
            ordered_nodes.append(node)
            cur_id = node.get("parent")
        ordered_nodes.reverse()
    else:
        valid_nodes = [n for n in mapping.values() if isinstance(n, dict)]
        ordered_nodes = sorted(valid_nodes, key=_created_at)
    msgs: list[tuple[str, str]] = []
    for node in ordered_nodes:
        msg = node.get("message")
        if not isinstance(msg, dict):
            continue
        author = msg.get("author")
        role = str(author.get("role") or "").lower() if isinstance(author, dict) else ""
        if role not in ("user", "assistant"):
            continue
        # Skip calls addressed to tools (e.g. "web.run") and messages ChatGPT hides from the person
        metadata = msg.get("metadata")
        hidden = isinstance(metadata, dict) and metadata.get("is_visually_hidden_from_conversation")
        if hidden or msg.get("recipient") not in (None, "all"):
            continue
        txt = CHATGPT_MARKUP.sub("", _extract_text(msg.get("content"))).strip()
        if txt:
            msgs.append((role, txt))
    return str(conv.get("title") or "").strip(), msgs


def _parse_claude_conv(conv: dict) -> tuple[str, list[tuple[str, str]]]:
    raw_msgs = conv.get("chat_messages")
    if not isinstance(raw_msgs, list):
        return "", []
    msgs: list[tuple[str, str]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        sender = str(m.get("sender") or m.get("role") or "").lower()
        if sender in ("human", "user"):
            role = "user"
        elif sender in ("assistant", "claude"):
            role = "assistant"
        else:
            continue
        txt = _extract_text(m.get("text") if m.get("text") else m.get("content"), skip_tool_results=True)
        if txt:
            msgs.append((role, txt))
    return str(conv.get("name") or conv.get("title") or "").strip(), msgs


def _parse_json_payload(data, title_override: str = "") -> tuple[str, list[dict]] | None:
    # 1. ChatGPT export (dict or list of dicts with "mapping")
    if isinstance(data, dict) and isinstance(data.get("mapping"), dict):
        data = [data]
    if isinstance(data, list) and any(isinstance(x, dict) and isinstance(x.get("mapping"), dict) for x in data):
        out = []
        dict_items = [x for x in data if isinstance(x, dict) and isinstance(x.get("mapping"), dict)]
        for conv in dict_items:
            if len(out) >= 10:
                break
            ctitle, msgs = _parse_chatgpt_conv(conv)
            if any(r == "user" for r, _ in msgs):
                sid = f"import-{len(out) + 1:02d}"
                out.append(
                    _build_session(
                        msgs,
                        session_id=sid,
                        title=title_override if (len(dict_items) == 1 and title_override) else ctitle,
                        agent="ChatGPT",
                        source="imported",
                        workspace="chatgpt-export",
                    )
                )
        if out:
            return "chatgpt_export", out

    # 2. Claude export (dict or list of dicts with "chat_messages")
    if isinstance(data, dict) and isinstance(data.get("chat_messages"), list):
        data = [data]
    if isinstance(data, list) and any(isinstance(x, dict) and isinstance(x.get("chat_messages"), list) for x in data):
        out = []
        dict_items = [x for x in data if isinstance(x, dict) and isinstance(x.get("chat_messages"), list)]
        for conv in dict_items:
            if len(out) >= 10:
                break
            ctitle, msgs = _parse_claude_conv(conv)
            if any(r == "user" for r, _ in msgs):
                sid = f"import-{len(out) + 1:02d}"
                out.append(
                    _build_session(
                        msgs,
                        session_id=sid,
                        title=title_override if (len(dict_items) == 1 and title_override) else ctitle,
                        agent="Claude",
                        source="imported",
                        workspace="claude-export",
                    )
                )
        if out:
            return "claude_export", out

    # 3. Gemini API {"contents": [{"role": "user"|"model", "parts": [{"text": "..."}]}]}
    if isinstance(data, dict) and isinstance(data.get("contents"), list):
        msgs: list[tuple[str, str]] = []
        for item in data["contents"]:
            if not isinstance(item, dict):
                continue
            r = str(item.get("role") or "").lower()
            if r == "user":
                role = "user"
            elif r in ("model", "assistant"):
                role = "assistant"
            else:
                continue
            txt = _extract_text(item)
            if txt:
                msgs.append((role, txt))
        if any(r == "user" for r, _ in msgs):
            return "gemini_json", [
                _build_session(
                    msgs,
                    session_id="pasted-custom",
                    title=title_override,
                    agent="Gemini",
                    source="imported",
                    workspace="gemini-import",
                )
            ]

    # 4. OpenAI / Anthropic / Gemini messages JSON array
    if isinstance(data, dict) and isinstance(data.get("messages"), list):
        data = data["messages"]
    if isinstance(data, list) and any(isinstance(x, dict) and ("role" in x or "sender" in x) for x in data):
        msgs = []
        detected_agent = "Imported"
        for item in data:
            if not isinstance(item, dict):
                continue
            r = str(item.get("role") or item.get("sender") or "").lower()
            if r == "model":
                detected_agent = "Gemini"
            if r in ("user", "human"):
                role = "user"
            elif r in ("assistant", "model", "ai", "chatgpt", "claude"):
                role = "assistant"
            else:
                continue
            txt = _extract_text(item.get("content") or item.get("parts") or item.get("text"))
            if txt:
                msgs.append((role, txt))
        if any(r == "user" for r, _ in msgs):
            return "messages_json", [
                _build_session(
                    msgs,
                    session_id="pasted-custom",
                    title=title_override,
                    agent=detected_agent,
                    source="imported",
                    workspace="json-import",
                )
            ]
    return None


def _parse_jsonl(raw_text: str, title_override: str = "") -> tuple[str, list[dict]] | None:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) < 1 or not lines[0].startswith("{"):
        return None
    msgs: list[tuple[str, str]] = []
    agent = "Claude"
    parsed_any = 0
    for ln in lines[:4000]:
        if not ln.startswith("{"):
            continue
        try:
            obj = json.loads(ln)
        except (ValueError, RecursionError):
            continue
        if not isinstance(obj, dict):
            continue
        parsed_any += 1
        if obj.get("isMeta") or obj.get("isSidechain") or obj.get("isCompactSummary"):
            continue
        # Codex JSONL response_item
        if obj.get("type") == "response_item" and isinstance(obj.get("payload"), dict):
            agent = "Codex"
            p = obj["payload"]
            r = str(p.get("role") or "").lower()
            if r in ("user", "assistant"):
                txt = _log_text(p.get("content"))
                if txt:
                    msgs.append((r, txt))
            continue
        # Claude Code JSONL or generic role/content lines
        # (Claude Code also logs copies of each message under types such as "api-request-blob")
        if isinstance(obj.get("message"), dict) and obj.get("type") not in (None, "message", "user", "human", "assistant", "model"):
            continue
        msg_obj = obj.get("message") if isinstance(obj.get("message"), dict) else obj
        r = str(msg_obj.get("role") or obj.get("type") or "").lower()
        if r in ("user", "human"):
            role = "user"
        elif r in ("assistant", "model"):
            role = "assistant"
        else:
            continue
        txt = _log_text(msg_obj.get("content") if msg_obj.get("content") is not None else obj.get("text"))
        if txt:
            msgs.append((role, txt))
    if parsed_any >= 1 and any(r == "user" for r, _ in msgs):
        return "session_jsonl", [
            _build_session(
                msgs,
                session_id="pasted-custom",
                title=title_override,
                agent=agent,
                source="imported",
                workspace="jsonl-import",
            )
        ]
    return None


def parse_chat(raw_text: str, title: str = "") -> dict:
    """Parse plain or labeled chat text into a single normalized session."""
    matches = list(SPEAKER_RE.finditer(raw_text))
    messages: list[tuple[str, str]] = []
    detected_agent = "사용자 입력"
    if matches:
        for i, match in enumerate(matches):
            label = re.sub(r"\s+", " ", match[1].strip().lower())
            if "chatgpt" in label or label == "나의 말" or label == "you said":
                detected_agent = "ChatGPT"
            elif "claude" in label:
                detected_agent = "Claude"
            elif "gemini" in label or label == "model":
                detected_agent = "Gemini"
            elif "codex" in label:
                detected_agent = "Codex"
            text = raw_text[match.end() : matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)].strip()
            if text:
                role = "user" if label in USER_SPEAKERS else "assistant"
                messages.append((role, text))
    else:
        messages = [
            ("user" if i % 2 == 0 else "assistant", text.strip())
            for i, text in enumerate(re.split(r"\n\s*\n", raw_text.strip()))
            if text.strip()
        ]
    return _build_session(
        messages,
        session_id="pasted-custom",
        title=title,
        agent=detected_agent,
        source="pasted",
        workspace="pasted",
    )


def parse_import(raw_text: str, filename: str = "", title: str = "") -> dict:
    """Auto-detect and parse ChatGPT/Claude/Gemini exports, JSONL, OpenAI JSON, or pasted text."""
    stripped = raw_text.strip()
    if stripped.startswith(("{", "[")):
        try:
            data = json.loads(stripped)
        except RecursionError as err:
            raise ValueError("JSON 중첩이 너무 깊어 읽을 수 없습니다.") from err
        except ValueError:
            data = None
        if data is not None:
            parsed = _parse_json_payload(data, title)
            if parsed:
                fmt, sess_list = parsed
                return {"detected_format": fmt, "sessions": sess_list, "session": sess_list[0]}
            raise ValueError("인식할 수 없는 JSON 대화 형식입니다. ChatGPT/Claude/Gemini 내보내기 JSON이나 messages 배열을 올려주세요.")
        jsonl = _parse_jsonl(stripped, title)
        if jsonl:
            fmt, sess_list = jsonl
            return {"detected_format": fmt, "sessions": sess_list, "session": sess_list[0]}
        if filename.lower().endswith((".json", ".jsonl")):
            raise ValueError("유효한 JSON/JSONL 대화를 찾지 못했습니다.")

    single = parse_chat(raw_text, title)
    fmt = "chatgpt_text" if single["agent"] == "ChatGPT" else ("gemini_text" if single["agent"] == "Gemini" else "chat_text")
    return {"detected_format": fmt, "sessions": [single], "session": single}


def normalize_pasted(session: dict, *, override_id: str | None = None) -> dict:
    """Recompute structure and metrics while preserving exact turn->answers alignment (after_turn / after)."""
    turns = session.get("turns", [])
    answers = session.get("answers", [])
    if not isinstance(turns, list) or not isinstance(answers, list) or len(turns) > 500 or len(answers) > 500:
        raise ValueError("Invalid pasted session")

    # Group answers by after_turn if present, else by turn `after` ranges
    has_after_turn = any(isinstance(a, dict) and a.get("after_turn") is not None for a in answers)
    ans_by_turn: dict[str | None, list[dict]] = {}
    if has_after_turn:
        for a in answers:
            if isinstance(a, dict):
                ans_by_turn.setdefault(a.get("after_turn"), []).append(a)

    messages: list[tuple[str, str]] = []
    total_chars = 0

    def append_answer(a: dict) -> None:
        nonlocal total_chars
        segs = a.get("segments", [])
        if not isinstance(segs, list):
            return
        atxt = "\n".join(str(s.get("text", "")) for s in segs if isinstance(s, dict)).strip()
        if atxt:
            total_chars += len(atxt)
            messages.append(("assistant", atxt))

    if has_after_turn:
        for a in ans_by_turn.get(None, []):
            append_answer(a)

    for i, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        utxt = str(turn.get("text", "")).strip()
        if utxt:
            total_chars += len(utxt)
            messages.append(("user", utxt))
        if has_after_turn:
            for a in ans_by_turn.get(turn.get("id"), []):
                append_answer(a)
        else:
            lo = int(turn.get("after", i) or 0)
            hi = int(turns[i + 1].get("after", lo + 1) or 0) if i + 1 < len(turns) and isinstance(turns[i + 1], dict) else len(answers)
            for j in range(max(0, lo), min(len(answers), hi)):
                if isinstance(answers[j], dict):
                    append_answer(answers[j])

    if total_chars > 250_000:
        raise ValueError("Pasted session too large")
    safe_agent = str(session.get("agent") or "사용자 입력")[:32]
    safe_id = override_id or "pasted-custom"
    return _build_session(
        messages,
        session_id=safe_id,
        title=str(session.get("title", ""))[:200],
        agent=safe_agent,
        source="imported" if session.get("source") == "imported" else "pasted",
        workspace=str(session.get("workspace") or "imported")[:40],
    )
