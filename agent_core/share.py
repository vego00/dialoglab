"""Read a conversation from a public ChatGPT share link."""
import asyncio
import json
import re

import httpx

try:
    from .store import _parse_json_payload
except ImportError:
    from agent_core.store import _parse_json_payload

SHARE_URL = re.compile(
    r"https?://(?:www\.)?(?:chatgpt\.com|chat\.openai\.com)/share/"
    r"([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})/?(?:[?#]\S*)?",
    re.I,
)
MAX_BYTES = 10 * 1024 * 1024
MAX_SECONDS = 30  # for the whole download; httpx timeouts only cover one read
PASTE_HINT = "대화를 복사해 붙여넣어 주세요."


class ShareUnavailable(Exception):
    """The link is well formed but its conversation could not be read."""


def share_id(url: str) -> str:
    match = SHARE_URL.fullmatch(url.strip())
    if not match:
        raise ValueError(f"ChatGPT 공유 링크(https://chatgpt.com/share/...)만 읽을 수 있습니다. 다른 서비스는 {PASTE_HINT}")
    return match[1].lower()


async def _download(endpoint: str, transport: httpx.AsyncBaseTransport | None) -> bytes:
    body = bytearray()
    async with asyncio.timeout(MAX_SECONDS):
        async with httpx.AsyncClient(timeout=20, transport=transport, headers={"User-Agent": "DialogLab/1.0"}) as client:
            async with client.stream("GET", endpoint) as response:
                if response.status_code == 404:
                    raise ShareUnavailable("삭제됐거나 없는 링크입니다. ChatGPT에서 공유 링크를 다시 만들어 주세요.")
                if response.status_code != 200:
                    raise ShareUnavailable(f"ChatGPT가 요청을 받지 않았습니다. {PASTE_HINT}")
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise ShareUnavailable(f"대화가 너무 큽니다. 필요한 부분만 골라 {PASTE_HINT}")
    return bytes(body)


def fetch_share(url: str, transport: httpx.AsyncBaseTransport | None = None) -> dict:
    # Only the ID comes from the user, so this cannot be pointed at another host
    endpoint = f"https://chatgpt.com/backend-anon/share/{share_id(url)}"
    try:
        parsed = _parse_json_payload(json.loads(asyncio.run(_download(endpoint, transport))))
    except (httpx.HTTPError, TimeoutError, ValueError, RecursionError) as err:
        raise ShareUnavailable(f"ChatGPT에서 대화를 가져오지 못했습니다. {PASTE_HINT}") from err
    if not parsed:
        raise ShareUnavailable(f"링크에서 대화를 찾지 못했습니다. {PASTE_HINT}")
    return parsed[1][0]
