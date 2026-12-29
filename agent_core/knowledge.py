"""Curated evidence cards that coaching can cite as [K1]."""
import json
import re
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / 'data' / 'knowledge.json'
CITATION = re.compile(r'\[(K\d+(?:\s*,\s*K\d+)*)\]')
NO_EVIDENCE = '연구 근거 없음'


@lru_cache
def load_knowledge() -> dict:
    return json.loads(PATH.read_text(encoding='utf-8'))


def card_ids() -> set[str]:
    return {c['id'] for c in load_knowledge()['cards']}


def cited_cards(text: str) -> set[str]:
    return {ref for group in CITATION.findall(text) for ref in re.findall(r'K\d+', group)}


def find_cards(topics: list[str]) -> dict:
    data = load_knowledge()
    wanted = [t.strip() for t in topics]
    matched = [c for c in data['cards'] if set(c['topics']) & set(wanted)]
    counters = {i for c in matched for i in c['counter_ids']}
    # Links are left out: the screen reads them from the card file, not from model output
    cards = [{k: v for k, v in c.items() if k not in ('source_url', 'checked_at')}
             for c in matched + [c for c in data['cards'] if c['id'] in counters]]
    result = dict(cards=cards)
    unknown = [t for t in wanted if t not in data['topics']]
    if unknown:
        result.update(unknown_topics=unknown, available_topics=data['topics'])
    return result
