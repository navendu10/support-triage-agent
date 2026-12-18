"""Read facts about the knowledge base (data/kb/) in one place.

Other modules (schemas, prompts, retriever) ask this module for the list of
categories and intents instead of hard-coding them, so they can never drift
from the articles actually in data/kb/.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from triage.data import ROOT

KB_DIR = ROOT / "data" / "kb"
DESCRIPTION_PREFIX = "**When customers ask this:**"


@dataclass(frozen=True)
class IntentInfo:
    intent: str
    category: str
    title: str
    description: str  # one line: when customers ask this


def parse_article(path: Path) -> tuple[dict, str, str]:
    """Split an article into (front-matter dict, title, body)."""
    text = path.read_text(encoding="utf-8")
    _, front, body = text.split("---", 2)  # file starts with '---'
    meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
    body = body.strip()
    title = body.splitlines()[0].lstrip("# ").strip()
    return meta, title, body


def _description(body: str) -> str:
    for line in body.splitlines():
        if line.startswith(DESCRIPTION_PREFIX):
            return line.removeprefix(DESCRIPTION_PREFIX).strip()
    return ""


@lru_cache(maxsize=1)
def load_intents(kb_dir: Path = KB_DIR) -> tuple[IntentInfo, ...]:
    """One IntentInfo per article, sorted by intent name. Cached: read once."""
    infos = []
    for path in sorted(kb_dir.glob("*.md")):
        meta, title, body = parse_article(path)
        infos.append(IntentInfo(meta["intent"], meta["category"], title, _description(body)))
    if not infos:
        raise RuntimeError(f"No articles in {kb_dir}. Run: .venv\\Scripts\\python -m triage.cli build-kb")
    return tuple(sorted(infos, key=lambda i: i.intent))


def categories() -> tuple[str, ...]:
    """The distinct categories in the KB, sorted (11 for Bitext)."""
    return tuple(sorted({i.category for i in load_intents()}))


def intents() -> tuple[str, ...]:
    """All intent names in the KB, sorted (27 for Bitext)."""
    return tuple(i.intent for i in load_intents())


def category_of(intent: str) -> str:
    """The category an intent belongs to, according to its KB article."""
    return {i.intent: i.category for i in load_intents()}[intent]
