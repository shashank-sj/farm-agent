"""
Citations: what the numbers in an answer ([1], [2]…) point to.

The tools that return evidence (farm_rag, farm_web_search) number their
passages, and the agent graph makes the numbering continue across tool calls
within one question, so [3] means one passage only. Each tool returns the
Source records alongside its text; after the answer is written,
render_sources() lists the sources the answer actually cites.

The list is built from what the tools returned, not from what the model says
its sources were, so it can't be invented: a citation number that no tool
produced is simply left out.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

# [1]  [1, 3]  [1,3]  — the forms models use
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Source:
    n: int                        # the citation number shown to the model
    title: str                    # document name, dataset, or page title
    url: Optional[str] = None
    detail: Optional[str] = None  # e.g. "p. 4", or the Q&A question
    # The passage as the model saw it. Not displayed; the groundedness eval checks claims against it.
    text: str = field(default="", compare=False, repr=False)


def cited_numbers(text: str) -> list[int]:
    """Citation numbers in order of first appearance."""
    seen: dict[int, None] = {}
    for group in _CITATION.findall(text or ""):
        for part in group.split(","):
            seen.setdefault(int(part), None)
    return list(seen)


def _clean(text: str) -> str:
    """One line, no Markdown link syntax (titles come from web pages)."""
    text = re.sub(r"\s+", " ", text or "").strip()
    return text.replace("[", "(").replace("]", ")")


def _safe_url(url: str) -> Optional[str]:
    if not re.match(r"^https?://", url or ""):
        return None
    return url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def _label(source: Source) -> str:
    title = _clean(source.title) or "source"
    url = _safe_url(source.url or "")
    label = f"[{title}]({url})" if url else title
    if source.detail:
        label += f" — {_clean(source.detail)}"
    return label


def cited_sources(answer: str, sources: list[Source]) -> list[Source]:
    """The sources the answer cites, in citation order. Numbers no tool produced are dropped."""
    by_n = {s.n: s for s in sources}
    return [by_n[n] for n in cited_numbers(answer) if n in by_n]


def render_sources(answer: str, sources: list[Source], heading: str = "Sources") -> str:
    """A Markdown "Sources" list of the sources the answer cites ("" if none).
    `heading` is the list's title in the reply language ("स्रोत" in Hindi and Marathi).

    Passages from the same place share one line: "[1] [3] wheat_guide.txt".
    """
    cited = cited_sources(answer, sources)
    if not cited:
        return ""
    groups: dict[str, list[int]] = {}
    for source in cited:
        groups.setdefault(_label(source), []).append(source.n)
    lines = [f"**{heading}**"]
    lines += [f"- {' '.join(f'[{n}]' for n in sorted(numbers))} {label}" for label, numbers in groups.items()]
    return "\n".join(lines)
