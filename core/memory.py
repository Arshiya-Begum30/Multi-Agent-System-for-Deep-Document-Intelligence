"""Shared blackboard memory enabling explicit cross-agent context sharing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from core.models import MemoryEntry

Namespace = Literal[
    "chunk_facts",
    "entities",
    "decisions",
    "constraints",
    "actions",
    "risks",
    "cross_agent_notes",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3] + "Z"


class SharedMemory:
    """Thread-safe-style blackboard store where autonomous agents read and write context."""

    def __init__(self) -> None:
        self._entries: List[MemoryEntry] = []
        self._counter = 0
        self._structured_artifacts: Dict[str, object] = {}

    def write(
        self,
        namespace: Namespace,
        author_agent: str,
        key: str,
        content: str,
        source_chunks: Optional[List[int]] = None,
    ) -> MemoryEntry:
        self._counter += 1
        entry = MemoryEntry(
            id=f"MEM-{self._counter:03d}",
            namespace=namespace,
            author_agent=author_agent,
            key=key,
            content=content.strip(),
            source_chunks=sorted(set(source_chunks or [])),
            timestamp=_utc_now_iso(),
        )
        self._entries.append(entry)
        return entry

    def set_artifact(self, name: str, value: object) -> None:
        self._structured_artifacts[name] = value

    def get_artifact(self, name: str, default: object = None) -> object:
        return self._structured_artifacts.get(name, default)

    def read(
        self,
        reader_agent: str,
        namespaces: Optional[List[Namespace]] = None,
    ) -> List[MemoryEntry]:
        """Retrieve entries in the given namespaces and record the reader for provenance."""
        matched: List[MemoryEntry] = []
        for entry in self._entries:
            if namespaces is None or entry.namespace in namespaces:
                if reader_agent not in entry.consumed_by:
                    entry.consumed_by.append(reader_agent)
                matched.append(entry)
        return matched

    def format_context_brief(
        self,
        reader_agent: str,
        namespaces: List[Namespace],
        max_entries_per_ns: int = 20,
    ) -> str:
        """Render a concise prompt-ready briefing from shared memory."""
        entries = self.read(reader_agent, namespaces)
        if not entries:
            return "(No prior shared memory entries available.)"

        grouped: Dict[str, List[MemoryEntry]] = {}
        for entry in entries:
            grouped.setdefault(entry.namespace, []).append(entry)

        sections: List[str] = []
        for ns in namespaces:
            items = grouped.get(ns, [])
            if not items:
                continue
            clipped = items[-max_entries_per_ns:]
            header = f"### {ns.upper().replace('_', ' ')} ({len(clipped)} of {len(items)})"
            lines = [
                f"- [{e.key}] ({e.author_agent}, chunks={e.source_chunks}): {e.content}"
                for e in clipped
            ]
            sections.append(header + "\n" + "\n".join(lines))
        return "\n\n".join(sections)

    def snapshot(self) -> List[MemoryEntry]:
        return [entry.model_copy(deep=True) for entry in self._entries]

    def stats(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self._entries:
            counts[entry.namespace] = counts.get(entry.namespace, 0) + 1
        return counts
