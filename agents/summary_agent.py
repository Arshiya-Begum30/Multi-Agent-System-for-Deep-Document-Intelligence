"""Agent 1: Context-Aware Summary Agent with chunking and rolling memory."""

from __future__ import annotations

import json
from typing import List

from agents.base import BaseAutonomousAgent
from core.demo_engine import demo_chunk_digest, demo_summarize
from core.models import ChunkDigest, DocumentChunk, SummaryOutput

CHUNK_SCHEMA_HINT = """{
  "chunk_id": 1,
  "section_hint": "string",
  "word_count": 300,
  "summary": "2-3 dense sentences preserving intent, decisions, and constraints",
  "key_entities": ["Name or Team"],
  "decisions_found": ["Concise decision text"],
  "constraints_found": ["Concise constraint text"]
}"""

SUMMARY_SCHEMA_HINT = """{
  "document_title": "string",
  "document_type": "Meeting Transcript | Legal Draft | Project Brief | Policy Document | Unstructured Document",
  "executive_summary": "1 concise paragraph preserving intent, constraints, and critical decisions",
  "intent_and_goals": ["goal string"],
  "key_decisions": [
    {"id": "DEC-01", "decision": "string", "rationale": "string", "source_chunks": [1]}
  ],
  "constraints": [
    {"id": "CON-01", "category": "Budget | Timeline | Technical | Legal | Security | Scope | Resource | Operational", "description": "string", "source_chunks": [1]}
  ],
  "stakeholders": ["Person or Team"],
  "timeline_highlights": ["date/milestone highlight"],
  "chunk_digests": []
}"""


class ContextAwareSummaryAgent(BaseAutonomousAgent):
    name = "SummaryAgent"
    role = "Context-Aware Summary & Memory Synthesis Specialist"
    system_prompt = (
        "You are an autonomous Context-Aware Summary Agent in a multi-agent document intelligence system. "
        "Your mission is to distill long, unstructured documents into crisp, high-signal summaries that "
        "NEVER lose original intent, hard constraints (budget, timeline, security, legal, scope), or critical decisions. "
        "Preserve exact numbers, dates, and entity names. Never fabricate facts not present in the source text. "
        "Use rolling memory from prior chunks to maintain continuity across long documents."
    )

    def run(  # type: ignore[override]
        self,
        chunks: List[DocumentChunk],
        full_text: str,
        doc_name: str = "Pasted Document",
    ) -> SummaryOutput:
        self.log("orchestrator", f"Starting hierarchical map-reduce over {len(chunks)} chunk(s)", {"chunks": len(chunks)})

        digests: List[ChunkDigest] = []
        rolling_notes: List[str] = []

        # MAP phase: process each chunk with rolling context memory.
        for chunk in chunks:
            if self.llm.is_demo:
                digest = demo_chunk_digest(chunk)
            else:
                prior_mem = "\n".join(rolling_notes[-4:]) if rolling_notes else "(None — this is the first chunk.)"
                user_prompt = (
                    f"Document: {doc_name}\n"
                    f"Chunk {chunk.chunk_id} of {len(chunks)} (Section hint: {chunk.section_hint}, {chunk.word_count} words)\n\n"
                    f"## ROLLING MEMORY FROM PRIOR CHUNKS\n{prior_mem}\n\n"
                    f"## CURRENT CHUNK TEXT\n{chunk.text}\n\n"
                    "Extract a compact digest, key entities, decisions, and constraints from THIS chunk while keeping continuity with prior memory."
                )
                digest = self.call_llm_validated(user_prompt, ChunkDigest, CHUNK_SCHEMA_HINT)
                digest.chunk_id = chunk.chunk_id
                digest.word_count = chunk.word_count
                if not digest.section_hint:
                    digest.section_hint = chunk.section_hint

            digests.append(digest)
            rolling_notes.append(f"Chunk {digest.chunk_id} ({digest.section_hint}): {digest.summary}")

            # Write intermediate rolling facts to SharedMemory.
            self.memory.write(
                namespace="chunk_facts",
                author_agent=self.name,
                key=f"CHUNK-{digest.chunk_id:02d}",
                content=digest.summary,
                source_chunks=[digest.chunk_id],
            )
            for entity in digest.key_entities[:6]:
                self.memory.write(
                    namespace="entities",
                    author_agent=self.name,
                    key=entity,
                    content=f"Mentioned in chunk {digest.chunk_id} ({digest.section_hint}).",
                    source_chunks=[digest.chunk_id],
                )
            self.log(
                "memory_write",
                f"Stored Chunk {digest.chunk_id} digest & {len(digest.key_entities)} entities in SharedMemory",
                {"chunk_id": digest.chunk_id, "decisions": len(digest.decisions_found), "constraints": len(digest.constraints_found)},
            )

        # REDUCE phase: synthesize unified context-aware summary.
        if self.llm.is_demo:
            summary = demo_summarize(chunks, digests, full_text, doc_name)
        else:
            digest_payload = json.dumps([d.model_dump() for d in digests], indent=2)
            # Include bounded excerpt of raw text for nuance when doc is short/medium.
            raw_excerpt = full_text[:12000]
            user_prompt = (
                f"Document Name: {doc_name}\n"
                f"Total Chunks: {len(chunks)}\n\n"
                f"## CHUNK DIGESTS (FROM ROLLING MEMORY)\n{digest_payload}\n\n"
                f"## SOURCE EXCERPT (FOR PRECISION)\n{raw_excerpt}\n\n"
                "Synthesize the complete SummaryOutput preserving original intent, constraints, critical decisions, "
                "stakeholders, and timeline highlights. Assign sequential IDs DEC-01.. and CON-01.. with accurate source_chunks."
            )
            summary = self.call_llm_validated(user_prompt, SummaryOutput, SUMMARY_SCHEMA_HINT)
            summary.chunk_digests = digests

        # Publish structured decisions & constraints to SharedMemory for downstream agents.
        for dec in summary.key_decisions:
            self.memory.write(
                namespace="decisions",
                author_agent=self.name,
                key=dec.id,
                content=f"{dec.decision} (Rationale: {dec.rationale})",
                source_chunks=dec.source_chunks,
            )
        for con in summary.constraints:
            self.memory.write(
                namespace="constraints",
                author_agent=self.name,
                key=con.id,
                content=f"[{con.category}] {con.description}",
                source_chunks=con.source_chunks,
            )
        self.memory.set_artifact("summary", summary)
        self.log(
            "handoff",
            f"Published {len(summary.key_decisions)} decisions & {len(summary.constraints)} constraints to SharedMemory for downstream agents",
            {
                "decisions": len(summary.key_decisions),
                "constraints": len(summary.constraints),
                "stakeholders": len(summary.stakeholders),
            },
        )
        return summary
