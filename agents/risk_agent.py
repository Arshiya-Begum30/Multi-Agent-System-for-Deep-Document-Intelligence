"""Agent 3: Risk & Open-Issues Agent with cross-agent consistency checks."""

from __future__ import annotations

from typing import List

from agents.base import BaseAutonomousAgent
from core.demo_engine import demo_extract_risks
from core.models import (
    ActionExtractionOutput,
    DocumentChunk,
    RiskIssueItem,
    RiskIssuesOutput,
    SummaryOutput,
)

RISK_SCHEMA_HINT = """{
  "items": [
    {
      "id": "RSK-01",
      "category": "Risk | Open Question | Missing Data | Assumption",
      "severity": "Critical | High | Medium | Low",
      "likelihood": "High | Medium | Low",
      "title": "Concise issue title",
      "description": "Specific explanation grounded in the text or cross-agent analysis",
      "impact": "Concrete impact on delivery, cost, security, or legal standing",
      "affected_refs": ["ACT-01", "DEC-01", "CON-01"],
      "suggested_mitigation": "Actionable step to resolve or mitigate",
      "owner_to_resolve": "Role/person or 'Unassigned'",
      "source_chunks": [1],
      "evidence_quote": "Short supporting quote or null"
    }
  ],
  "overall_readiness": "Ready | Proceed with Caution | Blocked - Needs Clarification",
  "summary_assessment": "2-sentence readiness judgment synthesizing document & cross-agent findings"
}"""


def _augment_with_cross_agent_checks(
    risks: RiskIssuesOutput,
    actions: ActionExtractionOutput,
) -> RiskIssuesOutput:
    """Ensure DAG/dependency anomalies surfaced by ActionAgent are reflected as risks."""
    existing_descs = " ".join(i.description.lower() for i in risks.items)
    for warn in actions.dependency_warnings:
        if "circular dependency" in warn.lower() and "circular dependency" not in existing_descs:
            risks.items.append(
                RiskIssueItem(
                    id=f"RSK-{len(risks.items) + 1:02d}",
                    category="Risk",
                    severity="Critical",
                    likelihood="High",
                    title="Circular task dependency blocks execution",
                    description=f"Cross-agent DAG verification flagged: {warn}",
                    impact="Deadlocks execution sequence until dependency cycle is broken.",
                    affected_refs=[],
                    suggested_mitigation="Re-sequence or split prerequisite tasks to form an acyclic plan.",
                    owner_to_resolve="Project Lead",
                    source_chunks=[],
                )
            )
    return risks


class RiskOpenIssuesAgent(BaseAutonomousAgent):
    name = "RiskAgent"
    role = "Risk, Missing Data, Assumptions & Open-Issues Auditor"
    system_prompt = (
        "You are an autonomous Risk & Open-Issues Agent auditing a long document AFTER the Summary Agent "
        "and Action & Dependency Agent have completed their passes. "
        "Read their SharedMemory entries (decisions, constraints, actions, cross-agent warnings) carefully. "
        "Identify ALL four categories:\n"
        "1. Risk (operational, technical, legal, financial, compliance, schedule)\n"
        "2. Open Question (explicit or implicit unresolved questions)\n"
        "3. Missing Data (TBDs, placeholders, missing owners/deadlines/metrics/SLA figures)\n"
        "4. Assumption (unstated or stated assumptions that could invalidate plans)\n"
        "Cross-reference ACT-xx, DEC-xx, and CON-xx IDs inside affected_refs whenever applicable."
    )

    def run(  # type: ignore[override]
        self,
        chunks: List[DocumentChunk],
        full_text: str,
    ) -> RiskIssuesOutput:
        # Explicitly read upstream memory from BOTH Agent 1 and Agent 2.
        context_brief = self.memory.format_context_brief(
            reader_agent=self.name,
            namespaces=["decisions", "constraints", "actions", "cross_agent_notes"],
            max_entries_per_ns=20,
        )
        summary = self.memory.get_artifact("summary")
        actions = self.memory.get_artifact("actions")
        self.log(
            "memory_read",
            "Loaded SummaryAgent decisions/constraints & ActionAgent tasks/warnings from SharedMemory",
            {"context_chars": len(context_brief)},
        )

        if self.llm.is_demo:
            assert isinstance(summary, SummaryOutput)
            assert isinstance(actions, ActionExtractionOutput)
            output = demo_extract_risks(chunks, summary, actions)
        else:
            joined_chunks = "\n\n".join(
                f"--- CHUNK {c.chunk_id} ({c.section_hint}) ---\n{c.text}" for c in chunks
            )
            if len(joined_chunks) > 20000:
                joined_chunks = joined_chunks[:20000] + "\n...[truncated beyond token budget]..."
            user_prompt = (
                "## SHARED MEMORY CONTEXT (FROM SUMMARY AGENT & ACTION AGENT)\n"
                f"{context_brief}\n\n"
                "## SOURCE DOCUMENT CHUNKS\n"
                f"{joined_chunks}\n\n"
                "Identify Risks, Open Questions, Missing Data, and Assumptions. "
                "Include cross-agent findings such as unowned critical actions, missing deadlines, or constraint conflicts. "
                "Assign sequential IDs RSK-01, RSK-02, ... and link affected_refs to ACT-xx / DEC-xx / CON-xx."
            )
            output = self.call_llm_validated(user_prompt, RiskIssuesOutput, RISK_SCHEMA_HINT)

        if isinstance(actions, ActionExtractionOutput):
            output = _augment_with_cross_agent_checks(output, actions)

        # Record risks & final readiness judgment in SharedMemory.
        for item in output.items:
            self.memory.write(
                namespace="risks",
                author_agent=self.name,
                key=item.id,
                content=f"[{item.category} | {item.severity}] {item.title}: {item.description[:180]}",
                source_chunks=item.source_chunks,
            )
        self.memory.write(
            namespace="cross_agent_notes",
            author_agent=self.name,
            key="READINESS",
            content=f"Overall readiness: {output.overall_readiness}. {output.summary_assessment}",
        )
        self.memory.set_artifact("risks", output)

        self.log(
            "complete",
            f"Completed risk audit: {len(output.items)} issue(s) | Readiness: {output.overall_readiness}",
            {"item_count": len(output.items), "readiness": output.overall_readiness},
        )
        return output
