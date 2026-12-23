"""Agent 2: Action & Dependency Extraction Agent with DAG validation."""

from __future__ import annotations

from typing import List, Set

import networkx as nx

from agents.base import BaseAutonomousAgent
from core.demo_engine import demo_extract_actions
from core.models import ActionExtractionOutput, DocumentChunk, SummaryOutput

ACTION_SCHEMA_HINT = """{
  "tasks": [
    {
      "id": "ACT-01",
      "title": "Short imperative task title",
      "description": "Concrete actionable description",
      "owner": "Person/Team name or 'Unassigned'",
      "owner_mentioned": true,
      "deadline": "Exact date/phrase or null",
      "priority": "Critical | High | Medium | Low",
      "status": "Pending | Blocked | In Progress | Needs Clarification",
      "dependencies": ["ACT-00"],
      "external_dependencies": ["External approval/artifact if any"],
      "acceptance_criteria": "How completion is verified",
      "linked_decision_ids": ["DEC-01"],
      "source_chunks": [1],
      "confidence": 0.9
    }
  ],
  "critical_path": [],
  "dependency_warnings": []
}"""


def validate_and_enrich_dag(output: ActionExtractionOutput) -> ActionExtractionOutput:
    """Validate task dependencies, catch cycles/missing refs, and compute critical path."""
    task_map = {t.id: t for t in output.tasks}
    warnings: List[str] = list(output.dependency_warnings)
    graph = nx.DiGraph()

    for task in output.tasks:
        graph.add_node(task.id)

    for task in output.tasks:
        clean_deps: List[str] = []
        seen: Set[str] = set()
        for dep in task.dependencies:
            if dep == task.id:
                warnings.append(f"{task.id} lists itself as a dependency (self-loop removed).")
                continue
            if dep not in task_map:
                warnings.append(f"{task.id} references unknown prerequisite '{dep}' (moved to external_dependencies).")
                if dep not in task.external_dependencies:
                    task.external_dependencies.append(dep)
                continue
            if dep not in seen:
                seen.add(dep)
                clean_deps.append(dep)
                graph.add_edge(dep, task.id)
        task.dependencies = clean_deps

    # Cycle detection
    cycles = list(nx.simple_cycles(graph))
    if cycles:
        for cyc in cycles[:3]:
            warnings.append(f"Circular dependency detected: {' -> '.join(cyc + [cyc[0]])}")
        output.critical_path = []
    elif len(graph.nodes) > 0:
        try:
            output.critical_path = nx.dag_longest_path(graph)
        except nx.NetworkXUnfeasible:
            output.critical_path = []

    # Flag unowned critical/high tasks
    for task in output.tasks:
        if not task.owner_mentioned and task.priority in ("Critical", "High"):
            warnings.append(f"{task.id} ({task.priority}) has no explicit owner assigned.")

    output.dependency_warnings = list(dict.fromkeys(warnings))
    return output


class ActionDependencyAgent(BaseAutonomousAgent):
    name = "ActionAgent"
    role = "Action Item & Dependency Graph Specialist"
    system_prompt = (
        "You are an autonomous Action & Dependency Extraction Agent. "
        "Read the shared context memory (decisions, constraints, stakeholders, chunk digests) produced by the Summary Agent, "
        "then scan the document to extract EVERY concrete actionable task in structured JSON. "
        "For each task determine: exact owner (use 'Unassigned' and owner_mentioned=false if not stated), "
        "deadline (exact phrase or null if absent), priority, status, prerequisite task IDs (dependencies), "
        "external dependencies (e.g., vendor/legal approval), and linked_decision_ids from SharedMemory. "
        "Never collapse multiple tasks into a single plain-text sentence."
    )

    def run(  # type: ignore[override]
        self,
        chunks: List[DocumentChunk],
        full_text: str,
    ) -> ActionExtractionOutput:
        # Explicitly read upstream context from SharedMemory (provenance tracked!).
        context_brief = self.memory.format_context_brief(
            reader_agent=self.name,
            namespaces=["decisions", "constraints", "entities", "chunk_facts"],
            max_entries_per_ns=15,
        )
        summary = self.memory.get_artifact("summary")
        self.log(
            "memory_read",
            "Loaded decisions, constraints, entities, and chunk digests from SharedMemory",
            {"context_chars": len(context_brief)},
        )

        if self.llm.is_demo:
            assert isinstance(summary, SummaryOutput)
            output = demo_extract_actions(chunks, summary)
        else:
            joined_chunks = "\n\n".join(
                f"--- CHUNK {c.chunk_id} ({c.section_hint}) ---\n{c.text}" for c in chunks
            )
            if len(joined_chunks) > 22000:
                joined_chunks = joined_chunks[:22000] + "\n...[truncated beyond token budget; rely on chunk digests above]..."
            user_prompt = (
                "## SHARED MEMORY CONTEXT (FROM SUMMARY AGENT)\n"
                f"{context_brief}\n\n"
                "## SOURCE DOCUMENT CHUNKS\n"
                f"{joined_chunks}\n\n"
                "Extract all structured ActionItems with sequential IDs ACT-01, ACT-02, ... "
                "Map dependencies ONLY to valid ACT-xx IDs (put external approvals/items in external_dependencies). "
                "Link tasks to DEC-xx IDs where applicable."
            )
            output = self.call_llm_validated(user_prompt, ActionExtractionOutput, ACTION_SCHEMA_HINT)

        # Deterministic DAG validation & critical path computation
        output = validate_and_enrich_dag(output)
        self.log(
            "validation",
            f"Validated dependency DAG: {len(output.tasks)} tasks, critical path length {len(output.critical_path)}, {len(output.dependency_warnings)} warning(s)",
            {
                "task_count": len(output.tasks),
                "critical_path": output.critical_path,
                "warnings": len(output.dependency_warnings),
            },
        )

        # Write extracted actions + cross-agent notes to SharedMemory
        for task in output.tasks:
            dep_str = ", ".join(task.dependencies) if task.dependencies else "none"
            self.memory.write(
                namespace="actions",
                author_agent=self.name,
                key=task.id,
                content=(
                    f"{task.title} | owner={task.owner} (explicit={task.owner_mentioned}) | "
                    f"deadline={task.deadline or 'missing'} | priority={task.priority} | "
                    f"status={task.status} | deps=[{dep_str}]"
                ),
                source_chunks=task.source_chunks,
            )

        for warn in output.dependency_warnings:
            self.memory.write(
                namespace="cross_agent_notes",
                author_agent=self.name,
                key="DEP-WARN",
                content=warn,
            )

        self.memory.set_artifact("actions", output)
        self.log(
            "handoff",
            f"Published {len(output.tasks)} structured actions and {len(output.dependency_warnings)} DAG warning(s) to SharedMemory for RiskAgent",
            {"tasks": len(output.tasks), "warnings": len(output.dependency_warnings)},
        )
        return output
