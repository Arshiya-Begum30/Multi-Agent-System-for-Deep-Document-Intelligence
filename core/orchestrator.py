"""Central Orchestration Layer coordinating autonomous agents via SharedMemory."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from agents.action_agent import ActionDependencyAgent
from agents.risk_agent import RiskOpenIssuesAgent
from agents.summary_agent import ContextAwareSummaryAgent
from core.chunker import chunk_document, count_words
from core.llm_client import LLMClient, LLMClientError, LLMConfig
from core.memory import SharedMemory
from core.models import AnalysisReport, RunMetadata, TraceEvent

EventListener = Callable[[TraceEvent], None]


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3] + "Z"


class DocumentIntelligenceOrchestrator:
    """Coordinates chunking, agent execution, shared memory handoffs, and final report synthesis."""

    def __init__(
        self,
        llm_config: Optional[LLMConfig] = None,
        chunk_size_words: int = 350,
        chunk_overlap_words: int = 60,
        event_listener: Optional[EventListener] = None,
    ) -> None:
        self.llm_config = llm_config or LLMConfig(provider="demo")
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words
        self.event_listener = event_listener
        self._trace: List[TraceEvent] = []
        self._start_ns = 0

    def _emit(
        self,
        agent: str,
        event_type: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> TraceEvent:
        elapsed_ms = int((time.perf_counter_ns() - self._start_ns) / 1_000_000)
        evt = TraceEvent(
            step=len(self._trace) + 1,
            timestamp=_utc_stamp(),
            elapsed_ms=elapsed_ms,
            agent=agent,
            event_type=event_type,  # type: ignore[arg-type]
            message=message,
            details=details or {},
        )
        self._trace.append(evt)
        if self.event_listener:
            self.event_listener(evt)
        return evt

    def analyze(self, document_text: str, document_name: str = "Pasted Document") -> AnalysisReport:
        clean_text = (document_text or "").strip()
        if not clean_text:
            raise ValueError("Input document is empty. Please paste text or upload a document.")

        self._trace = []
        self._start_ns = time.perf_counter_ns()
        run_id = uuid.uuid4().hex[:8].upper()
        word_count = count_words(clean_text)
        char_count = len(clean_text)

        llm_client = LLMClient(self.llm_config)
        memory = SharedMemory()

        mode = "live_llm" if not llm_client.is_demo else "demo_fallback"
        self._emit(
            "Orchestrator",
            "orchestrator",
            f"Initialized run {run_id} ({mode}, provider={self.llm_config.resolved_provider()}, model={self.llm_config.resolved_model()})",
            {"run_id": run_id, "word_count": word_count, "mode": mode},
        )

        # Stage 0: Semantic overlapping chunking
        chunks = chunk_document(
            clean_text,
            chunk_size_words=self.chunk_size_words,
            overlap_words=self.chunk_overlap_words,
        )
        self._emit(
            "Orchestrator",
            "chunking",
            f"Segmented {word_count:,} words into {len(chunks)} overlapping chunk(s) (size={self.chunk_size_words}w, overlap={self.chunk_overlap_words}w)",
            {
                "chunks": [
                    {"id": c.chunk_id, "words": c.word_count, "section": c.section_hint}
                    for c in chunks
                ]
            },
        )

        # Run pipeline (with optional graceful fallback to Demo Mode if a live LLM fails).
        try:
            summary, actions, risks = self._execute_agents(llm_client, memory, chunks, clean_text, document_name)
        except LLMClientError as exc:
            if not self.llm_config.fallback_to_demo_on_error:
                self._emit("Orchestrator", "error", f"Live LLM failed: {exc}")
                raise
            self._emit(
                "Orchestrator",
                "warning",
                f"Live LLM unavailable ({exc}); seamlessly falling back to local Demo Mode engine.",
            )
            mode = "demo_fallback"
            demo_client = LLMClient(LLMConfig(provider="demo"))
            memory = SharedMemory()
            summary, actions, risks = self._execute_agents(demo_client, memory, chunks, clean_text, document_name)

        total_ms = int((time.perf_counter_ns() - self._start_ns) / 1_000_000)

        # Compute cross-agent analytics & coordination stats
        memory_entries = memory.snapshot()
        edges = sum(len(t.dependencies) for t in actions.tasks)
        cross_links_task_to_dec = sum(len(t.linked_decision_ids) for t in actions.tasks)
        cross_links_risk_to_refs = sum(len(r.affected_refs) for r in risks.items)
        risk_by_cat: Dict[str, int] = {}
        risk_by_sev: Dict[str, int] = {}
        for item in risks.items:
            risk_by_cat[item.category] = risk_by_cat.get(item.category, 0) + 1
            risk_by_sev[item.severity] = risk_by_sev.get(item.severity, 0) + 1

        cross_agent_stats = {
            "decision_count": len(summary.key_decisions),
            "constraint_count": len(summary.constraints),
            "action_count": len(actions.tasks),
            "owned_action_count": sum(1 for t in actions.tasks if t.owner_mentioned),
            "deadlined_action_count": sum(1 for t in actions.tasks if t.deadline),
            "dependency_edges": edges,
            "critical_path_length": len(actions.critical_path),
            "risk_issue_count": len(risks.items),
            "risk_by_category": risk_by_cat,
            "risk_by_severity": risk_by_sev,
            "memory_entries_total": len(memory_entries),
            "memory_by_namespace": memory.stats(),
            "memory_handoffs": sum(1 for e in memory_entries if e.consumed_by),
            "cross_links_action_to_decision": cross_links_task_to_dec,
            "cross_links_risk_to_artifacts": cross_links_risk_to_refs,
        }

        self._emit(
            "Orchestrator",
            "complete",
            f"Pipeline finished in {total_ms} ms | {len(summary.key_decisions)} decisions, {len(actions.tasks)} actions, {len(risks.items)} risks/issues, {cross_agent_stats['memory_handoffs']} memory handoffs",
            cross_agent_stats,
        )

        metadata = RunMetadata(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            provider=self.llm_config.resolved_provider(),
            model=self.llm_config.resolved_model() if mode == "live_llm" else "local-heuristic-v1",
            execution_mode=mode,  # type: ignore[arg-type]
            document_name=document_name,
            word_count=word_count,
            char_count=char_count,
            chunk_count=len(chunks),
            chunk_size_words=self.chunk_size_words,
            chunk_overlap_words=self.chunk_overlap_words,
            total_duration_ms=total_ms,
            llm_calls=llm_client.call_count,
        )

        return AnalysisReport(
            metadata=metadata,
            summary=summary,
            actions=actions,
            risks=risks,
            memory_snapshot=memory_entries,
            trace=list(self._trace),
            cross_agent_stats=cross_agent_stats,
        )

    def _execute_agents(
        self,
        llm_client: LLMClient,
        memory: SharedMemory,
        chunks: list,
        clean_text: str,
        document_name: str,
    ):
        trace_cb = lambda agent, etype, msg, det: self._emit(agent, etype, msg, det)

        # Agent 1: Context-Aware Summary Agent
        self._emit("Orchestrator", "orchestrator", "Dispatching Agent 1 → ContextAwareSummaryAgent")
        summary_agent = ContextAwareSummaryAgent(llm_client, memory, trace_cb=trace_cb)
        summary = summary_agent.run(chunks=chunks, full_text=clean_text, doc_name=document_name)

        # Agent 2: Action & Dependency Extraction Agent (reads Agent 1's shared memory)
        self._emit("Orchestrator", "orchestrator", "Dispatching Agent 2 → ActionDependencyAgent (with SharedMemory handoff)")
        action_agent = ActionDependencyAgent(llm_client, memory, trace_cb=trace_cb)
        actions = action_agent.run(chunks=chunks, full_text=clean_text)

        # Agent 3: Risk & Open-Issues Agent (reads Agent 1 + Agent 2 shared memory)
        self._emit("Orchestrator", "orchestrator", "Dispatching Agent 3 → RiskOpenIssuesAgent (with SharedMemory handoff)")
        risk_agent = RiskOpenIssuesAgent(llm_client, memory, trace_cb=trace_cb)
        risks = risk_agent.run(chunks=chunks, full_text=clean_text)

        return summary, actions, risks
