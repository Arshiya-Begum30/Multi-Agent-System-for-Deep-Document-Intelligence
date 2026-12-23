"""Pydantic schemas for structured multi-agent document intelligence outputs."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A semantic, overlapping slice of a long input document."""

    chunk_id: int
    start_word: int
    end_word: int
    word_count: int
    section_hint: str = "General"
    text: str


class ChunkDigest(BaseModel):
    """Rolling summary emitted while processing an individual chunk."""

    chunk_id: int
    section_hint: str = "General"
    word_count: int
    summary: str
    key_entities: List[str] = Field(default_factory=list)
    decisions_found: List[str] = Field(default_factory=list)
    constraints_found: List[str] = Field(default_factory=list)


class DecisionItem(BaseModel):
    id: str
    decision: str
    rationale: str = "Stated in document."
    source_chunks: List[int] = Field(default_factory=list)


class ConstraintItem(BaseModel):
    id: str
    category: Literal["Budget", "Timeline", "Technical", "Legal", "Security", "Scope", "Resource", "Operational"] = "Operational"
    description: str
    source_chunks: List[int] = Field(default_factory=list)


class SummaryOutput(BaseModel):
    """Output produced by Agent 1: Context-Aware Summary Agent."""

    document_title: str = "Untitled Document"
    document_type: str = "Unstructured Document"
    executive_summary: str
    intent_and_goals: List[str] = Field(default_factory=list)
    key_decisions: List[DecisionItem] = Field(default_factory=list)
    constraints: List[ConstraintItem] = Field(default_factory=list)
    stakeholders: List[str] = Field(default_factory=list)
    timeline_highlights: List[str] = Field(default_factory=list)
    chunk_digests: List[ChunkDigest] = Field(default_factory=list)


class ActionItem(BaseModel):
    """Structured actionable task extracted by Agent 2."""

    id: str
    title: str
    description: str
    owner: str = "Unassigned"
    owner_mentioned: bool = False
    deadline: Optional[str] = None
    priority: Literal["Critical", "High", "Medium", "Low"] = "Medium"
    status: Literal["Pending", "Blocked", "In Progress", "Needs Clarification"] = "Pending"
    dependencies: List[str] = Field(default_factory=list, description="IDs of prerequisite ActionItems")
    external_dependencies: List[str] = Field(default_factory=list, description="Non-task prerequisites or approvals")
    acceptance_criteria: Optional[str] = None
    linked_decision_ids: List[str] = Field(default_factory=list)
    source_chunks: List[int] = Field(default_factory=list)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class ActionExtractionOutput(BaseModel):
    """Output produced by Agent 2: Action & Dependency Extraction Agent."""

    tasks: List[ActionItem] = Field(default_factory=list)
    critical_path: List[str] = Field(default_factory=list)
    dependency_warnings: List[str] = Field(default_factory=list)


class RiskIssueItem(BaseModel):
    """Structured risk, open question, assumption, or missing datum from Agent 3."""

    id: str
    category: Literal["Risk", "Open Question", "Missing Data", "Assumption"] = "Risk"
    severity: Literal["Critical", "High", "Medium", "Low"] = "Medium"
    likelihood: Literal["High", "Medium", "Low"] = "Medium"
    title: str
    description: str
    impact: str = "Potential impact on delivery, quality, or compliance."
    affected_refs: List[str] = Field(default_factory=list, description="Linked ACT/DEC/CON IDs")
    suggested_mitigation: str = "Assign an owner to evaluate and resolve."
    owner_to_resolve: str = "Unassigned"
    source_chunks: List[int] = Field(default_factory=list)
    evidence_quote: Optional[str] = None


class RiskIssuesOutput(BaseModel):
    """Output produced by Agent 3: Risk & Open-Issues Agent."""

    items: List[RiskIssueItem] = Field(default_factory=list)
    overall_readiness: Literal["Ready", "Proceed with Caution", "Blocked - Needs Clarification"] = "Proceed with Caution"
    summary_assessment: str = ""


class MemoryEntry(BaseModel):
    """An entry recorded inside the shared blackboard memory."""

    id: str
    namespace: Literal[
        "chunk_facts",
        "entities",
        "decisions",
        "constraints",
        "actions",
        "risks",
        "cross_agent_notes",
    ]
    author_agent: str
    key: str
    content: str
    source_chunks: List[int] = Field(default_factory=list)
    timestamp: str
    consumed_by: List[str] = Field(default_factory=list)


class TraceEvent(BaseModel):
    """Live telemetry event emitted during orchestration."""

    step: int
    timestamp: str
    elapsed_ms: int
    agent: str
    event_type: Literal[
        "orchestrator",
        "chunking",
        "memory_read",
        "memory_write",
        "llm_call",
        "validation",
        "handoff",
        "warning",
        "error",
        "complete",
    ]
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)


class RunMetadata(BaseModel):
    run_id: str
    created_at: str
    provider: str
    model: str
    execution_mode: Literal["live_llm", "demo_fallback"] = "demo_fallback"
    document_name: str = "Pasted Document"
    word_count: int
    char_count: int
    chunk_count: int
    chunk_size_words: int
    chunk_overlap_words: int
    total_duration_ms: int = 0
    llm_calls: int = 0


class AnalysisReport(BaseModel):
    """Unified structured report returned by the Central Orchestrator."""

    metadata: RunMetadata
    summary: SummaryOutput
    actions: ActionExtractionOutput
    risks: RiskIssuesOutput
    memory_snapshot: List[MemoryEntry] = Field(default_factory=list)
    trace: List[TraceEvent] = Field(default_factory=list)
    cross_agent_stats: Dict[str, Any] = Field(default_factory=dict)
