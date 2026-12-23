"""End-to-end tests for chunking, shared memory, DAG validation, JSON extraction, and orchestration."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple
from unittest.mock import patch

from agents.action_agent import validate_and_enrich_dag
from core.chunker import chunk_document, count_words
from core.llm_client import LLMClient, LLMConfig, extract_json_object
from core.memory import SharedMemory
from core.models import ActionExtractionOutput, ActionItem, AnalysisReport
from core.orchestrator import DocumentIntelligenceOrchestrator
from core.report_formatter import actions_to_dataframe, report_to_markdown, risks_to_dataframe
from samples import SAMPLE_CATALOG, load_sample


def _fake_generate_json(
    self: LLMClient,
    system_prompt: str,
    user_prompt: str,
    schema_hint: Optional[str] = None,
) -> Tuple[Dict[str, Any], str]:
    hint = schema_hint or ""
    if '"chunk_id"' in hint:
        data: Dict[str, Any] = {
            "chunk_id": 1,
            "section_hint": "Section",
            "word_count": 200,
            "summary": "Key architecture, security, and budget updates reviewed.",
            "key_entities": ["Maya Chen", "David Park"],
            "decisions_found": ["Adopt managed AWS MSK."],
            "constraints_found": ["Q1 budget capped at $120,000/month."],
        }
    elif '"executive_summary"' in hint:
        data = {
            "document_title": "Project Helios Launch Readiness",
            "document_type": "Meeting Transcript",
            "executive_summary": "Launch readiness review confirming AWS MSK migration, security gates, and budget cap.",
            "intent_and_goals": ["Hit March 31 GA deadline without breaching compliance."],
            "key_decisions": [
                {"id": "DEC-01", "decision": "Adopt managed AWS MSK", "rationale": "Reduce ops toil", "source_chunks": [1]}
            ],
            "constraints": [
                {"id": "CON-01", "category": "Budget", "description": "Cap Q1 spend at $120k/month", "source_chunks": [2]}
            ],
            "stakeholders": ["Maya Chen", "David Park"],
            "timeline_highlights": ["GA target: March 31, 2026"],
            "chunk_digests": [],
        }
    elif '"tasks"' in hint:
        data = {
            "tasks": [
                {
                    "id": "ACT-01",
                    "title": "Complete MSK staging cutover",
                    "description": "Cut over event bus to managed AWS MSK in staging.",
                    "owner": "Hannah Brooks",
                    "owner_mentioned": True,
                    "deadline": "January 23, 2026",
                    "priority": "Critical",
                    "status": "Pending",
                    "dependencies": [],
                    "external_dependencies": [],
                    "acceptance_criteria": "Staging tests pass",
                    "linked_decision_ids": ["DEC-01"],
                    "source_chunks": [1],
                    "confidence": 0.92,
                },
                {
                    "id": "ACT-02",
                    "title": "Run multi-region failover drill",
                    "description": "Execute failover test after staging cutover completes.",
                    "owner": "David Park",
                    "owner_mentioned": True,
                    "deadline": "January 30, 2026",
                    "priority": "High",
                    "status": "Blocked",
                    "dependencies": ["ACT-01"],
                    "external_dependencies": [],
                    "acceptance_criteria": "Zero data loss",
                    "linked_decision_ids": ["DEC-01"],
                    "source_chunks": [1],
                    "confidence": 0.9,
                },
            ],
            "critical_path": [],
            "dependency_warnings": [],
        }
    else:
        data = {
            "items": [
                {
                    "id": "RSK-01",
                    "category": "Risk",
                    "severity": "High",
                    "likelihood": "Medium",
                    "title": "Legacy webhook relay incompatibility",
                    "description": "Cutting over without refactoring legacy webhooks may drop pilot events.",
                    "impact": "Silent event drops for pilot accounts",
                    "affected_refs": ["ACT-01", "DEC-01"],
                    "suggested_mitigation": "Assign contractor or finish adapter before cutover.",
                    "owner_to_resolve": "Maya Chen",
                    "source_chunks": [1],
                    "evidence_quote": "risk silent event drops",
                }
            ],
            "overall_readiness": "Proceed with Caution",
            "summary_assessment": "Technical progress is strong but webhook and security gates remain.",
        }
    self.call_count += 1
    return data, json.dumps(data)


def test_chunker_overlap_and_coverage():
    text = load_sample(next(iter(SAMPLE_CATALOG)))
    assert count_words(text) >= 500
    chunks = chunk_document(text, chunk_size_words=220, overlap_words=50)
    assert len(chunks) >= 3
    assert chunks[0].chunk_id == 1
    assert chunks[1].start_word < chunks[0].end_word


def test_shared_memory_tracks_provenance():
    mem = SharedMemory()
    mem.write("decisions", "SummaryAgent", "DEC-01", "Adopt AWS MSK", source_chunks=[1])
    mem.write("constraints", "SummaryAgent", "CON-01", "Budget cap $120k/month", source_chunks=[2])

    brief = mem.format_context_brief("ActionAgent", ["decisions", "constraints"])
    assert "DEC-01" in brief
    assert "CON-01" in brief
    assert all("ActionAgent" in e.consumed_by for e in mem.snapshot())


def test_extract_json_object_handles_fences_and_trailing_commas():
    raw = 'Result:\n```json\n{"ok": true, "items": [1, 2,],}\n```'
    assert extract_json_object(raw) == {"ok": True, "items": [1, 2]}


def test_dag_validation_detects_cycles_and_unknown_refs():
    out = ActionExtractionOutput(
        tasks=[
            ActionItem(id="ACT-01", title="A", description="A", dependencies=["ACT-02", "EXT-99"]),
            ActionItem(id="ACT-02", title="B", description="B", dependencies=["ACT-01"]),
        ]
    )
    res = validate_and_enrich_dag(out)
    assert any("Circular dependency" in w for w in res.dependency_warnings)
    assert any("unknown prerequisite" in w for w in res.dependency_warnings)
    assert "EXT-99" in res.tasks[0].external_dependencies
    assert res.critical_path == []


def test_dag_validation_computes_critical_path():
    out = ActionExtractionOutput(
        tasks=[
            ActionItem(id="ACT-01", title="Draft", description="Draft", owner="Alice", owner_mentioned=True),
            ActionItem(id="ACT-02", title="Review", description="Review", dependencies=["ACT-01"], owner="Bob", owner_mentioned=True),
            ActionItem(id="ACT-03", title="Deploy", description="Deploy", dependencies=["ACT-02"], owner="Carol", owner_mentioned=True),
        ]
    )
    res = validate_and_enrich_dag(out)
    assert res.critical_path == ["ACT-01", "ACT-02", "ACT-03"]


def test_orchestrator_end_to_end_with_mocked_gemini():
    text = load_sample(next(iter(SAMPLE_CATALOG)))
    events = []
    with patch.object(LLMClient, "generate_json", new=_fake_generate_json):
        orch = DocumentIntelligenceOrchestrator(
            llm_config=LLMConfig(api_key="test-key"),
            chunk_size_words=350,
            chunk_overlap_words=50,
            event_listener=events.append,
        )
        report = orch.analyze(text, document_name="Meeting Transcript")

    roundtrip = AnalysisReport.model_validate_json(report.model_dump_json())
    assert roundtrip.metadata.provider == "gemini"
    assert roundtrip.metadata.model == "gemini-2.0-flash"
    assert roundtrip.actions.critical_path == ["ACT-01", "ACT-02"]
    assert roundtrip.cross_agent_stats["memory_handoffs"] > 0
    assert len(events) >= 8
    assert "## 1. Context-Aware Summary" in report_to_markdown(roundtrip)
    assert len(actions_to_dataframe(roundtrip)) == 2
    assert len(risks_to_dataframe(roundtrip)) == 1
