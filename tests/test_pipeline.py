"""End-to-end tests for chunking, shared memory, DAG validation, Gemini JSON parsing, and orchestration."""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

from agents.action_agent import validate_and_enrich_dag
from core.chunker import chunk_document, count_words
from core.llm_client import LLMClient, LLMConfig, extract_json_object, load_local_env
from core.memory import SharedMemory
from core.models import ActionExtractionOutput, ActionItem, AnalysisReport
from core.orchestrator import DocumentIntelligenceOrchestrator
from core.report_formatter import actions_to_dataframe, report_to_markdown, risks_to_dataframe
from samples import SAMPLE_CATALOG, load_sample


def _fake_generate_json(
    self: LLMClient,
    system_prompt: str,
    user_prompt: str,
    schema_hint: str | None = None,
) -> Tuple[Dict[str, Any], str]:
    """Deterministic mock matching the exact schema requested by each agent."""
    if '"chunk_id"' in (schema_hint or ""):
        payload: Dict[str, Any] = {
            "chunk_id": 1,
            "section_hint": "Launch Readiness",
            "word_count": 250,
            "summary": "Team reviewed launch goals, MSK cutover, and security gates.",
            "key_entities": ["Maya Chen", "David Park", "Security Team"],
            "decisions_found": ["Adopt managed AWS MSK for event bus."],
            "constraints_found": ["Q1 infra budget capped at $120,000/month."],
        }
    elif '"executive_summary"' in (schema_hint or ""):
        payload = {
            "document_title": "Project Helios Launch Readiness",
            "document_type": "Meeting Transcript",
            "executive_summary": "Leadership aligned on March 31 GA contingent on AWS MSK cutover, 14-day IP retention, and security sign-off.",
            "intent_and_goals": ["Confirm March 31 GA readiness without violating SOC 2 or GDPR."],
            "key_decisions": [
                {"id": "DEC-01", "decision": "Adopt managed AWS MSK.", "rationale": "Lower operational toil.", "source_chunks": [1]},
                {"id": "DEC-02", "decision": "Drop raw IP log retention to 14 days.", "rationale": "Privacy posture.", "source_chunks": [2]},
            ],
            "constraints": [
                {"id": "CON-01", "category": "Budget", "description": "Monthly infra capped at $120,000.", "source_chunks": [2]},
            ],
            "stakeholders": ["Maya Chen", "David Park", "Priya Nair"],
            "timeline_highlights": ["GA target: March 31, 2026"],
            "chunk_digests": [],
        }
    elif '"tasks"' in (schema_hint or ""):
        payload = {
            "tasks": [
                {
                    "id": "ACT-01",
                    "title": "Complete AWS MSK cutover in staging",
                    "description": "Cut over staging event bus to managed AWS MSK.",
                    "owner": "Hannah Brooks",
                    "owner_mentioned": True,
                    "deadline": "January 23, 2026",
                    "priority": "Critical",
                    "status": "Pending",
                    "dependencies": [],
                    "external_dependencies": [],
                    "acceptance_criteria": "Zero dropped events in staging.",
                    "linked_decision_ids": ["DEC-01"],
                    "source_chunks": [1],
                    "confidence": 0.94,
                },
                {
                    "id": "ACT-02",
                    "title": "Run multi-region failover drill",
                    "description": "Execute failover drill after MSK staging cutover.",
                    "owner": "David Park",
                    "owner_mentioned": True,
                    "deadline": "January 30, 2026",
                    "priority": "High",
                    "status": "Blocked",
                    "dependencies": ["ACT-01"],
                    "external_dependencies": [],
                    "acceptance_criteria": "RTO under SLA target.",
                    "linked_decision_ids": ["DEC-01"],
                    "source_chunks": [1],
                    "confidence": 0.91,
                },
            ],
            "critical_path": [],
            "dependency_warnings": [],
        }
    else:
        payload = {
            "items": [
                {
                    "id": "RSK-01",
                    "category": "Risk",
                    "severity": "High",
                    "likelihood": "Medium",
                    "title": "Legacy webhook relay coupled to Kafka schema",
                    "description": "Blind cutover could drop pilot customer events.",
                    "impact": "Silent event loss for pilot accounts.",
                    "affected_refs": ["ACT-01", "DEC-01"],
                    "suggested_mitigation": "Refactor webhook relay prior to production cutover.",
                    "owner_to_resolve": "Engineering Manager",
                    "source_chunks": [1],
                    "evidence_quote": "risk silent event drops for our six pilot customers",
                },
                {
                    "id": "RSK-02",
                    "category": "Open Question",
                    "severity": "Medium",
                    "likelihood": "High",
                    "title": "24-hour breach notification SLA feasibility",
                    "description": "Unclear whether paging infrastructure supports 24h SLA.",
                    "impact": "Blocks NordBank contract execution.",
                    "affected_refs": ["CON-01"],
                    "suggested_mitigation": "Engineering & Legal joint review.",
                    "owner_to_resolve": "Carlos Rivera",
                    "source_chunks": [2],
                    "evidence_quote": None,
                },
            ],
            "overall_readiness": "Proceed with Caution",
            "summary_assessment": "Technical core is strong, but failover testing and legal SLA questions remain open.",
        }
    return payload, json.dumps(payload)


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
    assert "DEC-01" in brief and "CON-01" in brief
    assert all("ActionAgent" in e.consumed_by for e in mem.snapshot())


def test_load_local_env_does_not_override_existing(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_GEMINI_A=from_file\nTEST_GEMINI_B=from_file\n", encoding="utf-8")
    monkeypatch.delenv("TEST_GEMINI_A", raising=False)
    monkeypatch.setenv("TEST_GEMINI_B", "already_set")
    load_local_env(env_file)
    assert __import__("os").getenv("TEST_GEMINI_A") == "from_file"
    assert __import__("os").getenv("TEST_GEMINI_B") == "already_set"


def test_extract_json_object_handles_fences_and_trailing_commas():
    raw = "```json\n{\"ok\": true, \"items\": [1, 2, 3,],}\n```"
    assert extract_json_object(raw) == {"ok": True, "items": [1, 2, 3]}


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
            ActionItem(id="ACT-01", title="Draft", description="Draft spec", owner="Alice", owner_mentioned=True),
            ActionItem(id="ACT-02", title="Review", description="Review spec", dependencies=["ACT-01"], owner="Bob", owner_mentioned=True),
            ActionItem(id="ACT-03", title="Deploy", description="Deploy", dependencies=["ACT-02"], owner="Carol", owner_mentioned=True),
            ActionItem(id="ACT-04", title="Parallel", description="Parallel", owner="Dan", owner_mentioned=True),
        ]
    )
    res = validate_and_enrich_dag(out)
    assert res.critical_path == ["ACT-01", "ACT-02", "ACT-03"]


def test_orchestrator_end_to_end_mocked_gemini(monkeypatch):
    monkeypatch.setattr(LLMClient, "generate_json", _fake_generate_json)
    text = load_sample(next(iter(SAMPLE_CATALOG)))
    events = []
    orch = DocumentIntelligenceOrchestrator(
        llm_config=LLMConfig(api_key="test-key"),
        chunk_size_words=350,
        chunk_overlap_words=60,
        event_listener=events.append,
    )
    report = orch.analyze(text, document_name="meeting_transcript.txt")

    roundtrip = AnalysisReport.model_validate_json(report.model_dump_json())
    assert roundtrip.metadata.provider == "gemini"
    assert roundtrip.metadata.model == "gemini-3.1-flash-lite"
    assert roundtrip.actions.critical_path == ["ACT-01", "ACT-02"]
    assert len(roundtrip.summary.key_decisions) == 2
    assert len(roundtrip.risks.items) == 2
    assert roundtrip.cross_agent_stats["memory_handoffs"] > 0
    assert len(events) >= 8

    md = report_to_markdown(roundtrip)
    assert "## 1. Context-Aware Summary" in md
    assert len(actions_to_dataframe(roundtrip)) == 2
    assert len(risks_to_dataframe(roundtrip)) == 2
