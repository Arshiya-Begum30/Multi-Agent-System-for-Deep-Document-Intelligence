"""End-to-end tests for chunking, shared memory, DAG validation, LLM JSON parsing, and multi-agent orchestration."""

from __future__ import annotations

import pytest

from agents.action_agent import validate_and_enrich_dag
from core.chunker import chunk_document, count_words
from core.llm_client import extract_json_object
from core.memory import SharedMemory
from core.models import ActionExtractionOutput, ActionItem, AnalysisReport
from core.orchestrator import DocumentIntelligenceOrchestrator
from core.report_formatter import actions_to_dataframe, report_to_markdown, risks_to_dataframe
from samples import SAMPLE_CATALOG, load_sample


def test_samples_exceed_recommended_length():
    for label in SAMPLE_CATALOG:
        text = load_sample(label)
        assert count_words(text) >= 500, f"Sample '{label}' should have 500+ words"


def test_chunker_overlap_and_coverage():
    text = load_sample(next(iter(SAMPLE_CATALOG)))
    chunks = chunk_document(text, chunk_size_words=220, overlap_words=50)
    assert len(chunks) >= 3
    assert chunks[0].chunk_id == 1
    assert all(c.word_count > 0 for c in chunks)
    # Verify overlapping chunks advance monotonically
    assert chunks[1].start_word < chunks[0].end_word


def test_shared_memory_tracks_provenance():
    mem = SharedMemory()
    mem.write("decisions", "SummaryAgent", "DEC-01", "Adopt AWS MSK", source_chunks=[1])
    mem.write("constraints", "SummaryAgent", "CON-01", "Budget cap $120k/month", source_chunks=[2])

    brief = mem.format_context_brief("ActionAgent", ["decisions", "constraints"])
    assert "DEC-01" in brief
    assert "CON-01" in brief

    snap = mem.snapshot()
    assert all("ActionAgent" in e.consumed_by for e in snap)


def test_extract_json_object_handles_fences_and_trailing_commas():
    raw = """Here is the result:
```json
{
  "ok": true,
  "items": [1, 2, 3,],
}
```
Hope this helps!"""
    parsed = extract_json_object(raw)
    assert parsed == {"ok": True, "items": [1, 2, 3]}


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


@pytest.mark.parametrize("sample_label", list(SAMPLE_CATALOG.keys()))
def test_orchestrator_end_to_end_demo_mode(sample_label: str):
    text = load_sample(sample_label)
    events = []
    orch = DocumentIntelligenceOrchestrator(
        chunk_size_words=280,
        chunk_overlap_words=40,
        event_listener=events.append,
    )
    report = orch.analyze(text, document_name=sample_label)

    # Validate round-trip JSON serialization
    roundtrip = AnalysisReport.model_validate_json(report.model_dump_json())
    assert roundtrip.metadata.word_count >= 500
    assert roundtrip.metadata.chunk_count >= 2
    assert len(roundtrip.summary.executive_summary) > 50
    assert len(roundtrip.summary.key_decisions) >= 1
    assert len(roundtrip.summary.constraints) >= 1
    assert len(roundtrip.actions.tasks) >= 2
    assert len(roundtrip.risks.items) >= 2
    assert roundtrip.cross_agent_stats["memory_handoffs"] > 0
    assert len(events) >= 8

    # Exporters work cleanly
    md = report_to_markdown(roundtrip)
    assert "## 1. Context-Aware Summary" in md
    assert len(actions_to_dataframe(roundtrip)) == len(roundtrip.actions.tasks)
    assert len(risks_to_dataframe(roundtrip)) == len(roundtrip.risks.items)
