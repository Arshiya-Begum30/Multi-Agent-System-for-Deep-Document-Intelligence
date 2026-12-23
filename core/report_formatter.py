"""Export helpers converting AnalysisReport to Markdown and CSV tables."""

from __future__ import annotations

import io
import pandas as pd

from core.models import AnalysisReport


def report_to_markdown(report: AnalysisReport) -> str:
    m = report.metadata
    s = report.summary
    a = report.actions
    r = report.risks

    lines = [
        f"# Deep Document Intelligence Report — {s.document_title}",
        "",
        f"- **Run ID:** `{m.run_id}` | **Mode:** `{m.execution_mode}` | **Provider:** `{m.provider}/{m.model}`",
        f"- **Document Type:** {s.document_type} | **Words:** {m.word_count:,} | **Chunks:** {m.chunk_count}",
        f"- **Duration:** {m.total_duration_ms} ms | **Overall Readiness:** **{r.overall_readiness}**",
        "",
        "## 1. Context-Aware Summary",
        "",
        s.executive_summary,
        "",
        "### Intent & Goals",
    ]
    for g in s.intent_and_goals:
        lines.append(f"- {g}")

    lines += ["", "### Key Decisions"]
    for d in s.key_decisions:
        lines.append(f"- **{d.id}:** {d.decision} *(chunks: {d.source_chunks})*")

    lines += ["", "### Constraints"]
    for c in s.constraints:
        lines.append(f"- **{c.id} [{c.category}]:** {c.description} *(chunks: {c.source_chunks})*")

    lines += [
        "",
        "## 2. Action Items & Dependencies",
        "",
        f"- **Critical Path:** {' -> '.join(a.critical_path) if a.critical_path else 'N/A'}",
        "",
        "| ID | Task | Owner | Deadline | Priority | Status | Dependencies | Linked Decisions |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in a.tasks:
        deps = ", ".join(t.dependencies + t.external_dependencies) or "None"
        decs = ", ".join(t.linked_decision_ids) or "—"
        lines.append(
            f"| {t.id} | {t.title} | {t.owner} | {t.deadline or 'TBD'} | {t.priority} | {t.status} | {deps} | {decs} |"
        )

    lines += [
        "",
        "## 3. Risks, Open Questions, Missing Data & Assumptions",
        "",
        f"_{r.summary_assessment}_",
        "",
        "| ID | Category | Severity | Likelihood | Title | Affected Refs | Mitigation | Owner |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in r.items:
        refs = ", ".join(item.affected_refs) or "—"
        lines.append(
            f"| {item.id} | {item.category} | {item.severity} | {item.likelihood} | {item.title} | {refs} | {item.suggested_mitigation} | {item.owner_to_resolve} |"
        )

    lines += [
        "",
        "## 4. Orchestration & Memory Handoff Summary",
        "",
        f"- SharedMemory Entries: **{report.cross_agent_stats.get('memory_entries_total', 0)}**",
        f"- Cross-Agent Memory Handoffs: **{report.cross_agent_stats.get('memory_handoffs', 0)}**",
        f"- Dependency Edges Validated: **{report.cross_agent_stats.get('dependency_edges', 0)}**",
        "",
    ]
    return "\n".join(lines)


def actions_to_dataframe(report: AnalysisReport) -> pd.DataFrame:
    rows = []
    for t in report.actions.tasks:
        rows.append(
            {
                "ID": t.id,
                "Title": t.title,
                "Description": t.description,
                "Owner": t.owner,
                "Owner Explicit": t.owner_mentioned,
                "Deadline": t.deadline or "Missing",
                "Priority": t.priority,
                "Status": t.status,
                "Depends On": ", ".join(t.dependencies) if t.dependencies else "—",
                "External Deps": ", ".join(t.external_dependencies) if t.external_dependencies else "—",
                "Linked Decisions": ", ".join(t.linked_decision_ids) if t.linked_decision_ids else "—",
                "Chunks": ", ".join(str(c) for c in t.source_chunks),
                "Confidence": round(t.confidence, 2),
            }
        )
    return pd.DataFrame(rows)


def risks_to_dataframe(report: AnalysisReport) -> pd.DataFrame:
    rows = []
    for item in report.risks.items:
        rows.append(
            {
                "ID": item.id,
                "Category": item.category,
                "Severity": item.severity,
                "Likelihood": item.likelihood,
                "Title": item.title,
                "Description": item.description,
                "Impact": item.impact,
                "Affected Refs": ", ".join(item.affected_refs) if item.affected_refs else "—",
                "Mitigation": item.suggested_mitigation,
                "Owner": item.owner_to_resolve,
                "Chunks": ", ".join(str(c) for c in item.source_chunks),
            }
        )
    return pd.DataFrame(rows)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
