"""Simple Streamlit UI for the Multi-Agent Deep Document Intelligence system."""

from __future__ import annotations

import html
import io
import os
from typing import Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from core.chunker import chunk_document, count_words
from core.llm_client import LLMConfig
from core.models import AnalysisReport, TraceEvent
from core.orchestrator import DocumentIntelligenceOrchestrator
from core.report_formatter import (
    actions_to_dataframe,
    dataframe_to_csv_bytes,
    report_to_markdown,
    risks_to_dataframe,
)

st.set_page_config(
    page_title="Deep Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
    color: #f8fafc;
    padding: 1.35rem 1.7rem;
    border-radius: 14px;
    margin-bottom: 1.1rem;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.hero-banner h1 { margin: 0 0 0.25rem 0; font-size: 1.7rem; font-weight: 700; color: #ffffff; }
.hero-banner p { margin: 0; font-size: 0.95rem; color: #cbd5e1; }
.pill {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.35rem;
    margin-bottom: 0.25rem;
    border: 1px solid rgba(148, 163, 184, 0.35);
}
.pill-blue { background: #dbeafe; color: #1e40af; border-color: #93c5fd; }
.pill-green { background: #dcfce7; color: #166534; border-color: #86efac; }
.pill-amber { background: #fef3c7; color: #92400e; border-color: #fcd34d; }
.pill-red { background: #fee2e2; color: #991b1b; border-color: #fca5a5; }
.pill-purple { background: #ede9fe; color: #5b21b6; border-color: #c4b5fd; }
.pill-slate { background: #e2e8f0; color: #334155; border-color: #cbd5e1; }
.card-box {
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.85rem;
    background: rgba(15, 23, 42, 0.025);
}
.trace-row {
    border-left: 3px solid #3b82f6;
    padding: 0.4rem 0.75rem;
    margin-bottom: 0.4rem;
    background: rgba(59, 130, 246, 0.05);
    border-radius: 0 8px 8px 0;
    font-size: 0.88rem;
}
.trace-handoff { border-left-color: #8b5cf6; background: rgba(139, 92, 246, 0.06); }
.trace-memory_read { border-left-color: #0ea5e9; background: rgba(14, 165, 233, 0.06); }
.trace-memory_write { border-left-color: #14b8a6; background: rgba(20, 184, 166, 0.06); }
.trace-warning { border-left-color: #f59e0b; background: rgba(245, 158, 11, 0.08); }
.trace-error { border-left-color: #ef4444; background: rgba(239, 68, 68, 0.08); }
.trace-complete { border-left-color: #16a34a; background: rgba(22, 163, 74, 0.07); }
.small-muted { font-size: 0.82rem; color: #64748b; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _extract_uploaded_text(uploaded_file) -> str:
    raw = uploaded_file.read()
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw))
            return "\n\n".join(p.extract_text() or "" for p in reader.pages).strip()
        except Exception as exc:
            st.error(f"Could not extract text from PDF: {exc}")
            return ""
    if name.endswith(".docx"):
        try:
            import docx  # type: ignore

            doc = docx.Document(io.BytesIO(raw))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            st.warning("python-docx is not installed. Please upload .txt, .md, or .pdf, or paste text directly.")
            return ""
    return raw.decode("utf-8", errors="replace")


def _dot_escape(text: str, max_len: int = 34) -> str:
    clean = " ".join((text or "").split())
    if len(clean) > max_len:
        clean = clean[: max_len - 3] + "..."
    return clean.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _build_action_dag_dot(report: AnalysisReport) -> str:
    critical = set(report.actions.critical_path)
    lines = [
        "digraph ActionDAG {",
        "  rankdir=LR;",
        '  bgcolor="transparent";',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, margin="0.14,0.09"];',
        '  edge [color="#64748b", arrowsize=0.75];',
    ]
    prio_colors = {
        "Critical": ("#fee2e2", "#b91c1c"),
        "High": ("#fef3c7", "#b45309"),
        "Medium": ("#dbeafe", "#1d4ed8"),
        "Low": ("#e2e8f0", "#475569"),
    }
    for task in report.actions.tasks:
        fill, border = prio_colors.get(task.priority, ("#e2e8f0", "#475569"))
        penwidth = "2.6" if task.id in critical else "1.2"
        label = f"{task.id}: {_dot_escape(task.title, 28)}\\nOwner: {_dot_escape(task.owner, 22)}"
        if task.deadline:
            label += f"\\nDue: {_dot_escape(task.deadline, 20)}"
        lines.append(
            f'  "{task.id}" [label="{label}", fillcolor="{fill}", color="{border}", penwidth={penwidth}];'
        )
    for task in report.actions.tasks:
        for dep in task.dependencies:
            edge_color = "#dc2626" if (dep in critical and task.id in critical) else "#64748b"
            pw = "2.2" if (dep in critical and task.id in critical) else "1.2"
            lines.append(f'  "{dep}" -> "{task.id}" [color="{edge_color}", penwidth={pw}];')
    lines.append("}")
    return "\n".join(lines)


def _build_orchestration_dot(report: AnalysisReport) -> str:
    stats = report.cross_agent_stats
    return f"""
digraph Orchestration {{
  rankdir=LR;
  bgcolor="transparent";
  node [fontname="Helvetica", fontsize=10, style="rounded,filled", margin="0.16,0.1"];
  edge [fontname="Helvetica", fontsize=9, color="#475569"];

  DOC [shape=note, label="Input Document\\n({report.metadata.word_count:,} words)", fillcolor="#f1f5f9", color="#64748b"];
  CHK [shape=box, label="Semantic Chunker\\n({report.metadata.chunk_count} chunks)", fillcolor="#e0f2fe", color="#0284c7"];
  A1  [shape=box, label="Agent 1\\nSummary Agent", fillcolor="#dbeafe", color="#1d4ed8", penwidth=1.8];
  A2  [shape=box, label="Agent 2\\nAction & Dependency", fillcolor="#dcfce7", color="#15803d", penwidth=1.8];
  A3  [shape=box, label="Agent 3\\nRisk & Open-Issues", fillcolor="#fef3c7", color="#b45309", penwidth=1.8];
  MEM [shape=cylinder, label="SharedMemory\\n({stats.get('memory_entries_total', 0)} entries | {stats.get('memory_handoffs', 0)} reads)", fillcolor="#ede9fe", color="#6d28d9", penwidth=2.0];
  OUT [shape=folder, label="Structured Report", fillcolor="#0f172a", fontcolor="#f8fafc", color="#334155"];

  DOC -> CHK -> A1;
  A1 -> MEM [label="{stats.get('decision_count', 0)} DEC, {stats.get('constraint_count', 0)} CON", color="#1d4ed8"];
  MEM -> A2 [label="context", color="#6d28d9", style=dashed];
  A2 -> MEM [label="{stats.get('action_count', 0)} ACT", color="#15803d"];
  MEM -> A3 [label="DEC+CON+ACT", color="#6d28d9", style=dashed];
  A3 -> MEM [label="{stats.get('risk_issue_count', 0)} RSK", color="#b45309"];
  A1 -> OUT;
  A2 -> OUT;
  A3 -> OUT;
}}
"""


def _readiness_pill(readiness: str) -> str:
    cls = "pill-green"
    if "Caution" in readiness:
        cls = "pill-amber"
    elif "Blocked" in readiness:
        cls = "pill-red"
    return f'<span class="pill {cls}">Readiness: {html.escape(readiness)}</span>'


def _sev_pill(sev: str) -> str:
    cls = {"Critical": "pill-red", "High": "pill-amber", "Medium": "pill-blue", "Low": "pill-slate"}.get(sev, "pill-slate")
    return f'<span class="pill {cls}">{html.escape(sev)}</span>'


def _cat_pill(cat: str) -> str:
    cls = {
        "Risk": "pill-red",
        "Open Question": "pill-purple",
        "Missing Data": "pill-amber",
        "Assumption": "pill-blue",
    }.get(cat, "pill-slate")
    return f'<span class="pill {cls}">{html.escape(cat)}</span>'


# ---------------------------------------------------------------------------
# Sidebar (Simple: Gemini API Key + Chunking)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Settings")
    env_key_found = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    api_key = st.text_input(
        "Gemini API Key",
        value="",
        type="password",
        help="Leave blank if GEMINI_API_KEY is already set in your environment.",
    )
    if env_key_found and not api_key:
        st.caption("Using `GEMINI_API_KEY` from environment.")
    elif not api_key:
        st.caption("Powered by **Google Gemini** (`gemini-2.0-flash`).")

    st.markdown("---")
    st.markdown("### Chunking")
    chunk_size = st.slider("Chunk size (words)", min_value=150, max_value=700, value=320, step=20)
    chunk_overlap = st.slider("Chunk overlap (words)", min_value=0, max_value=140, value=50, step=10)

    st.markdown("---")
    st.markdown("### Agents")
    st.markdown(
        """
- **1. Summary Agent** — intent, decisions & constraints
- **2. Action & Dependency Agent** — tasks, owners, deadlines & DAG
- **3. Risk & Open-Issues Agent** — risks, questions, missing data & assumptions
        """
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero-banner">
  <h1>🧠 Multi-Agent Deep Document Intelligence</h1>
  <p>Upload or paste a long unstructured document to generate a context-aware summary, structured action dependency graph, and risk audit using three coordinated Google Gemini agents.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Input Section (Simple: Paste Text or Upload File)
# ---------------------------------------------------------------------------
input_col, info_col = st.columns([2.2, 1.0])

with input_col:
    source_mode = st.radio(
        "Document Input",
        options=["Paste Text", "Upload File (.txt, .md, .pdf)"],
        horizontal=True,
    )
    doc_text = ""
    doc_name = "Document"

    if source_mode == "Upload File (.txt, .md, .pdf)":
        uploaded = st.file_uploader("Upload document", type=["txt", "md", "pdf", "docx"])
        if uploaded is not None:
            doc_text = _extract_uploaded_text(uploaded)
            doc_name = uploaded.name
            with st.expander(f"Preview ({doc_name})", expanded=False):
                st.text_area("Uploaded text", value=doc_text[:6000], height=200, disabled=True, label_visibility="collapsed")
    else:
        doc_name = st.text_input("Document Title", value="Untitled Document")
        doc_text = st.text_area(
            "Paste document text (500+ words recommended)",
            height=220,
            placeholder="Paste a meeting transcript, legal draft, project brief, or policy document...",
        )

with info_col:
    wc = count_words(doc_text) if doc_text.strip() else 0
    est_chunks = len(chunk_document(doc_text, chunk_size, chunk_overlap)) if doc_text.strip() else 0
    has_key = bool(api_key.strip() or env_key_found)
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.metric("Word Count", f"{wc:,}", delta="500+ words ✓" if wc >= 500 else ("Add more text" if wc > 0 else "Waiting"))
    st.metric("Estimated Chunks", est_chunks)
    if not has_key:
        st.caption("⚠️ Add your Gemini API key in the sidebar to run.")
    st.markdown("</div>", unsafe_allow_html=True)

    run_clicked = st.button(
        "🚀 Analyze Document",
        type="primary",
        use_container_width=True,
        disabled=(wc == 0 or not has_key),
    )

# ---------------------------------------------------------------------------
# Run Orchestrator
# ---------------------------------------------------------------------------
if run_clicked and doc_text.strip():
    live_events: List[TraceEvent] = []
    with st.status("Running multi-agent analysis...", expanded=True) as status_box:
        log_placeholder = st.empty()

        def _on_event(evt: TraceEvent) -> None:
            live_events.append(evt)
            lines = [
                f"`{e.elapsed_ms:4d}ms` **[{e.agent}]** `{e.event_type}` — {e.message}"
                for e in live_events[-10:]
            ]
            log_placeholder.markdown("\n\n".join(lines))

        orchestrator = DocumentIntelligenceOrchestrator(
            llm_config=LLMConfig(api_key=api_key or None),
            chunk_size_words=chunk_size,
            chunk_overlap_words=chunk_overlap,
            event_listener=_on_event,
        )
        try:
            report = orchestrator.analyze(doc_text, document_name=doc_name)
            st.session_state["report"] = report
            status_box.update(
                label=f"Analysis complete in {report.metadata.total_duration_ms} ms",
                state="complete",
                expanded=False,
            )
        except Exception as exc:
            status_box.update(label=f"Analysis failed: {exc}", state="error", expanded=True)
            st.error(f"Error: {exc}")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
report: AnalysisReport | None = st.session_state.get("report")

if report is None:
    st.info("Enter your Gemini API key in the sidebar, paste or upload a document, and click **Analyze Document**.")
    st.stop()

st.markdown("---")
meta = report.metadata
stats = report.cross_agent_stats
st.markdown(
    f"### {html.escape(report.summary.document_title)}\n"
    f'<span class="pill pill-blue">{html.escape(report.summary.document_type)}</span>'
    f'<span class="pill pill-slate">Run `{meta.run_id}`</span>'
    + _readiness_pill(report.risks.overall_readiness),
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Chunks", meta.chunk_count, f"{meta.word_count:,} words")
k2.metric("Decisions / Constraints", f"{stats['decision_count']} / {stats['constraint_count']}")
k3.metric("Actions", stats["action_count"], f"{stats['dependency_edges']} dependencies")
k4.metric("Risks & Issues", stats["risk_issue_count"], f"Critical: {stats['risk_by_severity'].get('Critical', 0)}")
k5.metric("Memory Handoffs", stats["memory_handoffs"], f"{meta.total_duration_ms} ms")

tab_sum, tab_act, tab_rsk, tab_trace, tab_json = st.tabs(
    [
        "📝 Summary",
        "✅ Actions & Dependencies",
        "⚠️ Risks & Open Issues",
        "🕸️ Trace & Memory",
        "📦 JSON & Export",
    ]
)

with tab_sum:
    st.markdown("#### Executive Summary")
    st.markdown(f'<div class="card-box">{html.escape(report.summary.executive_summary)}</div>', unsafe_allow_html=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Intent & Goals")
        for goal in report.summary.intent_and_goals:
            st.markdown(f"- {goal}")
        st.markdown("#### Stakeholders")
        st.markdown(
            "".join(f'<span class="pill pill-slate">{html.escape(s)}</span>' for s in report.summary.stakeholders)
            or "None identified",
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown("#### Timeline Highlights")
        for th in report.summary.timeline_highlights:
            st.markdown(f"- {th}")

    st.markdown("#### Key Decisions")
    if report.summary.key_decisions:
        st.dataframe(
            pd.DataFrame(
                [
                    {"ID": d.id, "Decision": d.decision, "Rationale": d.rationale, "Chunks": ", ".join(map(str, d.source_chunks))}
                    for d in report.summary.key_decisions
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### Constraints")
    if report.summary.constraints:
        st.dataframe(
            pd.DataFrame(
                [
                    {"ID": c.id, "Category": c.category, "Constraint": c.description, "Chunks": ", ".join(map(str, c.source_chunks))}
                    for c in report.summary.constraints
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander(f"Rolling Chunk Digests ({len(report.summary.chunk_digests)})", expanded=False):
        for dg in report.summary.chunk_digests:
            st.markdown(f"**Chunk {dg.chunk_id}** — *{dg.section_hint}* ({dg.word_count} words)\n\n{dg.summary}")
            st.markdown("---")

with tab_act:
    actions_df = actions_to_dataframe(report)
    if actions_df.empty:
        st.warning("No action items extracted.")
    else:
        if report.actions.critical_path:
            st.success("**Critical Path:** " + " → ".join(report.actions.critical_path))
        if report.actions.dependency_warnings:
            with st.expander(f"Warnings ({len(report.actions.dependency_warnings)})", expanded=True):
                for w in report.actions.dependency_warnings:
                    st.markdown(f"- ⚠️ {w}")

        st.dataframe(actions_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Actions CSV",
            data=dataframe_to_csv_bytes(actions_df),
            file_name=f"actions_{meta.run_id}.csv",
            mime="text/csv",
        )

        col_dag, col_bar = st.columns([1.4, 1.0])
        with col_dag:
            st.markdown("#### Dependency Graph")
            st.graphviz_chart(_build_action_dag_dot(report), use_container_width=True)
        with col_bar:
            st.markdown("#### By Priority & Ownership")
            chart_df = actions_df.copy()
            chart_df["Ownership"] = chart_df["Owner Explicit"].map({True: "Named Owner", False: "Unassigned"})
            bar = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Priority:N", sort=["Critical", "High", "Medium", "Low"]),
                    y=alt.Y("count():Q", title="Tasks"),
                    color=alt.Color(
                        "Ownership:N",
                        scale=alt.Scale(domain=["Named Owner", "Unassigned"], range=["#2563eb", "#f59e0b"]),
                    ),
                    tooltip=["Priority", "Ownership", "count()"],
                )
                .properties(height=260)
            )
            st.altair_chart(bar, use_container_width=True)

with tab_rsk:
    st.markdown(
        _readiness_pill(report.risks.overall_readiness) + f" &nbsp; {html.escape(report.risks.summary_assessment)}",
        unsafe_allow_html=True,
    )
    risks_df = risks_to_dataframe(report)
    if risks_df.empty:
        st.success("No risks or open issues flagged.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Issues by Category")
            cat_chart = (
                alt.Chart(risks_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Category:N", title=None),
                    y=alt.Y("count():Q", title="Count"),
                    color=alt.Color(
                        "Severity:N",
                        sort=["Critical", "High", "Medium", "Low"],
                        scale=alt.Scale(
                            domain=["Critical", "High", "Medium", "Low"],
                            range=["#dc2626", "#f59e0b", "#3b82f6", "#94a3b8"],
                        ),
                    ),
                    tooltip=["Category", "Severity", "count()"],
                )
                .properties(height=230)
            )
            st.altair_chart(cat_chart, use_container_width=True)
        with c2:
            st.markdown("#### Severity × Likelihood")
            heat = (
                alt.Chart(risks_df)
                .mark_rect()
                .encode(
                    x=alt.X("Likelihood:N", sort=["Low", "Medium", "High"]),
                    y=alt.Y("Severity:N", sort=["Critical", "High", "Medium", "Low"]),
                    color=alt.Color("count():Q", scale=alt.Scale(scheme="orangered"), title="Issues"),
                    tooltip=["Severity", "Likelihood", "count()"],
                )
                .properties(height=230)
            )
            text_layer = (
                alt.Chart(risks_df)
                .mark_text(fontWeight="bold", fontSize=14, color="#0f172a")
                .encode(
                    x=alt.X("Likelihood:N", sort=["Low", "Medium", "High"]),
                    y=alt.Y("Severity:N", sort=["Critical", "High", "Medium", "Low"]),
                    text="count():Q",
                )
            )
            st.altair_chart(heat + text_layer, use_container_width=True)

        view_mode = st.radio("View", ["Table", "Cards"], horizontal=True)
        if view_mode == "Table":
            st.dataframe(risks_df, use_container_width=True, hide_index=True)
        else:
            for item in report.risks.items:
                refs_html = "".join(f'<span class="pill pill-slate">{html.escape(r)}</span>' for r in item.affected_refs)
                quote_html = (
                    f'<div class="small-muted"><em>“{html.escape(item.evidence_quote)}”</em></div>'
                    if item.evidence_quote
                    else ""
                )
                st.markdown(
                    f"""
<div class="card-box">
  <div><strong>{html.escape(item.id)} — {html.escape(item.title)}</strong></div>
  <div style="margin:0.35rem 0;">{_cat_pill(item.category)}{_sev_pill(item.severity)}<span class="pill pill-slate">Likelihood: {html.escape(item.likelihood)}</span>{refs_html}</div>
  <div>{html.escape(item.description)}</div>
  <div class="small-muted" style="margin-top:0.35rem;"><strong>Mitigation:</strong> {html.escape(item.suggested_mitigation)} | <strong>Owner:</strong> {html.escape(item.owner_to_resolve)}</div>
  {quote_html}
</div>
""",
                    unsafe_allow_html=True,
                )

        st.download_button(
            "Download Risks CSV",
            data=dataframe_to_csv_bytes(risks_df),
            file_name=f"risks_{meta.run_id}.csv",
            mime="text/csv",
        )

with tab_trace:
    st.markdown("#### Agent Coordination Flow")
    st.graphviz_chart(_build_orchestration_dot(report), use_container_width=True)

    st.markdown("#### Execution Trace")
    for evt in report.trace:
        st.markdown(
            f'<div class="trace-row trace-{evt.event_type}">'
            f'<strong>#{evt.step}</strong> &nbsp;<code>{evt.elapsed_ms:4d}ms</code> &nbsp;'
            f'<strong>[{html.escape(evt.agent)}]</strong> &nbsp;'
            f'<span class="pill pill-slate">{html.escape(evt.event_type)}</span> '
            f'{html.escape(evt.message)}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### SharedMemory Blackboard")
    mem_df = pd.DataFrame(
        [
            {
                "ID": e.id,
                "Namespace": e.namespace,
                "Author": e.author_agent,
                "Key": e.key,
                "Content": e.content,
                "Consumed By": ", ".join(e.consumed_by) if e.consumed_by else "—",
            }
            for e in report.memory_snapshot
        ]
    )
    if not mem_df.empty:
        only_shared = st.checkbox("Show only cross-agent handoffs", value=False)
        st.dataframe(
            mem_df[mem_df["Consumed By"] != "—"] if only_shared else mem_df,
            use_container_width=True,
            hide_index=True,
        )

with tab_json:
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "⬇️ Full JSON",
        data=report.model_dump_json(indent=2).encode("utf-8"),
        file_name=f"report_{meta.run_id}.json",
        mime="application/json",
        use_container_width=True,
    )
    d2.download_button(
        "⬇️ Markdown",
        data=report_to_markdown(report).encode("utf-8"),
        file_name=f"report_{meta.run_id}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    d3.download_button(
        "⬇️ Actions CSV",
        data=dataframe_to_csv_bytes(actions_to_dataframe(report)),
        file_name=f"actions_{meta.run_id}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d4.download_button(
        "⬇️ Risks CSV",
        data=dataframe_to_csv_bytes(risks_to_dataframe(report)),
        file_name=f"risks_{meta.run_id}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    section = st.selectbox("Inspect", ["Full Report", "Summary", "Actions", "Risks", "SharedMemory"])
    payload_map: Dict[str, object] = {
        "Full Report": report.model_dump(),
        "Summary": report.summary.model_dump(),
        "Actions": report.actions.model_dump(),
        "Risks": report.risks.model_dump(),
        "SharedMemory": [e.model_dump() for e in report.memory_snapshot],
    }
    st.json(payload_map[section], expanded=False)
