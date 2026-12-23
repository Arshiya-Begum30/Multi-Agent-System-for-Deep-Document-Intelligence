"""Streamlit UI for the Multi-Agent System for Deep Document Intelligence."""

from __future__ import annotations

import html
import io
import json
import os
from typing import Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from core.chunker import chunk_document, count_words
from core.llm_client import DEFAULT_MODELS, ENV_KEY_MAP, LLMConfig
from core.models import AnalysisReport, TraceEvent
from core.orchestrator import DocumentIntelligenceOrchestrator
from core.report_formatter import (
    actions_to_dataframe,
    dataframe_to_csv_bytes,
    report_to_markdown,
    risks_to_dataframe,
)
from samples import SAMPLE_CATALOG, load_sample

st.set_page_config(
    page_title="Deep Document Intelligence — Multi-Agent Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling (clean high-contrast dark-accent cards compatible with light/dark)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
    color: #f8fafc;
    padding: 1.4rem 1.75rem;
    border-radius: 14px;
    margin-bottom: 1.1rem;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.hero-banner h1 {
    margin: 0 0 0.3rem 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #ffffff;
}
.hero-banner p {
    margin: 0;
    font-size: 0.96rem;
    color: #cbd5e1;
}
.pill {
    display: inline-block;
    padding: 0.2rem 0.62rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.35rem;
    margin-bottom: 0.25rem;
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: rgba(30, 41, 59, 0.08);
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
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
    background: rgba(15, 23, 42, 0.025);
}
.trace-row {
    border-left: 3px solid #3b82f6;
    padding: 0.4rem 0.75rem;
    margin-bottom: 0.42rem;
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
            pages = [p.extract_text() or "" for p in reader.pages]
            return "\n\n".join(pages).strip()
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
        '  rankdir=LR;',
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
    decs = stats.get("decision_count", 0)
    cons = stats.get("constraint_count", 0)
    acts = stats.get("action_count", 0)
    risks = stats.get("risk_issue_count", 0)
    mem_total = stats.get("memory_entries_total", 0)
    handoffs = stats.get("memory_handoffs", 0)
    chunks = report.metadata.chunk_count

    return f"""
digraph Orchestration {{
  rankdir=LR;
  bgcolor="transparent";
  node [fontname="Helvetica", fontsize=10, style="rounded,filled", margin="0.16,0.1"];
  edge [fontname="Helvetica", fontsize=9, color="#475569"];

  DOC [shape=note, label="Input Document\\n({report.metadata.word_count:,} words)", fillcolor="#f1f5f9", color="#64748b"];
  CHK [shape=box, label="Semantic Chunker\\n({chunks} overlapping chunks)", fillcolor="#e0f2fe", color="#0284c7"];
  A1  [shape=box, label="Agent 1\\nSummary Agent\\n(Map-Reduce)", fillcolor="#dbeafe", color="#1d4ed8", penwidth=1.8];
  A2  [shape=box, label="Agent 2\\nAction & Dependency\\n(DAG Validator)", fillcolor="#dcfce7", color="#15803d", penwidth=1.8];
  A3  [shape=box, label="Agent 3\\nRisk & Open-Issues\\n(Cross-Agent Audit)", fillcolor="#fef3c7", color="#b45309", penwidth=1.8];
  MEM [shape=cylinder, label="SharedMemory\\nBlackboard\\n({mem_total} entries | {handoffs} reads)", fillcolor="#ede9fe", color="#6d28d9", penwidth=2.0];
  OUT [shape=folder, label="Structured Report\\nJSON / Table / CSV", fillcolor="#0f172a", fontcolor="#f8fafc", color="#334155"];

  DOC -> CHK;
  CHK -> A1 [label="chunks"];
  A1 -> MEM [label="{decs} DEC, {cons} CON", color="#1d4ed8"];
  MEM -> A2 [label="context brief", color="#6d28d9", style=dashed];
  A2 -> MEM [label="{acts} ACT + warns", color="#15803d"];
  MEM -> A3 [label="DEC+CON+ACT", color="#6d28d9", style=dashed];
  A3 -> MEM [label="{risks} RSK", color="#b45309"];
  A1 -> OUT;
  A2 -> OUT;
  A3 -> OUT;
  MEM -> OUT [style=dotted, label="audit trail"];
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
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Orchestration Settings")
    provider = st.selectbox(
        "LLM Provider",
        options=["demo", "gemini", "openai", "anthropic", "ollama"],
        index=0,
        format_func=lambda p: {
            "demo": "Demo Mode (No API Key Needed)",
            "gemini": "Google Gemini API",
            "openai": "OpenAI / Compatible API",
            "anthropic": "Anthropic Claude API",
            "ollama": "Local Ollama",
        }[p],
    )

    api_key = ""
    base_url = ""
    model_name = st.text_input("Model Name", value=DEFAULT_MODELS[provider])

    if provider in ("gemini", "openai", "anthropic"):
        env_var = ENV_KEY_MAP[provider]
        env_present = bool(os.getenv(env_var) or (provider == "gemini" and os.getenv("GOOGLE_API_KEY")))
        api_key = st.text_input(
            f"API Key ({env_var})",
            value="",
            type="password",
            help=f"Leave blank to use environment variable {env_var}.",
        )
        if env_present and not api_key:
            st.caption(f"Environment variable `{env_var}` detected.")
        elif not api_key:
            st.caption(f"Enter key or set `{env_var}` in environment.")
    if provider in ("openai", "ollama"):
        default_host = "http://localhost:11434" if provider == "ollama" else ""
        base_url = st.text_input(
            "Custom Base URL (optional)",
            value=default_host,
            help="Use for Ollama, Groq, OpenRouter, or vLLM OpenAI-compatible endpoints.",
        )

    fallback_demo = st.checkbox(
        "Fall back to Demo Mode on API error",
        value=True,
        help="Keeps hackathon demos running smoothly if an API key is missing or rate-limited.",
    )

    st.markdown("---")
    st.markdown("### Chunking & Memory")
    chunk_size = st.slider("Target chunk size (words)", min_value=150, max_value=700, value=320, step=20)
    chunk_overlap = st.slider("Chunk overlap (words)", min_value=0, max_value=140, value=50, step=10)

    st.markdown("---")
    st.markdown("### Mandatory Agents")
    st.markdown(
        """
- **1. Summary Agent** — map-reduce rolling memory preserving intent, constraints & decisions
- **2. Action & Dependency Agent** — structured tasks, owners, deadlines & DAG validation
- **3. Risk & Open-Issues Agent** — risks, questions, missing data, assumptions & cross-agent audit
        """
    )

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero-banner">
  <h1>🧠 Multi-Agent Deep Document Intelligence</h1>
  <p>Autonomous agents coordinated over a SharedMemory blackboard to transform long, unstructured documents into structured executive summaries, validated action dependency graphs, and risk audits.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Input Section
# ---------------------------------------------------------------------------
input_col, preview_col = st.columns([2.2, 1.0])

with input_col:
    source_mode = st.radio(
        "Document Source",
        options=["Built-in Sample", "Upload File (.txt, .md, .pdf)", "Paste Text"],
        horizontal=True,
    )
    doc_text = ""
    doc_name = "Pasted Document"

    if source_mode == "Built-in Sample":
        sample_label = st.selectbox("Choose a realistic long-form document (650+ words)", list(SAMPLE_CATALOG.keys()))
        doc_text = load_sample(sample_label)
        doc_name = sample_label
        with st.expander("Preview source document", expanded=False):
            st.text_area("Source text", value=doc_text, height=220, disabled=True, label_visibility="collapsed")
    elif source_mode == "Upload File (.txt, .md, .pdf)":
        uploaded = st.file_uploader("Upload document", type=["txt", "md", "pdf", "docx"])
        if uploaded is not None:
            doc_text = _extract_uploaded_text(uploaded)
            doc_name = uploaded.name
            with st.expander(f"Preview uploaded text ({doc_name})", expanded=False):
                st.text_area("Uploaded text", value=doc_text[:6000], height=200, disabled=True, label_visibility="collapsed")
    else:
        doc_name = st.text_input("Document Title / Label", value="Custom Unstructured Document")
        doc_text = st.text_area(
            "Paste long unstructured document (500+ words recommended)",
            height=220,
            placeholder="Paste a meeting transcript, legal draft, project brief, or policy document...",
        )

with preview_col:
    wc = count_words(doc_text) if doc_text.strip() else 0
    est_chunks = len(chunk_document(doc_text, chunk_size, chunk_overlap)) if doc_text.strip() else 0
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.markdown("**Document Readiness**")
    st.metric("Word Count", f"{wc:,}", delta="500+ recommended ✓" if wc >= 500 else ("Add more text" if wc > 0 else "Waiting"))
    st.metric("Estimated Semantic Chunks", est_chunks)
    mode_badge = "Live LLM" if (provider == "ollama" or (provider != "demo" and (api_key or os.getenv(ENV_KEY_MAP.get(provider, "")) or (provider == "gemini" and os.getenv("GOOGLE_API_KEY"))))) else "Local Demo Engine"
    st.markdown(f'<span class="pill pill-blue">Execution: {mode_badge}</span>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    run_clicked = st.button("🚀 Run Multi-Agent Analysis", type="primary", use_container_width=True, disabled=(wc == 0))

# ---------------------------------------------------------------------------
# Pipeline Execution with Live Orchestration Trace
# ---------------------------------------------------------------------------
if run_clicked and doc_text.strip():
    llm_cfg = LLMConfig(
        provider=provider,
        model=model_name or DEFAULT_MODELS[provider],
        api_key=api_key or None,
        base_url=base_url or None,
        fallback_to_demo_on_error=fallback_demo,
    )

    live_events: List[TraceEvent] = []
    with st.status("Orchestrating autonomous agents...", expanded=True) as status_box:
        log_placeholder = st.empty()

        def _on_event(evt: TraceEvent) -> None:
            live_events.append(evt)
            lines = [
                f"`{e.elapsed_ms:4d}ms` **[{e.agent}]** `{e.event_type}` — {e.message}"
                for e in live_events[-10:]
            ]
            log_placeholder.markdown("\n\n".join(lines))

        orchestrator = DocumentIntelligenceOrchestrator(
            llm_config=llm_cfg,
            chunk_size_words=chunk_size,
            chunk_overlap_words=chunk_overlap,
            event_listener=_on_event,
        )
        try:
            report = orchestrator.analyze(doc_text, document_name=doc_name)
            st.session_state["report"] = report
            status_box.update(
                label=f"Analysis complete in {report.metadata.total_duration_ms} ms ({report.metadata.execution_mode})",
                state="complete",
                expanded=False,
            )
        except Exception as exc:
            status_box.update(label=f"Orchestration failed: {exc}", state="error", expanded=True)
            st.error(f"Pipeline error: {exc}")

# ---------------------------------------------------------------------------
# Results Dashboard
# ---------------------------------------------------------------------------
report: AnalysisReport | None = st.session_state.get("report")

if report is None:
    st.info(
        "Select one of the bundled 650+ word sample documents (meeting transcript, legal draft, project brief, policy doc), "
        "upload a file, or paste text above — then click **Run Multi-Agent Analysis**."
    )
    st.stop()

st.markdown("---")

# Top Header & Readiness
meta = report.metadata
stats = report.cross_agent_stats
st.markdown(
    f"### {html.escape(report.summary.document_title)}\n"
    f'<span class="pill pill-blue">{html.escape(report.summary.document_type)}</span>'
    f'<span class="pill pill-slate">Run `{meta.run_id}`</span>'
    f'<span class="pill pill-purple">{meta.provider} / {meta.model} ({meta.execution_mode})</span>'
    + _readiness_pill(report.risks.overall_readiness),
    unsafe_allow_html=True,
)

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Chunks Processed", meta.chunk_count, f"{meta.word_count:,} words")
k2.metric("Decisions / Constraints", f"{stats['decision_count']} / {stats['constraint_count']}")
k3.metric("Action Items", stats["action_count"], f"{stats['dependency_edges']} dep edge(s)")
k4.metric("Risks & Open Issues", stats["risk_issue_count"], f"Crit: {stats['risk_by_severity'].get('Critical', 0)}")
k5.metric("Memory Handoffs", stats["memory_handoffs"], f"{meta.total_duration_ms} ms total")

tab_sum, tab_act, tab_rsk, tab_trace, tab_json = st.tabs(
    [
        "📝 Context-Aware Summary",
        "✅ Actions & Dependencies",
        "⚠️ Risks & Open Issues",
        "🕸️ Orchestration Trace & Memory",
        "📦 Structured JSON & Export",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Context-Aware Summary Agent
# ---------------------------------------------------------------------------
with tab_sum:
    st.markdown("#### Executive Summary")
    st.markdown(
        f'<div class="card-box">{html.escape(report.summary.executive_summary)}</div>',
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Intent & Core Goals")
        if report.summary.intent_and_goals:
            for goal in report.summary.intent_and_goals:
                st.markdown(f"- {goal}")
        else:
            st.caption("No explicit goal statements extracted.")

        st.markdown("#### Stakeholders & Entities")
        if report.summary.stakeholders:
            pills_html = "".join(
                f'<span class="pill pill-slate">{html.escape(s)}</span>'
                for s in report.summary.stakeholders
            )
            st.markdown(pills_html, unsafe_allow_html=True)
        else:
            st.caption("No named stakeholders extracted.")

    with c_right:
        st.markdown("#### Timeline Highlights")
        if report.summary.timeline_highlights:
            for th in report.summary.timeline_highlights:
                st.markdown(f"- {th}")
        else:
            st.caption("No explicit dates or milestone timelines detected.")

    st.markdown("#### Key Decisions")
    if report.summary.key_decisions:
        dec_df = pd.DataFrame(
            [
                {
                    "ID": d.id,
                    "Decision": d.decision,
                    "Rationale": d.rationale,
                    "Source Chunks": ", ".join(str(c) for c in d.source_chunks),
                }
                for d in report.summary.key_decisions
            ]
        )
        st.dataframe(dec_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No critical decisions identified.")

    st.markdown("#### Constraints & Guardrails")
    if report.summary.constraints:
        con_df = pd.DataFrame(
            [
                {
                    "ID": c.id,
                    "Category": c.category,
                    "Constraint": c.description,
                    "Source Chunks": ", ".join(str(x) for x in c.source_chunks),
                }
                for c in report.summary.constraints
            ]
        )
        st.dataframe(con_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No hard constraints identified.")

    with st.expander(f"Rolling Memory Chunk Digests ({len(report.summary.chunk_digests)} chunks)", expanded=False):
        st.caption("Shows how Agent 1 incrementally processed the long document using semantic chunking + rolling memory.")
        for dg in report.summary.chunk_digests:
            st.markdown(
                f"**Chunk {dg.chunk_id}** — *{dg.section_hint}* ({dg.word_count} words)\n\n"
                f"{dg.summary}"
            )
            if dg.key_entities:
                st.caption("Entities: " + ", ".join(dg.key_entities))
            st.markdown("---")

# ---------------------------------------------------------------------------
# Tab 2: Action & Dependency Extraction Agent
# ---------------------------------------------------------------------------
with tab_act:
    actions_df = actions_to_dataframe(report)
    if actions_df.empty:
        st.warning("No structured action items were extracted from this document.")
    else:
        f1, f2, f3 = st.columns(3)
        prio_filter = f1.multiselect(
            "Priority",
            options=["Critical", "High", "Medium", "Low"],
            default=["Critical", "High", "Medium", "Low"],
        )
        status_filter = f2.multiselect(
            "Status",
            options=sorted(actions_df["Status"].unique().tolist()),
            default=sorted(actions_df["Status"].unique().tolist()),
        )
        owner_filter = f3.multiselect(
            "Owner",
            options=sorted(actions_df["Owner"].unique().tolist()),
            default=[],
            placeholder="All owners",
        )

        filtered = actions_df[
            actions_df["Priority"].isin(prio_filter) & actions_df["Status"].isin(status_filter)
        ]
        if owner_filter:
            filtered = filtered[filtered["Owner"].isin(owner_filter)]

        if report.actions.critical_path:
            st.success("**Critical Path (Topological Longest Chain):** " + " → ".join(report.actions.critical_path))

        if report.actions.dependency_warnings:
            with st.expander(f"DAG & Ownership Warnings ({len(report.actions.dependency_warnings)})", expanded=True):
                for w in report.actions.dependency_warnings:
                    st.markdown(f"- ⚠️ {w}")

        st.markdown("#### Structured Action Items Table")
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Actions CSV",
            data=dataframe_to_csv_bytes(actions_df),
            file_name=f"actions_{meta.run_id}.csv",
            mime="text/csv",
        )

        col_dag, col_bar = st.columns([1.45, 1.0])
        with col_dag:
            st.markdown("#### Action Dependency Graph (Critical Path Highlighted)")
            try:
                st.graphviz_chart(_build_action_dag_dot(report), use_container_width=True)
            except Exception as exc:
                st.caption(f"Graphviz view unavailable: {exc}")
        with col_bar:
            st.markdown("#### Tasks by Priority & Ownership")
            chart_df = actions_df.copy()
            chart_df["Ownership"] = chart_df["Owner Explicit"].map({True: "Named Owner", False: "Unassigned"})
            bar = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Priority:N", sort=["Critical", "High", "Medium", "Low"]),
                    y=alt.Y("count():Q", title="Task Count"),
                    color=alt.Color(
                        "Ownership:N",
                        scale=alt.Scale(domain=["Named Owner", "Unassigned"], range=["#2563eb", "#f59e0b"]),
                    ),
                    tooltip=["Priority", "Ownership", "count()"],
                )
                .properties(height=280)
            )
            st.altair_chart(bar, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 3: Risk & Open-Issues Agent
# ---------------------------------------------------------------------------
with tab_rsk:
    st.markdown(
        _readiness_pill(report.risks.overall_readiness)
        + f" &nbsp; {html.escape(report.risks.summary_assessment)}",
        unsafe_allow_html=True,
    )
    risks_df = risks_to_dataframe(report)
    if risks_df.empty:
        st.success("No major risks, missing data, or open questions flagged.")
    else:
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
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
                .properties(height=240)
            )
            st.altair_chart(cat_chart, use_container_width=True)

        with c_chart2:
            st.markdown("#### Severity × Likelihood Heatmap")
            heat = (
                alt.Chart(risks_df)
                .mark_rect()
                .encode(
                    x=alt.X("Likelihood:N", sort=["Low", "Medium", "High"]),
                    y=alt.Y("Severity:N", sort=["Critical", "High", "Medium", "Low"]),
                    color=alt.Color("count():Q", scale=alt.Scale(scheme="orangered"), title="Issues"),
                    tooltip=["Severity", "Likelihood", "count()"],
                )
                .properties(height=240)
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

        rf1, rf2 = st.columns(2)
        cat_filter = rf1.multiselect(
            "Filter Category",
            options=sorted(risks_df["Category"].unique().tolist()),
            default=sorted(risks_df["Category"].unique().tolist()),
        )
        sev_filter = rf2.multiselect(
            "Filter Severity",
            options=["Critical", "High", "Medium", "Low"],
            default=["Critical", "High", "Medium", "Low"],
        )

        view_mode = st.radio("Display Format", ["Structured Table", "Detailed Cards"], horizontal=True)
        filtered_items = [
            it for it in report.risks.items if it.category in cat_filter and it.severity in sev_filter
        ]
        if view_mode == "Structured Table":
            st.dataframe(
                risks_df[risks_df["Category"].isin(cat_filter) & risks_df["Severity"].isin(sev_filter)],
                use_container_width=True,
                hide_index=True,
            )
        else:
            for item in filtered_items:
                refs_html = "".join(
                    f'<span class="pill pill-slate">{html.escape(r)}</span>'
                    for r in item.affected_refs
                )
                quote_html = (
                    f'<div class="small-muted"><em>Evidence: “{html.escape(item.evidence_quote)}”</em></div>'
                    if item.evidence_quote
                    else ""
                )
                st.markdown(
                    f"""
<div class="card-box">
  <div><strong>{html.escape(item.id)} — {html.escape(item.title)}</strong></div>
  <div style="margin:0.35rem 0;">{_cat_pill(item.category)}{_sev_pill(item.severity)}<span class="pill pill-slate">Likelihood: {html.escape(item.likelihood)}</span>{refs_html}</div>
  <div>{html.escape(item.description)}</div>
  <div class="small-muted" style="margin-top:0.35rem;"><strong>Impact:</strong> {html.escape(item.impact)} | <strong>Mitigation:</strong> {html.escape(item.suggested_mitigation)} | <strong>Owner:</strong> {html.escape(item.owner_to_resolve)}</div>
  {quote_html}
</div>
""",
                    unsafe_allow_html=True,
                )

        st.download_button(
            "Download Risks & Issues CSV",
            data=dataframe_to_csv_bytes(risks_df),
            file_name=f"risks_{meta.run_id}.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------------------
# Tab 4: Live Orchestration Trace & Shared-Memory Inspector
# ---------------------------------------------------------------------------
with tab_trace:
    st.markdown("#### Multi-Agent Coordination & Context-Sharing Architecture")
    st.caption(
        "Live flow showing how each autonomous agent publishes and consumes structured context via the SharedMemory blackboard."
    )
    try:
        st.graphviz_chart(_build_orchestration_dot(report), use_container_width=True)
    except Exception as exc:
        st.caption(f"Architecture diagram unavailable: {exc}")

    # Cross-agent stats row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Memory Entries", stats.get("memory_entries_total", 0))
    m2.metric("Entries Consumed Downstream", stats.get("memory_handoffs", 0))
    m3.metric("Action → Decision Links", stats.get("cross_links_action_to_decision", 0))
    m4.metric("Risk → Artifact Links", stats.get("cross_links_risk_to_artifacts", 0))

    st.markdown("#### Live Agent Execution Trace")
    agent_opts = sorted({t.agent for t in report.trace})
    sel_agents = st.multiselect("Filter by Agent", options=agent_opts, default=agent_opts)
    for evt in report.trace:
        if evt.agent not in sel_agents:
            continue
        css_cls = f"trace-row trace-{evt.event_type}"
        st.markdown(
            f'<div class="{css_cls}">'
            f'<strong>#{evt.step}</strong> &nbsp;<code>{evt.elapsed_ms:4d}ms</code> &nbsp;'
            f'<strong>[{html.escape(evt.agent)}]</strong> &nbsp;'
            f'<span class="pill pill-slate">{html.escape(evt.event_type)}</span> '
            f'{html.escape(evt.message)}'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### SharedMemory Blackboard Inspector")
    mem_rows = [
        {
            "ID": e.id,
            "Namespace": e.namespace,
            "Author Agent": e.author_agent,
            "Key": e.key,
            "Content": e.content,
            "Chunks": ", ".join(str(c) for c in e.source_chunks) if e.source_chunks else "—",
            "Consumed By (Downstream)": ", ".join(e.consumed_by) if e.consumed_by else "Not read yet",
            "Time": e.timestamp,
        }
        for e in report.memory_snapshot
    ]
    mem_df = pd.DataFrame(mem_rows)
    if not mem_df.empty:
        mf1, mf2 = st.columns(2)
        ns_sel = mf1.multiselect(
            "Filter Namespace",
            options=sorted(mem_df["Namespace"].unique().tolist()),
            default=sorted(mem_df["Namespace"].unique().tolist()),
        )
        only_shared = mf2.checkbox("Show only cross-agent handoffs (consumed downstream)", value=False)
        mem_filtered = mem_df[mem_df["Namespace"].isin(ns_sel)]
        if only_shared:
            mem_filtered = mem_filtered[mem_filtered["Consumed By (Downstream)"] != "Not read yet"]
        st.dataframe(mem_filtered, use_container_width=True, hide_index=True)

        # Memory namespace bar chart
        ns_chart = (
            alt.Chart(mem_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#6d28d9")
            .encode(
                x=alt.X("Namespace:N", sort="-y"),
                y=alt.Y("count():Q", title="Entries"),
                tooltip=["Namespace", "Author Agent", "count()"],
            )
            .properties(height=220)
        )
        st.altair_chart(ns_chart, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 5: Structured JSON & Export
# ---------------------------------------------------------------------------
with tab_json:
    st.markdown("#### Download Unified Outputs")
    d1, d2, d3, d4 = st.columns(4)
    full_json = report.model_dump_json(indent=2)
    md_text = report_to_markdown(report)
    d1.download_button(
        "⬇️ Full Report JSON",
        data=full_json.encode("utf-8"),
        file_name=f"document_intelligence_{meta.run_id}.json",
        mime="application/json",
        use_container_width=True,
    )
    d2.download_button(
        "⬇️ Markdown Report",
        data=md_text.encode("utf-8"),
        file_name=f"document_intelligence_{meta.run_id}.md",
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

    section = st.selectbox(
        "Inspect JSON Payload",
        options=["Full Unified Report", "Summary Only", "Actions & Dependencies Only", "Risks & Open Issues Only", "SharedMemory Snapshot", "Trace Events"],
    )
    payload_map: Dict[str, object] = {
        "Full Unified Report": report.model_dump(),
        "Summary Only": report.summary.model_dump(),
        "Actions & Dependencies Only": report.actions.model_dump(),
        "Risks & Open Issues Only": report.risks.model_dump(),
        "SharedMemory Snapshot": [e.model_dump() for e in report.memory_snapshot],
        "Trace Events": [t.model_dump() for t in report.trace],
    }
    st.json(payload_map[section], expanded=False)
