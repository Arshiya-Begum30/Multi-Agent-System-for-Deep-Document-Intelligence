# Multi-Agent System for Deep Document Intelligence

An autonomous multi-agent AI system powered by **Google Gemini** that transforms long, unstructured documents (meeting transcripts, legal drafts, project briefs, policy documents) into unified, structured insights via a **SharedMemory blackboard** and **central orchestration layer**.

## Architecture

```mermaid
flowchart LR
    DOC["Long Unstructured Document<br/>(Upload .txt/.md/.pdf/.docx or Paste)"] --> CHK["Semantic Overlapping Chunker<br/>(Speaker & Heading Aware)"]
    CHK --> A1["Agent 1: Context-Aware<br/>Summary Agent<br/>(Map-Reduce Rolling Memory)"]
    A1 -->|Decisions, Constraints, Entities| MEM[("SharedMemory<br/>Blackboard<br/>(Provenance Tracked)")]
    MEM -->|Context Brief| A2["Agent 2: Action & Dependency<br/>Extraction Agent<br/>(NetworkX DAG Validator)"]
    A2 -->|Tasks, Owners, Deadlines, DAG Warnings| MEM
    MEM -->|DEC + CON + ACT + Warnings| A3["Agent 3: Risk & Open-Issues<br/>Agent<br/>(Cross-Agent Consistency Audit)"]
    A3 -->|Risks, Questions, Missing Data, Assumptions| MEM
    A1 --> RPT["Unified Structured Report<br/>(JSON / Tables / CSV / Markdown)"]
    A2 --> RPT
    A3 --> RPT
    MEM --> RPT
```

## Mandatory Agents

1. **Context-Aware Summary Agent** ([agents/summary_agent.py](agents/summary_agent.py)) — Hierarchical map-reduce over overlapping chunks with rolling memory preserving intent, constraints, critical decisions, stakeholders, and timelines.
2. **Action & Dependency Extraction Agent** ([agents/action_agent.py](agents/action_agent.py)) — Extracts structured JSON action items (`owner`, `deadline`, `priority`, `status`, `dependencies`, `external_dependencies`, `linked_decision_ids`) and validates dependency DAGs using `networkx` (cycle detection + critical path calculation).
3. **Risk & Open-Issues Agent** ([agents/risk_agent.py](agents/risk_agent.py)) — Surfaces **Risks**, **Open Questions**, **Missing Data**, and **Assumptions**, enriched with cross-agent audits over Agent 1 & Agent 2 outputs.

## One-Time Gemini API Key Setup (No Re-entering Ever)

### Option A — Local Development (`.env` file)
Copy `.env.example` to `.env` once and paste your key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```
The app automatically loads `.env` at startup. `.env` is listed in `.gitignore`, so it is never pushed to GitHub.

### Option B — Streamlit Community Cloud Deployment (Secrets)
In **Streamlit Community Cloud → App Settings → Secrets**, add once:
```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
```
Every deployment and document analysis reads the key automatically — you never need to re-enter it.

> Uses `gemini-3.1-flash-lite` by default with automatic Gemini Flash failover (`gemini-3.5-flash-lite` → `gemini-flash-lite-latest` → `gemini-flash-latest`) on timeouts or 503 errors. To override the primary model without editing code, optionally set `GEMINI_MODEL` in `.env` or Secrets.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Headless CLI Usage

```bash
python cli.py path/to/document.txt --output-json report.json --output-md report.md
```

## Running Tests

```bash
pytest -v
```
