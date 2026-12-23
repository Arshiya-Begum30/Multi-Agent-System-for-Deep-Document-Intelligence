# Multi-Agent System for Deep Document Intelligence

An autonomous multi-agent AI system that processes long, unstructured documents (meeting transcripts, legal drafts, project briefs, policy documents) and produces unified, structured insights via a **SharedMemory blackboard** and **central orchestration layer**.

## Architecture

```mermaid
flowchart LR
    DOC["Long Unstructured Document<br/>(500+ words, .txt/.md/.pdf)"] --> CHK["Semantic Overlapping Chunker<br/>(Speaker & Heading Aware)"]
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

## Key Features

- **3 Independent Autonomous Agents**
  1. **Context-Aware Summary Agent** (`agents/summary_agent.py`): Hierarchical map-reduce over overlapping chunks with rolling memory preserving intent, hard constraints, critical decisions, stakeholders, and timelines.
  2. **Action & Dependency Extraction Agent** (`agents/action_agent.py`): Produces structured JSON action items (`owner`, `deadline`, `priority`, `status`, `dependencies`, `external_dependencies`, `linked_decision_ids`) and validates dependency DAGs using `networkx` (cycle detection + critical path calculation).
  3. **Risk & Open-Issues Agent** (`agents/risk_agent.py`): Surfaces **Risks**, **Open Questions**, **Missing Data**, and **Assumptions**, augmented with cross-agent audits over Agent 1 & Agent 2 outputs (unowned tasks, missing deadlines, dependency cycles).
- **Multi-Provider LLM Support + Zero-Key Demo Mode** (`core/llm_client.py`, `core/demo_engine.py`): Works with **Google Gemini**, **OpenAI** (and compatible endpoints like Groq/OpenRouter), **Anthropic Claude**, **local Ollama**, or immediately out of the box via the document-grounded local Demo Mode engine.
- **Live Orchestration Trace & SharedMemory Inspector**: Inspect every agent step, memory write, downstream memory read (`consumed_by`), cross-agent artifact link, and Graphviz coordination diagram directly inside Streamlit.
- **Bundled 650+ Word Samples**: Meeting transcript, legal MSA/DPA draft, cloud migration project brief, and corporate AI governance policy.
- **Exports**: Structured JSON, Markdown report, Actions CSV, and Risks CSV.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Headless CLI Usage

```bash
# Demo Mode (no API key needed)
python cli.py samples/meeting_transcript.txt --output-json report.json --output-md report.md

# Live Gemini / OpenAI / Anthropic / Ollama
python cli.py samples/legal_draft.txt --provider gemini --output-json legal_report.json
python cli.py samples/project_brief.txt --provider ollama --model llama3.1
```

## Running Tests

```bash
pytest -v
```
