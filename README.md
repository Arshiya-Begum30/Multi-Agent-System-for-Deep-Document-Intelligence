# Multi-Agent System for Deep Document Intelligence

A simple multi-agent AI system powered by **Google Gemini** (`gemini-2.0-flash`) that analyzes long, unstructured documents (meeting transcripts, legal drafts, project briefs, policy documents) and produces structured insights via a **SharedMemory blackboard** and **central orchestration layer**.

## Architecture

```mermaid
flowchart LR
    DOC["Long Unstructured Document<br/>(Paste or Upload .txt/.md/.pdf)"] --> CHK["Semantic Overlapping Chunker"]
    CHK --> A1["Agent 1: Context-Aware<br/>Summary Agent"]
    A1 -->|Decisions, Constraints, Entities| MEM[("SharedMemory<br/>Blackboard")]
    MEM -->|Context Brief| A2["Agent 2: Action & Dependency<br/>Extraction Agent"]
    A2 -->|Tasks & DAG Warnings| MEM
    MEM -->|DEC + CON + ACT| A3["Agent 3: Risk & Open-Issues<br/>Agent"]
    A3 -->|Risks, Questions, Missing Data, Assumptions| MEM
    A1 --> RPT["Structured Report<br/>(JSON / Tables / CSV / Markdown)"]
    A2 --> RPT
    A3 --> RPT
```

## Mandatory Agents

1. **Context-Aware Summary Agent** (`agents/summary_agent.py`): Map-reduce chunking with rolling memory preserving intent, constraints, and key decisions.
2. **Action & Dependency Extraction Agent** (`agents/action_agent.py`): Extracts structured tasks with owners, deadlines, priority, status, and validated dependency graphs (`networkx`).
3. **Risk & Open-Issues Agent** (`agents/risk_agent.py`): Identifies risks, open questions, missing data, and assumptions using shared context from Agents 1 and 2.

## Quickstart

```bash
pip install -r requirements.txt
set GEMINI_API_KEY=your_api_key_here   # or paste it in the sidebar
streamlit run app.py
```

### CLI Usage

```bash
python cli.py samples/meeting_transcript.txt --output-json report.json --output-md report.md
```

## Running Tests

```bash
pytest -v
```
