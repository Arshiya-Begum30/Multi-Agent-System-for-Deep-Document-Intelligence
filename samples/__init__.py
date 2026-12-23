"""Bundled long-form sample documents (650+ words each) for instant evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

SAMPLES_DIR = Path(__file__).parent

SAMPLE_CATALOG: Dict[str, str] = {
    "Meeting Transcript — Project Helios Launch Readiness": "meeting_transcript.txt",
    "Legal Draft — Enterprise SaaS MSA & DPA Redline": "legal_draft.txt",
    "Project Brief — Legacy Billing to Cloud Migration": "project_brief.txt",
    "Policy Document — Corporate AI Governance & Data Retention": "policy_document.txt",
}


def load_sample(label: str) -> str:
    filename = SAMPLE_CATALOG[label]
    return (SAMPLES_DIR / filename).read_text(encoding="utf-8")
