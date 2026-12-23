"""Headless CLI runner for batch analysis and CI/hackathon evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from core.llm_client import LLMConfig
from core.orchestrator import DocumentIntelligenceOrchestrator
from core.report_formatter import report_to_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Agent Deep Document Intelligence CLI")
    parser.add_argument("input_file", help="Path to a .txt or .md document")
    parser.add_argument("--provider", default="demo", choices=["demo", "gemini", "openai", "anthropic", "ollama"])
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--api-key", default=None, help="Optional API key override (or set env var)")
    parser.add_argument("--chunk-size", type=int, default=350, help="Target chunk size in words")
    parser.add_argument("--overlap", type=int, default=60, help="Word overlap between consecutive chunks")
    parser.add_argument("--output-json", default=None, help="Write structured JSON report to this path")
    parser.add_argument("--output-md", default=None, help="Write Markdown report to this path")
    parser.add_argument("--fallback-demo", action="store_true", help="Fallback to demo mode if live LLM fails")
    args = parser.parse_args()

    text = Path(args.input_file).read_text(encoding="utf-8")
    cfg = LLMConfig(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        fallback_to_demo_on_error=args.fallback_demo,
    )
    orchestrator = DocumentIntelligenceOrchestrator(
        llm_config=cfg,
        chunk_size_words=args.chunk_size,
        chunk_overlap_words=args.overlap,
        event_listener=lambda e: print(f"[{e.elapsed_ms:5d}ms] [{e.agent:12s}] {e.event_type.upper():12s} | {e.message}"),
    )
    report = orchestrator.analyze(text, document_name=Path(args.input_file).name)

    if args.output_json:
        Path(args.output_json).write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {args.output_json}")
    if args.output_md:
        Path(args.output_md).write_text(report_to_markdown(report), encoding="utf-8")
        print(f"Saved Markdown report -> {args.output_md}")
    if not args.output_json and not args.output_md:
        print("\n" + report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
