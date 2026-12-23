"""Google Gemini LLM client with stdlib HTTP and robust JSON extraction."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

GEMINI_MODEL = "gemini-2.0-flash"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class LLMClientError(RuntimeError):
    """Raised when a Gemini API call fails irrecoverably."""


@dataclass
class LLMConfig:
    api_key: Optional[str] = None
    model: str = GEMINI_MODEL
    temperature: float = 0.2
    timeout_seconds: int = 60
    max_retries: int = 2

    def resolved_api_key(self) -> Optional[str]:
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = os.getenv(env_name)
            if val and val.strip():
                return val.strip()
        return None


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse the first valid JSON object from an LLM response."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty LLM response; expected JSON object.")

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in response: {cleaned[:240]}")

    candidate = cleaned[start : end + 1]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON root is not an object.")
    return parsed


class LLMClient:
    """Minimal JSON-oriented client for Google Gemini."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.call_count = 0

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_hint: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """Call Gemini and return (parsed_json_dict, raw_text)."""
        api_key = self.config.resolved_api_key()
        if not api_key:
            raise LLMClientError(
                "Missing Gemini API key. Enter it in the sidebar or set GEMINI_API_KEY."
            )

        full_system = system_prompt.strip()
        if schema_hint:
            full_system += (
                "\n\nReturn ONLY a valid JSON object matching this schema (no markdown, no commentary):\n"
                + schema_hint.strip()
            )

        url = f"{GEMINI_BASE_URL}/models/{self.config.model}:generateContent?key={api_key}"
        prompt_text = user_prompt
        last_err: Optional[Exception] = None

        for attempt in range(self.config.max_retries + 1):
            try:
                self.call_count += 1
                payload = {
                    "system_instruction": {"parts": [{"text": full_system}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
                    "generationConfig": {
                        "temperature": self.config.temperature,
                        "responseMimeType": "application/json",
                    },
                }
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    res = json.loads(resp.read().decode("utf-8"))

                candidates = res.get("candidates") or []
                if not candidates:
                    raise LLMClientError(f"Gemini returned no candidates: {str(res)[:300]}")
                parts = candidates[0].get("content", {}).get("parts", [])
                raw = "".join(p.get("text", "") for p in parts)
                return extract_json_object(raw), raw
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                last_err = LLMClientError(f"Gemini HTTP {exc.code}: {err_body}")
                if attempt < self.config.max_retries:
                    time.sleep(0.8 * (attempt + 1))
            except urllib.error.URLError as exc:
                last_err = LLMClientError(f"Network error contacting Gemini API: {exc.reason}")
                if attempt < self.config.max_retries:
                    time.sleep(0.8 * (attempt + 1))
            except (ValueError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    prompt_text = (
                        user_prompt
                        + f"\n\n[RETRY NOTE] Previous output failed JSON parsing ({exc}). "
                        "Respond with ONLY a single valid JSON object adhering strictly to the schema."
                    )

        raise LLMClientError(f"Gemini request failed: {last_err}") from last_err
