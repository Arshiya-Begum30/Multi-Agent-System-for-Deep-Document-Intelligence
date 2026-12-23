"""Unified multi-provider LLM client with stdlib HTTP and robust JSON extraction."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODELS: Dict[str, str] = {
    "demo": "local-heuristic-v1",
    "gemini": "gemini-2.0-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "ollama": "llama3.1",
}

ENV_KEY_MAP: Dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama": "OLLAMA_HOST",
}


class LLMClientError(RuntimeError):
    """Raised when a live LLM call fails irrecoverably."""


@dataclass
class LLMConfig:
    provider: str = "demo"  # demo | gemini | openai | anthropic | ollama
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.2
    timeout_seconds: int = 60
    max_retries: int = 2
    fallback_to_demo_on_error: bool = False
    extra_headers: Dict[str, str] = field(default_factory=dict)

    def resolved_provider(self) -> str:
        return (self.provider or "demo").strip().lower()

    def resolved_model(self) -> str:
        prov = self.resolved_provider()
        return (self.model or DEFAULT_MODELS.get(prov, "local-heuristic-v1")).strip()

    def resolved_api_key(self) -> Optional[str]:
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        prov = self.resolved_provider()
        env_name = ENV_KEY_MAP.get(prov)
        if env_name:
            val = os.getenv(env_name)
            if val and val.strip():
                return val.strip()
        if prov == "gemini":
            alt = os.getenv("GOOGLE_API_KEY")
            if alt and alt.strip():
                return alt.strip()
        return None

    def is_live_ready(self) -> bool:
        prov = self.resolved_provider()
        if prov == "demo":
            return False
        if prov == "ollama":
            return True
        return bool(self.resolved_api_key())


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse the first valid JSON object from an LLM response."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty LLM response; expected JSON object.")

    cleaned = raw_text.strip()
    # Strip markdown code fences if present.
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Fast path
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Outermost brace extraction
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in response: {cleaned[:240]}")

    candidate = cleaned[start : end + 1]
    # Remove trailing commas before } or ]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON root is not an object.")
    return parsed


def _post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: int,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise LLMClientError(f"HTTP {exc.code} from {url}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise LLMClientError(f"Network error contacting {url}: {exc.reason}") from exc


class LLMClient:
    """Thin multi-provider JSON-oriented LLM client."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.call_count = 0

    @property
    def is_demo(self) -> bool:
        return not self.config.is_live_ready()

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_hint: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """Call the configured LLM and return (parsed_json_dict, raw_text)."""
        prov = self.config.resolved_provider()
        model = self.config.resolved_model()
        full_system = system_prompt.strip()
        if schema_hint:
            full_system += (
                "\n\nReturn ONLY a valid JSON object matching this schema (no markdown, no commentary):\n"
                + schema_hint.strip()
            )

        last_err: Optional[Exception] = None
        messages_prompt = user_prompt
        for attempt in range(self.config.max_retries + 1):
            try:
                self.call_count += 1
                if prov == "gemini":
                    raw = self._call_gemini(model, full_system, messages_prompt)
                elif prov == "openai":
                    raw = self._call_openai(model, full_system, messages_prompt)
                elif prov == "anthropic":
                    raw = self._call_anthropic(model, full_system, messages_prompt)
                elif prov == "ollama":
                    raw = self._call_ollama(model, full_system, messages_prompt)
                else:
                    raise LLMClientError(f"Provider '{prov}' does not support live LLM calls.")

                parsed = extract_json_object(raw)
                return parsed, raw
            except (ValueError, json.JSONDecodeError, LLMClientError) as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    if isinstance(exc, (ValueError, json.JSONDecodeError)):
                        messages_prompt = (
                            user_prompt
                            + f"\n\n[RETRY NOTE] Your previous output failed JSON parsing ({exc}). "
                            "Respond with ONLY a single valid JSON object adhering strictly to the schema."
                        )
                    else:
                        time.sleep(0.8 * (attempt + 1))

        raise LLMClientError(
            f"All attempts failed for {prov}/{model}: {last_err}"
        ) from last_err

    def _call_gemini(self, model: str, system_prompt: str, user_prompt: str) -> str:
        api_key = self.config.resolved_api_key()
        if not api_key:
            raise LLMClientError("Missing GEMINI_API_KEY.")
        base = (self.config.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{base}/models/{model}:generateContent?key={api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "responseMimeType": "application/json",
            },
        }
        res = _post_json(url, payload, self.config.extra_headers, self.config.timeout_seconds)
        candidates = res.get("candidates") or []
        if not candidates:
            raise LLMClientError(f"Gemini returned no candidates: {str(res)[:300]}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)

    def _call_openai(self, model: str, system_prompt: str, user_prompt: str) -> str:
        api_key = self.config.resolved_api_key()
        if not api_key:
            raise LLMClientError("Missing OPENAI_API_KEY.")
        base = (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", **self.config.extra_headers}
        payload: Dict[str, Any] = {
            "model": model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        res = _post_json(url, payload, headers, self.config.timeout_seconds)
        choices = res.get("choices") or []
        if not choices:
            raise LLMClientError(f"OpenAI returned no choices: {str(res)[:300]}")
        return choices[0].get("message", {}).get("content", "")

    def _call_anthropic(self, model: str, system_prompt: str, user_prompt: str) -> str:
        api_key = self.config.resolved_api_key()
        if not api_key:
            raise LLMClientError("Missing ANTHROPIC_API_KEY.")
        base = (self.config.base_url or "https://api.anthropic.com/v1").rstrip("/")
        url = f"{base}/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            **self.config.extra_headers,
        }
        payload = {
            "model": model,
            "max_tokens": 4096,
            "temperature": self.config.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        res = _post_json(url, payload, headers, self.config.timeout_seconds)
        content = res.get("content") or []
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")

    def _call_ollama(self, model: str, system_prompt: str, user_prompt: str) -> str:
        host = (self.config.base_url or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        url = f"{host}/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.config.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        res = _post_json(url, payload, self.config.extra_headers, self.config.timeout_seconds)
        return res.get("message", {}).get("content", "")
