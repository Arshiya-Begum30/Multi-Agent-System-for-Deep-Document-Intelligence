"""Google Gemini API client with automatic .env / environment / secrets key loading."""

from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-3.1-flash-lite"
GEMINI_FALLBACK_MODELS: Tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
)
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def load_local_env(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    path = env_path or (Path(__file__).resolve().parent.parent / ".env")
    if not path.is_file():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value
    except OSError:
        return


# Auto-load .env once on import so local runs never need manual key entry.
load_local_env()


class LLMClientError(RuntimeError):
    """Raised when a Gemini API call fails irrecoverably."""


@dataclass
class LLMConfig:
    api_key: Optional[str] = None
    model: Optional[str] = None
    temperature: float = 0.2
    timeout_seconds: int = 35
    max_retries: int = 2

    def resolved_provider(self) -> str:
        return DEFAULT_PROVIDER

    def resolved_model(self) -> str:
        if self.model and self.model.strip():
            return self.model.strip()
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        return env_model or DEFAULT_MODEL

    def candidate_models(self) -> List[str]:
        """Primary model followed by active Gemini Flash backups for 503/timeout resilience."""
        primary = self.resolved_model()
        out = [primary]
        for fallback in GEMINI_FALLBACK_MODELS:
            if fallback not in out:
                out.append(fallback)
        return out

    def resolved_api_key(self) -> Optional[str]:
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = os.getenv(env_name, "").strip()
            if val:
                return val
        return None

    def is_live_ready(self) -> bool:
        return bool(self.resolved_api_key())


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse the first valid JSON object from a Gemini response."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty response from Gemini; expected JSON object.")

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


def _post_json(url: str, payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise LLMClientError(f"Gemini HTTP {exc.code}: {err_body}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise LLMClientError(f"Gemini request timed out after {timeout}s") from exc
    except urllib.error.URLError as exc:
        raise LLMClientError(f"Network error contacting Gemini API: {exc.reason}") from exc


class LLMClient:
    """Google Gemini JSON-oriented client with retries and automatic model failover."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()
        self.call_count = 0

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_hint: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """Call Google Gemini and return (parsed_json_dict, raw_text)."""
        api_key = self.config.resolved_api_key()
        if not api_key:
            raise LLMClientError(
                "GEMINI_API_KEY is not configured. Add it once to your local .env file, "
                "environment variables, or Streamlit Cloud Secrets."
            )

        models = self.config.candidate_models()
        full_system = system_prompt.strip()
        if schema_hint:
            full_system += (
                "\n\nReturn ONLY a valid JSON object matching this schema (no markdown, no commentary):\n"
                + schema_hint.strip()
            )

        last_err: Optional[Exception] = None
        for model in models:
            prompt = user_prompt
            for attempt in range(self.config.max_retries + 1):
                try:
                    self.call_count += 1
                    raw = self._call_gemini(api_key, model, full_system, prompt)
                    parsed = extract_json_object(raw)
                    # Remember the working model for subsequent calls in this run.
                    self.config.model = model
                    return parsed, raw
                except (ValueError, json.JSONDecodeError, LLMClientError) as exc:
                    last_err = exc
                    err_str = str(exc)
                    # Immediately try next Gemini model on 404/503/timeout/429.
                    if isinstance(exc, LLMClientError) and any(
                        token in err_str for token in ("HTTP 404", "HTTP 503", "HTTP 429", "timed out")
                    ):
                        break
                    if attempt < self.config.max_retries:
                        if isinstance(exc, (ValueError, json.JSONDecodeError)):
                            prompt = (
                                user_prompt
                                + f"\n\n[RETRY NOTE] Your previous output failed JSON parsing ({exc}). "
                                "Respond with ONLY a single valid JSON object adhering strictly to the schema."
                            )
                        else:
                            time.sleep(0.8 * (attempt + 1))

        raise LLMClientError(f"Gemini request failed across {models}: {last_err}") from last_err

    def _call_gemini(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        url = f"{GEMINI_BASE_URL}/models/{model}:generateContent?key={api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "responseMimeType": "application/json",
            },
        }
        res = _post_json(url, payload, self.config.timeout_seconds)
        candidates = res.get("candidates") or []
        if not candidates:
            raise LLMClientError(f"Gemini returned no candidates: {str(res)[:300]}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)
