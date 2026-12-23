"""Base abstraction for independent autonomous document intelligence agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from core.llm_client import LLMClient, LLMClientError
from core.memory import SharedMemory

T = TypeVar("T", bound=BaseModel)
TraceCallback = Callable[[str, str, str, Dict[str, Any]], None]


class BaseAutonomousAgent(ABC):
    """Defines shared lifecycle, prompt governance, memory I/O, and schema validation."""

    name: str = "BaseAgent"
    role: str = "Autonomous Specialist"
    system_prompt: str = "You are an autonomous document intelligence agent."

    def __init__(
        self,
        llm_client: LLMClient,
        memory: SharedMemory,
        trace_cb: Optional[TraceCallback] = None,
    ) -> None:
        self.llm = llm_client
        self.memory = memory
        self._trace_cb = trace_cb

    def log(self, event_type: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        if self._trace_cb:
            self._trace_cb(self.name, event_type, message, details or {})

    def call_llm_validated(
        self,
        user_prompt: str,
        model_cls: Type[T],
        schema_hint: str,
    ) -> T:
        """Invoke LLM expecting JSON that validates cleanly against a Pydantic model."""
        self.log(
            "llm_call",
            f"Calling {self.llm.config.resolved_provider()}/{self.llm.config.resolved_model()} for {model_cls.__name__}",
            {"prompt_chars": len(user_prompt)},
        )
        raw_dict, _ = self.llm.generate_json(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            schema_hint=schema_hint,
        )
        try:
            validated = model_cls.model_validate(raw_dict)
            self.log(
                "validation",
                f"Schema validated cleanly for {model_cls.__name__}",
                {"schema": model_cls.__name__},
            )
            return validated
        except ValidationError as exc:
            self.log(
                "warning",
                f"Schema validation required retry for {model_cls.__name__}",
                {"errors": exc.error_count()},
            )
            repair_prompt = (
                user_prompt
                + "\n\n[VALIDATION ERROR] Your JSON did not match the required schema:\n"
                + str(exc)[:1000]
                + "\nReturn a corrected JSON object with ALL required keys and exact types."
            )
            raw_dict_2, _ = self.llm.generate_json(
                system_prompt=self.system_prompt,
                user_prompt=repair_prompt,
                schema_hint=schema_hint,
            )
            validated = model_cls.model_validate(raw_dict_2)
            self.log(
                "validation",
                f"Schema validated after repair for {model_cls.__name__}",
                {"schema": model_cls.__name__},
            )
            return validated

    @abstractmethod
    def run(self, **kwargs: Any) -> BaseModel:
        """Execute this agent's autonomous workflow."""
        raise NotImplementedError
