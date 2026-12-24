from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from groq import Groq

from core.models.api import LLMUsage
from core.observability import traced
from core.tokens import estimate_tokens

logger = logging.getLogger(__name__)

_NO_TOOLS_DIRECTIVE = (
    "\n\nImportant: Do NOT invoke, emit, or format any tool or function calls. "
    "Answer directly in plain Markdown using only the provided context."
)

_NO_TOOLS_JSON_DIRECTIVE = (
    "\n\nImportant: Do NOT invoke, emit, or format any tool or function calls. "
    "Respond strictly with a valid JSON object."
)


def _supports_reasoning_effort(model: str) -> bool:
    """Return True only for reasoning models that accept Groq's reasoning_effort param."""
    return (model or "").strip().lower().startswith("openai/gpt-oss")


class GroqLLMClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        response_format: dict[str, str] | None = None,
    ) -> None:
        self._client = Groq(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort
        self._response_format = response_format

    def _build_create_kwargs(
        self,
        *,
        sys_prompt: str,
        user: str,
        temperature: float,
        max_tokens: int,
        reasoning_effort: str | None,
        response_format: dict[str, str] | None,
        stream: bool = False,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if reasoning_effort and _supports_reasoning_effort(self._model):
            kwargs["reasoning_effort"] = reasoning_effort
        if response_format:
            kwargs["response_format"] = response_format
        if stream:
            kwargs["stream"] = True
        return kwargs

    @staticmethod
    def _directive_for(response_format: dict[str, str] | None) -> str:
        if response_format and response_format.get("type") == "json_object":
            return _NO_TOOLS_JSON_DIRECTIVE
        return _NO_TOOLS_DIRECTIVE

    @traced("groq_complete", run_type="llm")
    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        response_format: dict[str, str] | None = None,
    ) -> tuple[str, LLMUsage]:
        effective_max_tokens = max_tokens if max_tokens is not None else self._max_tokens
        effective_reasoning = (
            reasoning_effort if reasoning_effort is not None else self._reasoning_effort
        )
        effective_response_format = (
            response_format if response_format is not None else self._response_format
        )
        guarded_system = f"{system}{self._directive_for(effective_response_format)}"
        last_exc: Exception | None = None

        for attempt in range(2):
            sys_prompt = (
                guarded_system
                if attempt == 0
                else (
                    f"{guarded_system}\n"
                    "Respond strictly with plain text/Markdown. No JSON tool calls."
                )
            )
            try:
                response = self._client.chat.completions.create(
                    **self._build_create_kwargs(
                        sys_prompt=sys_prompt,
                        user=user,
                        temperature=0.2 if attempt == 0 else 0.0,
                        max_tokens=effective_max_tokens,
                        reasoning_effort=effective_reasoning,
                        response_format=effective_response_format,
                    )
                )
                choice = response.choices[0]
                text = choice.message.content or ""
                finish_reason = getattr(choice, "finish_reason", None)

                if text.strip() == "" and finish_reason == "length":
                    usage_raw = getattr(response, "usage", None)
                    completion_tokens = int(getattr(usage_raw, "completion_tokens", 0) or 0)
                    retry_max_tokens = min(effective_max_tokens * 2, 4096)
                    retry_reasoning = "low" if _supports_reasoning_effort(self._model) else None
                    logger.warning(
                        "Groq completion returned empty content at length limit "
                        "(model=%s, finish_reason=%s, completion_tokens=%s, max_tokens=%s); "
                        "retrying once with max_tokens=%s",
                        self._model,
                        finish_reason,
                        completion_tokens,
                        effective_max_tokens,
                        retry_max_tokens,
                    )
                    retry_response = self._client.chat.completions.create(
                        **self._build_create_kwargs(
                            sys_prompt=sys_prompt,
                            user=user,
                            temperature=0.2 if attempt == 0 else 0.0,
                            max_tokens=retry_max_tokens,
                            reasoning_effort=retry_reasoning,
                            response_format=effective_response_format,
                        )
                    )
                    retry_text = retry_response.choices[0].message.content or ""
                    return retry_text, self._usage_from_response(
                        retry_response, text=retry_text, system=sys_prompt, user=user
                    )

                return text, self._usage_from_response(
                    response, text=text, system=sys_prompt, user=user
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc)
                if attempt == 0 and (
                    "tool_use_failed" in err_msg or "Tool choice is none" in err_msg
                ):
                    last_exc = exc
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def stream_complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        response_format: dict[str, str] | None = None,
    ) -> Iterator[str | LLMUsage]:
        effective_max_tokens = max_tokens if max_tokens is not None else self._max_tokens
        effective_reasoning = (
            reasoning_effort if reasoning_effort is not None else self._reasoning_effort
        )
        effective_response_format = (
            response_format if response_format is not None else self._response_format
        )
        guarded_system = f"{system}{self._directive_for(effective_response_format)}"
        stream = self._client.chat.completions.create(
            **self._build_create_kwargs(
                sys_prompt=guarded_system,
                user=user,
                temperature=0.2,
                max_tokens=effective_max_tokens,
                reasoning_effort=effective_reasoning,
                response_format=effective_response_format,
                stream=True,
            )
        )
        parts: list[str] = []
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            content = getattr(delta, "content", None) if delta is not None else None
            if content:
                parts.append(content)
                yield content
        text = "".join(parts)
        # This Groq client build doesn't accept stream_options; estimate stream usage.
        yield LLMUsage(
            input_tokens=estimate_tokens(guarded_system) + estimate_tokens(user),
            output_tokens=estimate_tokens(text),
            total_tokens=(
                estimate_tokens(guarded_system)
                + estimate_tokens(user)
                + estimate_tokens(text)
            ),
        )

    @staticmethod
    def _usage_from_response(response, *, text: str, system: str, user: str) -> LLMUsage:
        usage_raw = getattr(response, "usage", None)
        if usage_raw is not None:
            input_tokens = int(getattr(usage_raw, "prompt_tokens", 0) or 0)
            output_tokens = int(getattr(usage_raw, "completion_tokens", 0) or 0)
            total_tokens = int(
                getattr(usage_raw, "total_tokens", 0) or (input_tokens + output_tokens)
            )
            return LLMUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            )
        return LLMUsage(
            input_tokens=estimate_tokens(system) + estimate_tokens(user),
            output_tokens=estimate_tokens(text),
            total_tokens=estimate_tokens(system) + estimate_tokens(user) + estimate_tokens(text),
        )
