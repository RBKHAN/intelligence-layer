from __future__ import annotations

from collections.abc import Iterator

from groq import Groq

from core.models.api import LLMUsage
from core.tokens import estimate_tokens

from core.observability import traced

_NO_TOOLS_DIRECTIVE = (
    "\n\nImportant: Do NOT invoke, emit, or format any tool or function calls. "
    "Answer directly in plain Markdown using only the provided context."
)


class GroqLLMClient:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = Groq(api_key=api_key)
        self._model = model

    @traced("groq_complete", run_type="llm")
    def complete(self, system: str, user: str) -> tuple[str, LLMUsage]:
        guarded_system = f"{system}{_NO_TOOLS_DIRECTIVE}"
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
                    model=self._model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user},
                    ],
                    temperature=0.2 if attempt == 0 else 0.0,
                    max_tokens=1024,
                )
                text = response.choices[0].message.content or ""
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

    def stream_complete(self, system: str, user: str) -> Iterator[str | LLMUsage]:
        guarded_system = f"{system}{_NO_TOOLS_DIRECTIVE}"
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": guarded_system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
            max_tokens=1024,
            stream=True,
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
