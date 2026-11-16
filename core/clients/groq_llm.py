from __future__ import annotations

from collections.abc import Iterator

from groq import Groq

from core.models.api import LLMUsage
from core.tokens import estimate_tokens


class GroqLLMClient:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = Groq(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str) -> tuple[str, LLMUsage]:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        text = response.choices[0].message.content or ""
        return text, self._usage_from_response(response, text=text, system=system, user=user)

    def stream_complete(self, system: str, user: str) -> Iterator[str | LLMUsage]:
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
            max_tokens=512,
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
            input_tokens=estimate_tokens(system) + estimate_tokens(user),
            output_tokens=estimate_tokens(text),
            total_tokens=estimate_tokens(system) + estimate_tokens(user) + estimate_tokens(text),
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
