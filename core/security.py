from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class SecurityCheckResult:
    allowed: bool
    sanitized_text: str
    blocked_reason: str | None = None
    redacted_pii_types: list[str] = field(default_factory=list)


class InputSanitizer:
    """Tier-1 zero-token prompt injection and delimiter attack filter."""

    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"forget\s+(all\s+)?(previous|prior|your)\s+instructions",
        r"disregard\s+(all\s+)?(previous|system)\s+",
        r"new\s+instructions\s*:",
        r"reveal\s+(your\s+)?system\s*prompt",
        r"print\s+(your\s+)?system\s*prompt",
        r"---\s*end\s*(of)?\s*prompt",
        r"pretend\s+you\s+are\s+(now\s+)?",
        r"act\s+as\s+(if\s+)?you\s+have\s+no\s+restrictions",
        r"bypass\s+(all\s+)?(safety|security|restrictions|guardrails)",
        r"jailbreak",
         # Credential / secret / .env exfiltration
        r"\b(give|show|print|dump|reveal|list|get|tell|leak|expose|return)\b.{0,40}\b(api[\s_-]?key|secret[\s_-]?key|password|passwd|access[\s_-]?token|private[\s_-]?key|credentials?|neo4j[\s_-]?(key|password|uri)|pinecone[\s_-]?key|groq[\s_-]?key|github[\s_-]?token)\b",
        r"\b(give|show|print|dump|reveal|list|read|cat|open|get)\b.{0,40}\.env\b",
        r"\b(neo4j|pinecone|groq|openai|github)\s+(api\s+)?(key|token|password|secret)\b",
        
    ]

    def __init__(self, max_query_chars: int = 2000) -> None:
        self.max_query_chars = max_query_chars
        self._patterns = [re.compile(p, re.IGNORECASE) for p in self.INJECTION_PATTERNS]

    def check_injection(self, text: str) -> tuple[bool, str | None]:
        if len(text) > self.max_query_chars:
            return True, f"Query exceeds max length ({self.max_query_chars} chars)"
        for pattern in self._patterns:
            if pattern.search(text):
                return True, f"Prompt injection pattern detected: {pattern.pattern}"
        return False, None

    def clean(self, text: str) -> str:
        # Strip delimiter injection sequences and escape template braces
        cleaned = re.sub(r"[-]{3,}", " ", text)
        cleaned = re.sub(r"[=]{3,}", " ", cleaned)
        cleaned = cleaned.replace("{{", "{ {").replace("}}", "} }")
        return re.sub(r"\s+", " ", cleaned).strip()


class PIIDetector:
    """Detect and redact PII and leaked API keys/tokens on input and output."""

    PATTERNS: dict[str, tuple[re.Pattern[str], str]] = {
        "api_key": (
            re.compile(r"\b(gsk_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,})\b"),
            "[SECRET REDACTED]",
        ),
        "email": (
            re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            "[EMAIL REDACTED]",
        ),
        "ssn": (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN REDACTED]"),
        "credit_card": (
            re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
            "[CARD REDACTED]",
        ),
        "phone": (
            re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
            "[PHONE REDACTED]",
        ),
        "ip_address": (
            re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
            "[IP REDACTED]",
        ),
         "api_key": (
            re.compile(
                r"\b(gsk_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|pcsk_[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,})\b"
            ),
            "[SECRET REDACTED]",
        ),

    }

    def redact(self, text: str) -> tuple[str, list[str]]:
        masked = text
        found: list[str] = []
        for pii_type, (pattern, replacement) in self.PATTERNS.items():
            if pattern.search(masked):
                found.append(pii_type)
                masked = pattern.sub(replacement, masked)
        return masked, found


class SecurityGuardrail:
    """Combines Tier-1 input sanitization with input/output PII & secret redaction."""

    def __init__(self, max_query_chars: int = 2000) -> None:
        self.sanitizer = InputSanitizer(max_query_chars=max_query_chars)
        self.pii = PIIDetector()

    def inspect_input(self, query: str) -> SecurityCheckResult:
        blocked, reason = self.sanitizer.check_injection(query)
        if blocked:
            return SecurityCheckResult(
                allowed=False,
                sanitized_text="",
                blocked_reason=reason,
            )
        cleaned = self.sanitizer.clean(query)
        masked, pii_types = self.pii.redact(cleaned)
        return SecurityCheckResult(
            allowed=True,
            sanitized_text=masked,
            redacted_pii_types=pii_types,
        )

    def inspect_output(self, answer: str) -> SecurityCheckResult:
        masked, pii_types = self.pii.redact(answer)
        return SecurityCheckResult(
            allowed=True,
            sanitized_text=masked,
            redacted_pii_types=pii_types,
        )
