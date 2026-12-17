from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from core.tokens import TokenCounter


@dataclass(frozen=True)
class TurnMessage:
    role: str  # "user" | "assistant" | "tool" | "summary"
    content: str
    created_at: float


class ShortTermMemoryManager:
    """SQLite-backed per-session short-term memory with strict token budgets and tool pruning.

    Compatible with LangGraph SqliteSaver via `get_langgraph_checkpointer(db_path)`.
    """

    def __init__(
        self,
        db_path: str | Path = "./data/short_term_memory.db",
        *,
        max_history_tokens: int = 600,
        keep_recent_messages: int = 6,
        counter: TokenCounter | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_history_tokens = max_history_tokens
        self.keep_recent_messages = keep_recent_messages
        self.counter = counter or TokenCounter()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_messages_sid ON session_messages(session_id, id)"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def add_message(self, session_id: str, role: str, content: str) -> None:
        if not session_id or not content:
            return
        self._conn.execute(
            "INSERT INTO session_messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, time.time()),
        )
        self._conn.commit()

    def clear_session(self, session_id: str) -> None:
        self._conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
        self._conn.commit()

    def get_raw_messages(self, session_id: str) -> list[TurnMessage]:
        rows = self._conn.execute(
            "SELECT role, content, created_at FROM session_messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [TurnMessage(role=r[0], content=r[1], created_at=r[2]) for r in rows]

    def get_optimized_history(self, session_id: str) -> str:
        """Return token-bounded conversation history:
        - Prunes bulky tool outputs from older turns
        - Summarizes overflow turns into a compact running header
        - Fits strictly within `max_history_tokens`
        """
        messages = self.get_raw_messages(session_id)
        if not messages:
            return ""

        recent_cutoff = max(0, len(messages) - self.keep_recent_messages)
        older = messages[:recent_cutoff]
        recent = messages[recent_cutoff:]

        # Compress older turns (skip bulky raw tool dumps)
        summary_lines: list[str] = []
        if older:
            for msg in older:
                if msg.role == "tool":
                    continue
                snippet = " ".join(msg.content.split())[:100]
                summary_lines.append(f"- {msg.role}: {snippet}")

        summary_block = ""
        if summary_lines:
            raw_summary = "Earlier context summary:\n" + "\n".join(summary_lines[-4:])
            summary_block = self.counter.truncate(raw_summary, int(self.max_history_tokens * 0.35))

        # Format recent turns, pruning bulky tool payloads to 1 short line
        recent_lines: list[str] = []
        for idx, msg in enumerate(recent):
            is_latest_tool = msg.role == "tool" and idx == len(recent) - 1
            if msg.role == "tool" and not is_latest_tool:
                recent_lines.append("[tool]: (previous tool payload pruned to save tokens)")
            else:
                text = self.counter.truncate(msg.content.strip(), 140)
                recent_lines.append(f"{msg.role}: {text}")

        remaining_budget = self.max_history_tokens - (
            self.counter.count(summary_block) + 2 if summary_block else 0
        )

        # Keep the newest lines that fit inside remaining_budget
        kept_recent: list[str] = []
        used = 0
        for line in reversed(recent_lines):
            cost = self.counter.count(line) + 1
            if used + cost > remaining_budget:
                break
            kept_recent.append(line)
            used += cost
        kept_recent.reverse()

        parts = [p for p in [summary_block, "\n".join(kept_recent)] if p]
        return "\n\n".join(parts)


def get_langgraph_checkpointer(db_path: str = "./data/langgraph_checkpoints.db"):
    """Return a LangGraph SqliteSaver if installed, else MemorySaver (or None)."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        return SqliteSaver(conn)
    except ImportError:
        try:
            from langgraph.checkpoint.memory import MemorySaver

            return MemorySaver()
        except ImportError:
            return None
