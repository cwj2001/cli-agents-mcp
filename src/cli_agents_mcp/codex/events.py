"""Pure JSONL event parser and compact telemetry reducer for `codex exec --json`."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..runtime import safe_int, sanitize_utf8_text, truncate_text

RECENT_EVENT_LIMIT = 12
TEXT_PREVIEW_LIMIT = 240
ITEM_SUMMARY_LIMIT = 120


def summarize_codex_item(item: dict[str, Any]) -> tuple[str, str]:
    """Return (tool_label, compact_summary) for a codex exec JSONL item."""
    itype = sanitize_utf8_text(str(item.get("type") or "item"))
    if itype == "command_execution":
        cmd = str(item.get("command") or "")
        return "bash", truncate_text(cmd, ITEM_SUMMARY_LIMIT)
    if itype == "file_change":
        changes = item.get("changes")
        if isinstance(changes, list) and changes:
            paths = [str(c.get("path")) for c in changes if isinstance(c, dict) and c.get("path")]
            if paths:
                return "file_change", truncate_text(", ".join(paths[:4]), ITEM_SUMMARY_LIMIT)
        return "file_change", ""
    if itype == "mcp_tool_call":
        server = sanitize_utf8_text(str(item.get("server") or ""))
        tool = sanitize_utf8_text(str(item.get("tool") or ""))
        label = f"mcp:{server}/{tool}" if server and tool else (tool or "mcp_tool")
        return label, ""
    if itype == "web_search":
        q = str(item.get("query") or "")
        return "web_search", truncate_text(q, ITEM_SUMMARY_LIMIT)
    return itype, ""


@dataclass
class ActiveItem:
    item_id: str
    tool_name: str
    summary: str
    started_at: float
    last_update_at: float


@dataclass
class CodexTelemetry:
    thread_id: str | None = None
    phase: str = "starting"
    turns: int = 0
    tool_calls_count: int = 0
    event_count: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    turn_completed: bool = False
    error_message: str | None = None
    final_text: str = ""
    last_text_preview: str = ""
    touched_files: list[str] = field(default_factory=list)
    active_tools: dict[str, ActiveItem] = field(default_factory=dict)
    recent_events: deque[str] = field(default_factory=lambda: deque(maxlen=RECENT_EVENT_LIMIT))

    def _record_event(self, elapsed_sec: float, label: str) -> None:
        self.recent_events.append(f"[{elapsed_sec:.0f}s] {sanitize_utf8_text(label)}")

    def _record_changes(self, item: dict[str, Any]) -> None:
        changes = item.get("changes")
        if not isinstance(changes, list):
            return
        for ch in changes:
            if isinstance(ch, dict):
                path = ch.get("path")
                if isinstance(path, str) and path:
                    clean = sanitize_utf8_text(path)
                    if clean and clean not in self.touched_files:
                        self.touched_files.append(clean)

    def apply_event(self, ev: dict[str, Any], now: float, started_at: float) -> str | None:
        """Apply one parsed JSONL event. Returns a short milestone message when noteworthy."""
        self.event_count += 1
        elapsed = max(0.0, now - started_at)
        ev_type = ev.get("type")

        if ev_type == "thread.started":
            tid = ev.get("thread_id")
            if isinstance(tid, str) and tid:
                self.thread_id = sanitize_utf8_text(tid)
            self.phase = "thread_started"
            self._record_event(elapsed, "thread_started")
            return "thread_started"

        if ev_type == "turn.started":
            self.turns += 1
            self.turn_completed = False
            self.final_text = ""
            self.last_text_preview = ""
            self.phase = "turn_start"
            msg = f"turn {self.turns} started"
            self._record_event(elapsed, msg)
            return msg

        if ev_type == "item.started":
            item = ev.get("item")
            if not isinstance(item, dict):
                return None
            itype = str(item.get("type") or "item")
            item_id = str(item.get("id") or f"item-{self.event_count}")

            if itype == "reasoning":
                self.phase = "thinking"
                self._record_event(elapsed, "thinking")
                return f"turn {self.turns}: thinking"

            if itype == "agent_message":
                self.phase = "generating"
                return None

            tool_name, summary = summarize_codex_item(item)
            self.tool_calls_count += 1
            self.phase = f"tool:{tool_name}"
            self.active_tools[item_id] = ActiveItem(
                item_id=item_id,
                tool_name=tool_name,
                summary=summary,
                started_at=now,
                last_update_at=now,
            )
            label = f"tool_start {tool_name}" + (f": {summary}" if summary else "")
            self._record_event(elapsed, label)
            return label

        if ev_type == "item.updated":
            item = ev.get("item")
            if isinstance(item, dict):
                item_id = str(item.get("id") or "")
                if item_id in self.active_tools:
                    self.active_tools[item_id].last_update_at = now
                elif item.get("type") == "reasoning":
                    self.phase = "thinking"
                elif item.get("type") == "agent_message":
                    self.phase = "generating"
            return None

        if ev_type == "item.completed":
            item = ev.get("item")
            if not isinstance(item, dict):
                return None
            itype = str(item.get("type") or "item")
            item_id = str(item.get("id") or "")

            if itype == "agent_message":
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    self.final_text = sanitize_utf8_text(txt).strip()
                    self.last_text_preview = truncate_text(self.final_text, TEXT_PREVIEW_LIMIT)
                self.phase = "generating"
                return None

            if itype == "reasoning":
                return None

            active = self.active_tools.pop(item_id, None)
            dur = (now - active.started_at) if active else 0.0
            tool_name, summary = summarize_codex_item(item)
            if active is None and itype in ("command_execution", "file_change", "mcp_tool_call", "web_search"):
                self.tool_calls_count += 1
            if itype == "file_change":
                fc_status = str(item.get("status") or "").lower()
                if fc_status not in ("failed", "error", "cancelled", "canceled", "declined"):
                    self._record_changes(item)

            if itype == "command_execution":
                code = item.get("exit_code")
                status = f"exit={code}" if code is not None else str(item.get("status") or "done")
            else:
                status = str(item.get("status") or "ok")

            label = f"tool_end {tool_name} ({status}, {dur:.1f}s)"
            if itype == "file_change" and summary:
                label = f"file_change: {summary}"
            self._record_event(elapsed, label)
            if not self.active_tools:
                self.phase = "processing_tool_result"
            return label

        if ev_type == "turn.completed":
            usage = ev.get("usage")
            if isinstance(usage, dict):
                self.input_tokens += safe_int(usage.get("input_tokens"))
                self.cached_input_tokens += safe_int(usage.get("cached_input_tokens"))
                self.cache_write_input_tokens += safe_int(usage.get("cache_write_input_tokens"))
                self.output_tokens += safe_int(usage.get("output_tokens"))
                self.reasoning_output_tokens += safe_int(usage.get("reasoning_output_tokens"))
            self.turn_completed = True
            self.phase = "finished"
            self._record_event(elapsed, f"turn {self.turns} completed")
            return f"turn {self.turns} completed"

        if ev_type == "turn.failed":
            err = ev.get("error")
            msg = err.get("message") if isinstance(err, dict) else str(err or "turn failed")
            self.error_message = sanitize_utf8_text(str(msg))
            self.phase = "failed"
            self._record_event(elapsed, f"turn_failed: {truncate_text(self.error_message, 100)}")
            return "turn_failed"

        if ev_type == "error":
            msg = sanitize_utf8_text(str(ev.get("message") or "codex error"))
            self.error_message = msg
            self._record_event(elapsed, f"error: {truncate_text(msg, 100)}")
            return f"error: {truncate_text(msg, 80)}"

        return None

    def snapshot(self, now: float) -> dict[str, Any]:
        """Return a compact, JSON-serializable telemetry dict (safe for LLM context)."""
        active = [
            {
                "tool": t.tool_name,
                "summary": t.summary,
                "running_sec": round(max(0.0, now - t.started_at), 1),
            }
            for t in self.active_tools.values()
        ]
        total_tokens = self.input_tokens + self.output_tokens
        return {
            "thread_id": self.thread_id,
            "phase": self.phase,
            "turns": self.turns,
            "tool_calls_count": self.tool_calls_count,
            "event_count": self.event_count,
            "active_tools": active,
            "touched_files": self.touched_files[-20:],
            "recent_events": list(self.recent_events),
            "usage": {
                "input_tokens": self.input_tokens,
                "cached_input_tokens": self.cached_input_tokens,
                "cache_write_input_tokens": self.cache_write_input_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_output_tokens": self.reasoning_output_tokens,
                "total_tokens": total_tokens,
            },
            "turn_completed": self.turn_completed,
            "last_text_preview": self.last_text_preview,
        }
