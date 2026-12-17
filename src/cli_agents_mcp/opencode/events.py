"""JSONL event parser and compact telemetry accumulator for `opencode run --format json`."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..runtime import (
    safe_float,
    safe_int,
    sanitize_utf8_text,
    truncate_text,
)

RECENT_EVENTS_LIMIT = 12
TEXT_PREVIEW_LIMIT = 240
FILE_EDIT_TOOLS = frozenset({"edit", "write", "patch", "apply_patch", "multiedit"})


def summarize_opencode_tool(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Return a short human-readable summary of an OpenCode tool call's arguments."""
    if not tool_input:
        return ""
    name = tool_name.lower()
    if name in ("shell", "bash"):
        cmd = tool_input.get("command")
        if isinstance(cmd, str) and cmd.strip():
            return truncate_text(sanitize_utf8_text(cmd.strip().splitlines()[0]), 120)
    for key in ("path", "filePath", "file_path", "pattern", "query", "url", "description", "agent"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return truncate_text(sanitize_utf8_text(val.strip()), 120)
    for val in tool_input.values():
        if isinstance(val, str) and val.strip():
            return truncate_text(sanitize_utf8_text(val.strip()), 100)
    return ""


def _extract_paths_from_files_list(raw_files: Any) -> list[str]:
    paths: list[str] = []
    if not isinstance(raw_files, list):
        return paths
    for entry in raw_files:
        if isinstance(entry, str) and entry.strip():
            paths.append(sanitize_utf8_text(entry.strip()))
        elif isinstance(entry, dict):
            for key in ("file", "path", "filePath", "file_path"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    paths.append(sanitize_utf8_text(val.strip()))
                    break
    return paths


def extract_touched_files_from_tool(tool_name: str, state: dict[str, Any]) -> list[str]:
    """Extract mutated file paths from a completed OpenCode tool_use state."""
    if tool_name.lower() not in FILE_EDIT_TOOLS:
        return []
    status = str(state.get("status") or "").lower()
    if status != "completed":
        return []

    found: list[str] = []
    meta = state.get("metadata")
    if isinstance(meta, dict):
        found.extend(_extract_paths_from_files_list(meta.get("files")))
        inner_meta = meta.get("metadata")
        if isinstance(inner_meta, dict):
            found.extend(_extract_paths_from_files_list(inner_meta.get("files")))

    tool_input = state.get("input")
    if isinstance(tool_input, dict):
        for key in ("path", "filePath", "file_path"):
            val = tool_input.get(key)
            if isinstance(val, str) and val.strip():
                found.append(sanitize_utf8_text(val.strip()))
                break
        found.extend(_extract_paths_from_files_list(tool_input.get("files")))

    deduped: list[str] = []
    seen: set[str] = set()
    for p in found:
        if p not in seen:
            seen.add(p)
            deduped.append(p)
    return deduped


@dataclass
class OpencodeTelemetry:
    """Compact live progress & usage state derived from `opencode run --format json` events."""

    session_id: str | None = None
    phase: str = "starting"
    turns: int = 0
    tool_calls_count: int = 0
    event_count: int = 0
    thinking_chunks: int = 0
    text_chunks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    stop_reason: str | None = None
    error_message: str | None = None
    final_text: str = ""
    last_text_preview: str = ""
    touched_files: list[str] = field(default_factory=list)
    recent_events: deque[str] = field(default_factory=lambda: deque(maxlen=RECENT_EVENTS_LIMIT))
    _seen_tool_ids: set[str] = field(default_factory=set, repr=False)
    _last_text_message_id: str | None = field(default=None, repr=False)
    _last_text_part_id: str | None = field(default=None, repr=False)

    def _record_event(self, elapsed_sec: float, label: str) -> None:
        self.recent_events.append(f"[{elapsed_sec:.0f}s] {label}")

    def _record_touched(self, path: str) -> None:
        clean = sanitize_utf8_text(path)
        if clean and clean not in self.touched_files:
            self.touched_files.append(clean)

    def apply_event(self, ev: dict[str, Any], *, now: float, started_at: float) -> str | None:
        """Process one decoded JSONL event. Returns a milestone string when noteworthy."""
        self.event_count += 1
        elapsed = max(0.0, now - started_at)
        ev_type = ev.get("type")
        part = ev.get("part") if isinstance(ev.get("part"), dict) else {}

        raw_sid = ev.get("sessionID") or part.get("sessionID")
        if isinstance(raw_sid, str) and raw_sid.strip():
            self.session_id = sanitize_utf8_text(raw_sid.strip())

        if ev_type == "step_start":
            self.turns += 1
            self.final_text = ""
            self.last_text_preview = ""
            self._last_text_part_id = self._last_text_message_id = None
            self.stop_reason = None
            self.phase = "turn_start"
            msg = f"turn {self.turns} started"
            self._record_event(elapsed, msg)
            return msg

        if ev_type == "text":
            txt = part.get("text")
            if isinstance(txt, str) and txt:
                clean = sanitize_utf8_text(txt)
                msg_id = part.get("messageID") if isinstance(part.get("messageID"), str) else None
                part_id = part.get("id") if isinstance(part.get("id"), str) else None
                if msg_id is not None and msg_id == self._last_text_message_id:
                    if part_id is not None and part_id == self._last_text_part_id:
                        self.final_text += clean
                    else:
                        self.final_text = f"{self.final_text}\n{clean}" if self.final_text else clean
                else:
                    self.final_text = clean
                    self._last_text_message_id = msg_id
                self._last_text_part_id = part_id
                self.text_chunks += 1
                self.phase = "generating"
                self.last_text_preview = truncate_text(self.final_text.strip(), TEXT_PREVIEW_LIMIT)
            return None

        if ev_type == "reasoning":
            # Never store raw thinking blobs in memory or telemetry snapshots
            self.thinking_chunks += 1
            self.phase = "thinking"
            return None

        if ev_type == "tool_use":
            tool_name = sanitize_utf8_text(str(part.get("tool") or part.get("name") or "tool"))
            call_id = part.get("id") or part.get("partID")
            call_key = str(call_id) if isinstance(call_id, str) and call_id else None
            if call_key is None or call_key not in self._seen_tool_ids:
                if call_key is not None and len(self._seen_tool_ids) < 10_000:
                    self._seen_tool_ids.add(call_key)
                self.tool_calls_count += 1

            state = part.get("state") if isinstance(part.get("state"), dict) else {}
            status = sanitize_utf8_text(str(state.get("status") or "completed")).lower()
            tool_input = state.get("input") if isinstance(state.get("input"), dict) else {}
            summary = summarize_opencode_tool(tool_name, tool_input)

            dur = 0.0
            tinfo = state.get("time")
            if isinstance(tinfo, dict):
                t_start = safe_float(tinfo.get("start"))
                t_end = safe_float(tinfo.get("end"))
                if t_end >= t_start and t_start > 0:
                    dur = (t_end - t_start) / 1000.0

            for path in extract_touched_files_from_tool(tool_name, state):
                self._record_touched(path)

            self.phase = "processing_tool_result"
            label = f"tool_end {tool_name}" + (f": {summary}" if summary else "")
            label += f" ({status}, {dur:.1f}s)"
            self._record_event(elapsed, label)
            return label

        if ev_type == "step_finish":
            self.cost_usd += max(0.0, safe_float(part.get("cost")))
            tokens = part.get("tokens")
            if isinstance(tokens, dict):
                self.input_tokens += max(0, safe_int(tokens.get("input")))
                self.output_tokens += max(0, safe_int(tokens.get("output")))
                self.reasoning_tokens += max(0, safe_int(tokens.get("reasoning")))
                cache = tokens.get("cache")
                if isinstance(cache, dict):
                    self.cache_read_tokens += max(0, safe_int(cache.get("read")))
                    self.cache_write_tokens += max(0, safe_int(cache.get("write")))
            reason = part.get("reason")
            if isinstance(reason, str) and reason.strip():
                self.stop_reason = sanitize_utf8_text(reason.strip())
            if self.stop_reason == "tool-calls":
                self.phase = "processing_tool_result"
            else:
                self.phase = "finished"
            label = f"turn {self.turns or 1} finished" + (
                f" ({self.stop_reason})" if self.stop_reason else ""
            )
            self._record_event(elapsed, label)
            return label

        if ev_type == "retry":
            attempt = safe_int(ev.get("attempt"))
            err = ev.get("error")
            emsg = err.get("message") if isinstance(err, dict) else str(err or "")
            self.phase = "retrying"
            label = f"retry attempt {attempt}" + (
                f": {truncate_text(sanitize_utf8_text(str(emsg)), 80)}" if emsg else ""
            )
            self._record_event(elapsed, label)
            return label

        if ev_type == "background_wait":
            jobs = ev.get("jobs")
            count = len(jobs) if isinstance(jobs, list) else 1
            self.phase = "waiting"
            label = f"waiting for {count} background job{'s' if count != 1 else ''}"
            self._record_event(elapsed, label)
            return label

        if ev_type == "error":
            err = ev.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or err.get("type") or "opencode error")
            else:
                msg = str(err or ev.get("message") or "opencode error")
            self.error_message = sanitize_utf8_text(msg)
            self.phase = "failed"
            self._record_event(elapsed, f"error: {truncate_text(self.error_message, 100)}")
            return f"error: {truncate_text(self.error_message, 80)}"

        return None

    def snapshot(self, now: float) -> dict[str, Any]:
        """Return a compact, JSON-serializable telemetry dict (safe for LLM context)."""
        del now
        total_tokens = (
            self.input_tokens
            + self.output_tokens
            + self.reasoning_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )
        return {
            "session_id": self.session_id,
            "phase": self.phase,
            "turns": self.turns,
            "tool_calls_count": self.tool_calls_count,
            "event_count": self.event_count,
            "touched_files": self.touched_files[-20:],
            "recent_events": list(self.recent_events),
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "cache_write_tokens": self.cache_write_tokens,
                "total_tokens": total_tokens,
                "cost_usd": round(self.cost_usd, 6),
            },
            "stop_reason": self.stop_reason,
            "last_text_preview": self.last_text_preview,
        }
