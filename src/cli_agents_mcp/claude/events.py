"""Pure JSONL event parser and compact telemetry reducer for `claude -p --output-format stream-json`."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..runtime import safe_float, safe_int, sanitize_utf8_text, truncate_text

RECENT_EVENT_LIMIT = 12
TEXT_PREVIEW_LIMIT = 240
TOOL_ARG_SUMMARY_LIMIT = 120

FILE_MUTATING_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}


def summarize_tool_args(tool_name: str, args: Any) -> str:
    """Return a single-line compact summary of a Claude tool_use input dict."""
    if not isinstance(args, dict) or not args:
        return ""
    if tool_name in ("Bash", "PowerShell", "bash"):
        cmd = args.get("command") or args.get("cmd") or ""
        return truncate_text(str(cmd), TOOL_ARG_SUMMARY_LIMIT)
    for key in ("file_path", "path", "notebook_path", "pattern", "query", "url", "description"):
        if key in args and args[key]:
            return truncate_text(str(args[key]), TOOL_ARG_SUMMARY_LIMIT)
    first_k = next(iter(args))
    return truncate_text(f"{first_k}={args[first_k]}", TOOL_ARG_SUMMARY_LIMIT)


def _extract_mutated_paths(args: Any) -> list[str]:
    if not isinstance(args, dict):
        return []
    found: list[str] = []
    for key in ("file_path", "path", "notebook_path", "target"):
        val = args.get(key)
        if isinstance(val, str) and val and val not in found:
            found.append(val)
    paths = args.get("paths")
    if isinstance(paths, list):
        for item in paths:
            if isinstance(item, str) and item and item not in found:
                found.append(item)
    return found


def extract_text_from_content(content: Any) -> str:
    """Extract plain text from a Claude message content array, skipping thinking/signature blobs."""
    if isinstance(content, str):
        return sanitize_utf8_text(content).strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            txt = item.get("text")
            if isinstance(txt, str) and txt:
                parts.append(sanitize_utf8_text(txt))
    return "\n".join(parts).strip()


@dataclass
class ActiveTool:
    tool_use_id: str
    tool_name: str
    summary: str
    started_at: float
    mutated_paths: list[str] = field(default_factory=list)


@dataclass
class ClaudeTelemetry:
    session_id: str | None = None
    model: str | None = None
    permission_mode: str | None = None
    phase: str = "starting"
    turns: int = 0
    tool_calls_count: int = 0
    event_count: int = 0
    thinking_chunks: int = 0
    text_chunks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    thinking_tokens: int = 0
    cost_usd: float = 0.0
    stop_reason: str | None = None
    result_subtype: str | None = None
    is_error: bool = False
    error_message: str | None = None
    final_text: str = ""
    last_text_preview: str = ""
    touched_files: list[str] = field(default_factory=list)
    active_tools: dict[str, ActiveTool] = field(default_factory=dict)
    recent_events: deque[str] = field(default_factory=lambda: deque(maxlen=RECENT_EVENT_LIMIT))

    def _record_event(self, elapsed_sec: float, label: str) -> None:
        self.recent_events.append(f"[{elapsed_sec:.0f}s] {sanitize_utf8_text(label)}")

    def _add_touched(self, path: str) -> None:
        clean = sanitize_utf8_text(path)
        if clean and clean not in self.touched_files:
            self.touched_files.append(clean)

    def apply_event(self, ev: dict[str, Any], now: float, started_at: float) -> str | None:
        """Apply one parsed JSONL event. Returns a short milestone message when noteworthy."""
        self.event_count += 1
        elapsed = max(0.0, now - started_at)
        ev_type = ev.get("type")

        sid = ev.get("session_id")
        if isinstance(sid, str) and sid and (self.session_id is None or ev_type in ("system", "result")):
            self.session_id = sanitize_utf8_text(sid)

        if ev_type == "system":
            subtype = ev.get("subtype")
            if subtype == "init":
                if ev.get("model"):
                    self.model = sanitize_utf8_text(str(ev["model"]))
                if ev.get("permissionMode"):
                    self.permission_mode = sanitize_utf8_text(str(ev["permissionMode"]))
                self.phase = "starting"
                self._record_event(elapsed, "init")
                return "init"
            if subtype == "compact_boundary":
                self.phase = "compacting"
                self._record_event(elapsed, "compaction")
                return "compaction"
            if subtype == "status" and ev.get("status") == "compacting":
                self.phase = "compacting"
                self._record_event(elapsed, "compacting")
                return "compacting"
            return None

        if ev_type == "stream_event":
            se = ev.get("event")
            if not isinstance(se, dict):
                return None
            se_type = se.get("type")
            is_subagent = ev.get("parent_tool_use_id") is not None
            if se_type == "message_start" and not is_subagent:
                msg = se.get("message")
                if isinstance(msg, dict) and msg.get("model"):
                    self.model = sanitize_utf8_text(str(msg["model"]))
                self.turns += 1
                self.phase = "turn_start"
                label = f"turn {self.turns} started"
                self._record_event(elapsed, label)
                return label
            if se_type == "content_block_start":
                cb = se.get("content_block")
                cb_type = cb.get("type") if isinstance(cb, dict) else None
                if cb_type in ("thinking", "redacted_thinking"):
                    self.phase = "thinking"
                    if not is_subagent:
                        self._record_event(elapsed, "thinking")
                        return f"turn {self.turns}: thinking"
                    return None
                if cb_type == "text":
                    self.phase = "generating"
                    return None
                if cb_type == "tool_use":
                    self.phase = "preparing_tool"
                    return None
                return None
            if se_type == "content_block_delta":
                delta = se.get("delta")
                d_type = delta.get("type") if isinstance(delta, dict) else None
                if d_type == "thinking_delta":
                    self.phase = "thinking"
                    self.thinking_chunks += 1
                elif d_type == "text_delta":
                    self.phase = "generating"
                    self.text_chunks += 1
                return None
            return None

        if ev_type == "assistant":
            msg = ev.get("message")
            if not isinstance(msg, dict):
                return None
            is_subagent = ev.get("parent_tool_use_id") is not None
            if not is_subagent:
                if msg.get("model"):
                    self.model = sanitize_utf8_text(str(msg["model"]))
                if msg.get("stop_reason"):
                    self.stop_reason = sanitize_utf8_text(str(msg["stop_reason"]))
            content = msg.get("content")
            milestone: str | None = None
            if isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "tool_use":
                        call_id = str(item.get("id") or f"call-{self.tool_calls_count + 1}")
                        tool_name = sanitize_utf8_text(str(item.get("name") or "tool"))
                        tool_input = item.get("input")
                        summary = summarize_tool_args(tool_name, tool_input)
                        mutated = _extract_mutated_paths(tool_input) if tool_name in FILE_MUTATING_TOOLS else []
                        if call_id not in self.active_tools:
                            self.tool_calls_count += 1
                        self.phase = f"tool:{tool_name}"
                        self.active_tools[call_id] = ActiveTool(
                            tool_use_id=call_id,
                            tool_name=tool_name,
                            summary=summary,
                            started_at=now,
                            mutated_paths=mutated,
                        )
                        label = f"tool_start {tool_name}" + (f": {summary}" if summary else "")
                        self._record_event(elapsed, label)
                        milestone = label
            if not is_subagent:
                txt = extract_text_from_content(content)
                if txt:
                    self.final_text = txt
                    self.last_text_preview = truncate_text(txt, TEXT_PREVIEW_LIMIT)
            return milestone

        if ev_type == "user":
            msg = ev.get("message")
            if not isinstance(msg, dict):
                return None
            content = msg.get("content")
            milestone = None
            if isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict) or item.get("type") != "tool_result":
                        continue
                    call_id = str(item.get("tool_use_id") or "")
                    active = self.active_tools.pop(call_id, None)
                    tool_name = active.tool_name if active else "tool"
                    dur = max(0.0, now - active.started_at) if active else 0.0
                    is_err = bool(item.get("is_error"))
                    if not is_err and active and active.tool_name in FILE_MUTATING_TOOLS:
                        for p in active.mutated_paths:
                            self._add_touched(p)
                    status = "err" if is_err else "ok"
                    label = f"tool_end {tool_name} ({status}, {dur:.1f}s)"
                    self._record_event(elapsed, label)
                    milestone = label
            if milestone and not self.active_tools:
                self.phase = "processing_tool_result"
            return milestone

        if ev_type == "result":
            subtype = ev.get("subtype")
            if isinstance(subtype, str) and subtype:
                self.result_subtype = sanitize_utf8_text(subtype)
            self.is_error = bool(ev.get("is_error", False))
            num_turns = safe_int(ev.get("num_turns"))
            if num_turns > 0:
                self.turns = num_turns
            stop_reason = ev.get("stop_reason")
            if isinstance(stop_reason, str) and stop_reason:
                self.stop_reason = sanitize_utf8_text(stop_reason)
            if ev.get("total_cost_usd") is not None:
                self.cost_usd = safe_float(ev.get("total_cost_usd"))

            model_usage = ev.get("modelUsage")
            usage = ev.get("usage")
            used_model_usage = False
            if isinstance(model_usage, dict):
                entries = [v for v in model_usage.values() if isinstance(v, dict)]
                if entries:
                    used_model_usage = True
                    self.input_tokens = sum(safe_int(e.get("inputTokens")) for e in entries)
                    self.output_tokens = sum(safe_int(e.get("outputTokens")) for e in entries)
                    self.cache_read_tokens = sum(
                        safe_int(e.get("cacheReadInputTokens")) for e in entries
                    )
                    self.cache_creation_tokens = sum(
                        safe_int(e.get("cacheCreationInputTokens")) for e in entries
                    )
                    model_thinking = sum(safe_int(e.get("thinkingTokens")) for e in entries)
                    if model_thinking > 0:
                        self.thinking_tokens = model_thinking
                    elif isinstance(usage, dict):
                        out_details = usage.get("output_tokens_details")
                        if isinstance(out_details, dict):
                            self.thinking_tokens = safe_int(out_details.get("thinking_tokens"))
            if not used_model_usage and isinstance(usage, dict):
                self.input_tokens = safe_int(usage.get("input_tokens"))
                self.output_tokens = safe_int(usage.get("output_tokens"))
                self.cache_read_tokens = safe_int(usage.get("cache_read_input_tokens"))
                self.cache_creation_tokens = safe_int(usage.get("cache_creation_input_tokens"))
                out_details = usage.get("output_tokens_details")
                if isinstance(out_details, dict):
                    self.thinking_tokens = safe_int(out_details.get("thinking_tokens"))

            is_err_result = self.is_error or bool(
                self.result_subtype and self.result_subtype.startswith("error_")
            )
            res_text = ev.get("result")
            if isinstance(res_text, str) and res_text.strip():
                clean = sanitize_utf8_text(res_text).strip()
                if is_err_result:
                    self.error_message = clean
                else:
                    self.final_text = clean
                    self.last_text_preview = truncate_text(clean, TEXT_PREVIEW_LIMIT)
            if is_err_result and not self.error_message:
                errors = ev.get("errors")
                if isinstance(errors, list) and errors:
                    self.error_message = truncate_text("; ".join(str(e) for e in errors[:3]), 500)

            self.phase = "failed" if is_err_result else "finished"
            label = f"result ({self.result_subtype or ('error' if is_err_result else 'ok')})"
            self._record_event(elapsed, label)
            return label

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
        total_tokens = (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_creation_tokens
        )
        return {
            "session_id": self.session_id,
            "model": self.model,
            "permission_mode": self.permission_mode,
            "phase": self.phase,
            "turns": self.turns,
            "tool_calls_count": self.tool_calls_count,
            "event_count": self.event_count,
            "active_tools": active,
            "touched_files": self.touched_files[-20:],
            "recent_events": list(self.recent_events),
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "cache_creation_tokens": self.cache_creation_tokens,
                "thinking_tokens": self.thinking_tokens,
                "total_tokens": total_tokens,
                "cost_usd": round(self.cost_usd, 6),
            },
            "stop_reason": self.stop_reason,
            "result_subtype": self.result_subtype,
            "is_error": self.is_error,
            "last_text_preview": self.last_text_preview,
        }
