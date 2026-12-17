"""Pure JSONL event parser and compact telemetry reducer for `pi -p --mode json`."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..runtime import safe_float, safe_int, sanitize_utf8_text, truncate_text

RECENT_EVENT_LIMIT = 12
TEXT_PREVIEW_LIMIT = 240
TOOL_ARG_SUMMARY_LIMIT = 120

FILE_MUTATING_TOOLS = {"edit", "write"}


def summarize_tool_args(tool_name: str, args: Any) -> str:
    """Return a single-line compact summary of a tool call's arguments."""
    if not isinstance(args, dict) or not args:
        return ""
    if tool_name in ("bash", "powershell", "sh", "zsh"):
        cmd = args.get("command") or args.get("cmd") or ""
        return truncate_text(str(cmd), TOOL_ARG_SUMMARY_LIMIT)
    for key in ("path", "file_path", "file", "target", "pattern", "query", "url"):
        if key in args and args[key]:
            return truncate_text(str(args[key]), TOOL_ARG_SUMMARY_LIMIT)
    if isinstance(args.get("paths"), list) and args["paths"]:
        joined = ", ".join(str(p) for p in args["paths"][:4] if p)
        if joined:
            return truncate_text(joined, TOOL_ARG_SUMMARY_LIMIT)
    first_k = next(iter(args))
    return truncate_text(f"{first_k}={args[first_k]}", TOOL_ARG_SUMMARY_LIMIT)


def _extract_mutated_paths(args: Any) -> list[str]:
    if not isinstance(args, dict):
        return []
    found: list[str] = []
    for key in ("path", "file_path", "file", "target"):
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
    """Extract plain assistant text from a pi message content array, skipping thinking/signature blobs."""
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


def extract_final_text(messages: Any) -> str:
    """Extract the last assistant text response from an agent_end messages list."""
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            txt = extract_text_from_content(msg.get("content"))
            if txt:
                return txt
    return ""


def _extract_last_assistant_message(messages: Any) -> dict[str, Any] | None:
    if not isinstance(messages, list):
        return None
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            return msg
    return None


@dataclass
class ActiveTool:
    tool_call_id: str
    tool_name: str
    summary: str
    started_at: float
    last_update_at: float
    mutated_paths: list[str] = field(default_factory=list)


@dataclass
class PiTelemetry:
    session_id: str | None = None
    model: str | None = None
    provider: str | None = None
    response_model: str | None = None
    thinking_level: str | None = None
    phase: str = "starting"
    turns: int = 0
    tool_calls_count: int = 0
    event_count: int = 0
    thinking_chunks: int = 0
    text_chunks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    stop_reason: str | None = None
    error_message: str | None = None
    will_retry: bool = False
    is_settled: bool = False
    aborted: bool = False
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

    def _accumulate_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        self.input_tokens += safe_int(usage.get("input"))
        self.output_tokens += safe_int(usage.get("output"))
        self.cache_read_tokens += safe_int(usage.get("cacheRead"))
        self.cache_write_tokens += safe_int(usage.get("cacheWrite"))
        self.reasoning_tokens += safe_int(usage.get("reasoning"))
        self.total_tokens += safe_int(usage.get("totalTokens"))
        cost = usage.get("cost")
        if isinstance(cost, dict):
            self.cost_usd += safe_float(cost.get("total"))

    def _update_assistant_metadata(self, message: dict[str, Any]) -> None:
        if message.get("model"):
            self.model = sanitize_utf8_text(str(message["model"]))
        if message.get("provider"):
            self.provider = sanitize_utf8_text(str(message["provider"]))
        if message.get("responseModel"):
            self.response_model = sanitize_utf8_text(str(message["responseModel"]))
        if message.get("thinkingLevel"):
            self.thinking_level = sanitize_utf8_text(str(message["thinkingLevel"]))

    def apply_event(self, ev: dict[str, Any], now: float, started_at: float) -> str | None:
        """Apply one parsed JSONL event. Returns a short milestone message when noteworthy."""
        self.event_count += 1
        elapsed = max(0.0, now - started_at)
        ev_type = ev.get("type")

        if ev_type == "session":
            sid = ev.get("id")
            if isinstance(sid, str) and sid:
                self.session_id = sanitize_utf8_text(sid)
            return None

        if ev_type in ("agent_start", "turn_start"):
            self.is_settled = False
            self.will_retry = False
            self.final_text = ""
            self.last_text_preview = ""
            self.stop_reason = None
            self.error_message = None

        if ev_type == "agent_start":
            self.phase = "starting"
            self._record_event(elapsed, "agent_start")
            return "agent_start"

        if ev_type == "turn_start":
            self.turns += 1
            self.phase = "turn_start"
            msg = f"turn {self.turns} started"
            self._record_event(elapsed, msg)
            return msg

        if ev_type == "message_start":
            message = ev.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                self._update_assistant_metadata(message)
            return None

        if ev_type == "message_update":
            ame = ev.get("assistantMessageEvent")
            if not isinstance(ame, dict):
                return None
            ame_type = ame.get("type")
            if ame_type == "thinking_start":
                self.phase = "thinking"
                self._record_event(elapsed, "thinking")
                return f"turn {self.turns}: thinking"
            if ame_type == "thinking_delta":
                self.phase = "thinking"
                self.thinking_chunks += 1
                return None
            if ame_type == "text_start":
                self.phase = "generating"
                return None
            if ame_type == "text_delta":
                self.phase = "generating"
                self.text_chunks += 1
                return None
            if ame_type == "text_end":
                content = ame.get("content")
                if isinstance(content, str) and content.strip():
                    self.last_text_preview = truncate_text(content, TEXT_PREVIEW_LIMIT)
                return None
            if ame_type == "toolcall_start":
                self.phase = "preparing_tool"
                return None
            return None

        if ev_type == "tool_execution_start":
            call_id = str(ev.get("toolCallId") or f"call-{self.tool_calls_count + 1}")
            tool_name = sanitize_utf8_text(str(ev.get("toolName") or "tool"))
            args = ev.get("args")
            summary = summarize_tool_args(tool_name, args)
            mutated = _extract_mutated_paths(args) if tool_name in FILE_MUTATING_TOOLS else []
            self.tool_calls_count += 1
            self.phase = f"tool:{tool_name}"
            self.active_tools[call_id] = ActiveTool(
                tool_call_id=call_id,
                tool_name=tool_name,
                summary=summary,
                started_at=now,
                last_update_at=now,
                mutated_paths=mutated,
            )
            label = f"tool_start {tool_name}" + (f": {summary}" if summary else "")
            self._record_event(elapsed, label)
            return label

        if ev_type == "tool_execution_update":
            call_id = str(ev.get("toolCallId") or "")
            if call_id in self.active_tools:
                self.active_tools[call_id].last_update_at = now
            return None

        if ev_type == "tool_execution_end":
            call_id = str(ev.get("toolCallId") or "")
            tool_name = sanitize_utf8_text(str(ev.get("toolName") or "tool"))
            active = self.active_tools.pop(call_id, None)
            if active is None:
                self.tool_calls_count += 1
            raw_dur_ms = ev.get("durationMs")
            if (
                isinstance(raw_dur_ms, (int, float))
                and not isinstance(raw_dur_ms, bool)
                and math.isfinite(raw_dur_ms)
                and raw_dur_ms >= 0
            ):
                dur = float(raw_dur_ms) / 1000.0
            else:
                dur = max(0.0, now - active.started_at) if active else 0.0
            is_error = bool(ev.get("isError"))
            if not is_error and tool_name in FILE_MUTATING_TOOLS and active:
                for p in active.mutated_paths:
                    self._add_touched(p)
            status = "err" if is_error else "ok"
            label = f"tool_end {tool_name} ({status}, {dur:.1f}s)"
            self._record_event(elapsed, label)
            if not self.active_tools:
                self.phase = "processing_tool_result"
            return label

        if ev_type == "message_end":
            message = ev.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                self._update_assistant_metadata(message)
                stop_reason = message.get("stopReason")
                if isinstance(stop_reason, str) and stop_reason:
                    self.stop_reason = sanitize_utf8_text(stop_reason)
                    if self.stop_reason in ("error", "aborted"):
                        err_msg = message.get("errorMessage")
                        if isinstance(err_msg, str) and err_msg.strip():
                            self.error_message = sanitize_utf8_text(err_msg.strip())
                    elif self.stop_reason in ("stop", "toolUse", "length"):
                        self.error_message = None
                self._accumulate_usage(message.get("usage"))
                txt = extract_text_from_content(message.get("content"))
                if txt:
                    self.final_text = txt
                    self.last_text_preview = truncate_text(txt, TEXT_PREVIEW_LIMIT)
            return None

        if ev_type == "turn_end":
            self.phase = "turn_end"
            return None

        if ev_type == "agent_end":
            self.will_retry = bool(ev.get("willRetry", False))
            self.phase = "retrying" if self.will_retry else "finishing"
            last_asst = _extract_last_assistant_message(ev.get("messages"))
            if last_asst is not None:
                self._update_assistant_metadata(last_asst)
                sr = last_asst.get("stopReason")
                if isinstance(sr, str) and sr:
                    self.stop_reason = sanitize_utf8_text(sr)
                    if self.stop_reason in ("error", "aborted"):
                        err_msg = last_asst.get("errorMessage")
                        if isinstance(err_msg, str) and err_msg.strip():
                            self.error_message = sanitize_utf8_text(err_msg.strip())
                    elif self.stop_reason in ("stop", "toolUse", "length"):
                        self.error_message = None
            txt = extract_final_text(ev.get("messages"))
            if txt:
                self.final_text = txt
                self.last_text_preview = truncate_text(txt, TEXT_PREVIEW_LIMIT)
            label = "agent_end (will_retry)" if self.will_retry else "agent_end"
            self._record_event(elapsed, label)
            return label

        if ev_type == "agent_settled":
            self.is_settled = True
            self.will_retry = False
            self.aborted = bool(ev.get("aborted", False))
            self.phase = "aborted" if self.aborted else "finished"
            label = "agent_settled (aborted)" if self.aborted else "agent_settled"
            self._record_event(elapsed, label)
            return label

        if ev_type == "compaction_start":
            reason = sanitize_utf8_text(str(ev.get("reason") or "auto"))
            self.phase = "compacting"
            label = f"compaction_start ({reason})"
            self._record_event(elapsed, label)
            return label

        if ev_type == "compaction_end":
            aborted = bool(ev.get("aborted"))
            err_msg = ev.get("errorMessage")
            res = ev.get("result")
            if isinstance(res, dict):
                self._accumulate_usage(res.get("usage"))
            status = "aborted" if aborted else ("err" if err_msg else "ok")
            label = f"compaction_end ({status})"
            self._record_event(elapsed, label)
            return label

        if ev_type == "auto_retry_start":
            attempt = safe_int(ev.get("attempt"))
            max_attempts = safe_int(ev.get("maxAttempts"))
            self.phase = "retrying"
            label = f"retry {attempt}/{max_attempts}" if max_attempts > 0 else f"retry {attempt}"
            self._record_event(elapsed, label)
            return label

        if ev_type == "auto_retry_end":
            success = bool(ev.get("success"))
            if not success:
                final_err = ev.get("finalError")
                if isinstance(final_err, str) and final_err.strip():
                    self.error_message = sanitize_utf8_text(final_err.strip())
            label = "retry ok" if success else "retry failed"
            self._record_event(elapsed, label)
            return label

        if ev_type == "thinking_level_changed":
            level = ev.get("level")
            if isinstance(level, str) and level:
                self.thinking_level = sanitize_utf8_text(level)
            return None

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
        return {
            "session_id": self.session_id,
            "model": self.model,
            "provider": self.provider,
            "response_model": self.response_model,
            "thinking_level": self.thinking_level,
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
                "cache_write_tokens": self.cache_write_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.total_tokens,
                "cost_usd": round(self.cost_usd, 6),
            },
            "stop_reason": self.stop_reason,
            "is_settled": self.is_settled,
            "aborted": self.aborted,
            "last_text_preview": self.last_text_preview,
        }
