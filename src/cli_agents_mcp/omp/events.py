"""Pure JSONL event parser and compact telemetry reducer for `omp -p --mode=json`."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..runtime import safe_float, safe_int, sanitize_utf8_text, truncate_text

RECENT_EVENT_LIMIT = 12
TEXT_PREVIEW_LIMIT = 240
TOOL_ARG_SUMMARY_LIMIT = 120

FILE_MUTATING_TOOLS = {"edit", "write", "ast_edit"}


def summarize_tool_args(tool_name: str, args: Any) -> str:
    """Return a single-line compact summary of a tool call's arguments."""
    if not isinstance(args, dict) or not args:
        return ""
    if tool_name in ("bash", "sh", "zsh"):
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


def _collect_paths_from_details(details: Any) -> tuple[bool, list[str]]:
    if not isinstance(details, dict):
        return False, []
    if details.get("applied") is False or details.get("action") == "discard":
        return True, []
    found: list[str] = []
    saw_list = False
    for key in ("changedFiles", "files", "fileChanges", "paths", "perFileResults"):
        vals = details.get(key)
        if isinstance(vals, list):
            saw_list = True
            for v in vals:
                if isinstance(v, str):
                    p = v
                elif isinstance(v, dict):
                    if v.get("applied") is False or v.get("success") is False or v.get("error"):
                        continue
                    p = v.get("path") or v.get("file") or v.get("filePath")
                else:
                    p = None
                if isinstance(p, str) and p and p not in found:
                    found.append(p)
        elif isinstance(vals, str) and vals:
            saw_list = True
            if vals not in found:
                found.append(vals)
    for key in ("path", "file", "filePath"):
        v = details.get(key)
        if isinstance(v, str) and v:
            saw_list = True
            if v not in found:
                found.append(v)
    return saw_list, found


def _extract_paths_from_resolve_details(details: Any) -> tuple[bool, list[str]]:
    """Extract applied file paths from a `resolve` details payload (direct or bash-dispatched)."""
    if not isinstance(details, dict):
        return True, []
    if details.get("applied") is False or details.get("action") == "discard":
        return True, []
    action = details.get("action")
    if action is not None and action != "apply":
        return True, []
    if action is None and details.get("applied") is not True:
        return True, []
    found: list[str] = []
    nested = details.get("sourceResultDetails")
    if isinstance(nested, dict):
        _, n_paths = _collect_paths_from_details(nested)
        for p in n_paths:
            if p not in found:
                found.append(p)
    _, top_paths = _collect_paths_from_details(details)
    for p in top_paths:
        if p not in found:
            found.append(p)
    return True, found


def _extract_paths_from_bash_tool_commands(result: Any) -> list[str]:
    """Extract mutated file paths from OMP bash-dispatched toolCommands (e.g. `resolve` / `ast_edit`)."""
    if not isinstance(result, dict):
        return []
    details = result.get("details")
    if not isinstance(details, dict):
        return []
    tool_commands = details.get("toolCommands")
    if not isinstance(tool_commands, list):
        return []
    found: list[str] = []
    for cmd in tool_commands:
        if not isinstance(cmd, dict):
            continue
        if cmd.get("mode") != "execute" or cmd.get("exitCode") != 0:
            continue
        cmd_tool = cmd.get("tool")
        inner = cmd.get("inner")
        if cmd_tool == "resolve":
            _, paths = _extract_paths_from_resolve_details(inner)
        elif cmd_tool in FILE_MUTATING_TOOLS:
            authoritative, result_paths = _collect_paths_from_details(inner)
            paths = result_paths if authoritative else _extract_mutated_paths(cmd.get("args"))
        else:
            continue
        for p in paths:
            if p not in found:
                found.append(p)
    return found


def _extract_paths_from_result(result: Any, *, is_resolve: bool = False) -> tuple[bool, list[str]]:
    """Extract authoritative changed file paths from structured tool results (ast_edit / resolve).

    Returns (authoritative, paths). When details.applied is False, action is discard, or an
    explicit list key like changedFiles/files/paths is present (even if empty), authoritative=True
    prevents falling back to input glob arguments.
    """
    if not isinstance(result, dict):
        return False, []
    details = result.get("details")
    if not isinstance(details, dict):
        return False, []
    if details.get("applied") is False or details.get("action") == "discard":
        return True, []

    if is_resolve:
        return _extract_paths_from_resolve_details(details)

    return _collect_paths_from_details(details)


def extract_text_from_content(content: Any) -> str:
    """Extract plain assistant text from an omp message content array, skipping thinking blobs."""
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
    """Only the last assistant message can supply the final response."""
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return extract_text_from_content(msg.get("content"))
    return ""


@dataclass
class ActiveTool:
    tool_call_id: str
    tool_name: str
    summary: str
    started_at: float
    last_update_at: float
    mutated_paths: list[str] = field(default_factory=list)


@dataclass
class OmpTelemetry:
    session_id: str | None = None
    model: str | None = None
    provider: str | None = None
    phase: str = "starting"
    turns: int = 0
    tool_calls_count: int = 0
    event_count: int = 0
    thinking_chunks: int = 0
    text_chunks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    stop_reason: str | None = None
    is_terminal: bool = False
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

        if ev_type == "session":
            sid = ev.get("id")
            if isinstance(sid, str) and sid:
                self.session_id = sanitize_utf8_text(sid)
            return None

        if ev_type in ("agent_start", "turn_start"):
            self.is_terminal = False
            self.final_text = ""
            self.last_text_preview = ""
            self.stop_reason = None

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
                if message.get("model"):
                    self.model = sanitize_utf8_text(str(message["model"]))
                if message.get("provider"):
                    self.provider = sanitize_utf8_text(str(message["provider"]))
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
            dur = (now - active.started_at) if active else 0.0
            is_error = bool(ev.get("isError"))
            if tool_name == "bash":
                # Each inner toolCommand carries its own exitCode/mode, so successful inner
                # dispatches (e.g. `resolve` apply) still count even if a later shell command failed.
                for p in _extract_paths_from_bash_tool_commands(ev.get("result")):
                    self._add_touched(p)
            elif not is_error:
                if tool_name in FILE_MUTATING_TOOLS:
                    authoritative, result_paths = _extract_paths_from_result(ev.get("result"))
                    paths_to_add = result_paths if authoritative else (active.mutated_paths if active else [])
                    for p in paths_to_add:
                        self._add_touched(p)
                elif tool_name == "resolve":
                    _, result_paths = _extract_paths_from_result(ev.get("result"), is_resolve=True)
                    for p in result_paths:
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
                if message.get("model"):
                    self.model = sanitize_utf8_text(str(message["model"]))
                if message.get("provider"):
                    self.provider = sanitize_utf8_text(str(message["provider"]))
                if message.get("stopReason"):
                    self.stop_reason = sanitize_utf8_text(str(message["stopReason"]))
                usage = message.get("usage")
                if isinstance(usage, dict):
                    self.input_tokens += safe_int(usage.get("input"))
                    self.output_tokens += safe_int(usage.get("output"))
                    self.cache_read_tokens += safe_int(usage.get("cacheRead"))
                    self.total_tokens += safe_int(usage.get("totalTokens"))
                    cost = usage.get("cost")
                    if isinstance(cost, dict):
                        self.cost_usd += safe_float(cost.get("total"))
                self.final_text = extract_text_from_content(message.get("content"))
                self.last_text_preview = truncate_text(self.final_text, TEXT_PREVIEW_LIMIT)
            return None

        if ev_type == "turn_end":
            self.phase = "turn_end"
            return None

        if ev_type == "agent_end":
            self.is_terminal = bool(ev.get("isTerminal", True))
            self.phase = "finished" if self.is_terminal else "waiting_async"
            messages = ev.get("messages")
            if isinstance(messages, list):
                for message in reversed(messages):
                    if isinstance(message, dict) and message.get("role") == "assistant":
                        if message.get("stopReason"):
                            self.stop_reason = sanitize_utf8_text(str(message["stopReason"]))
                        self.final_text = extract_text_from_content(message.get("content"))
                        self.last_text_preview = truncate_text(self.final_text, TEXT_PREVIEW_LIMIT)
                        break
            label = "agent_end" if self.is_terminal else "agent_end (waiting_async)"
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
        return {
            "session_id": self.session_id,
            "model": self.model,
            "provider": self.provider,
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
                "total_tokens": self.total_tokens,
                "cost_usd": round(self.cost_usd, 6),
            },
            "stop_reason": self.stop_reason,
            "is_terminal": self.is_terminal,
            "last_text_preview": self.last_text_preview,
        }
