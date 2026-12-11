"""Pure JSONL event parser and compact telemetry reducer for `agy --output-format stream-json`."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..runtime import safe_float, safe_int, sanitize_utf8_text, truncate_text

RECENT_EVENTS_LIMIT = 12
TEXT_PREVIEW_LIMIT = 240
TOOL_SUMMARY_LIMIT = 120
FILE_MUTATING_TOOLS = frozenset(
    {
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
        "edit_file",
        "write_file",
        "sed_file",
        "notebook_edit",
    }
)


def summarize_agy_tool(tool_name: str, params: dict[str, Any]) -> str:
    """Return a short sanitized summary of an `agy` tool call's parameters."""
    if not params:
        return ""
    name = tool_name.lower()
    if name in ("run_command", "bash", "shell"):
        cmd = params.get("CommandLine") or params.get("command")
        if isinstance(cmd, str) and cmd.strip():
            return truncate_text(sanitize_utf8_text(cmd.strip().splitlines()[0]), TOOL_SUMMARY_LIMIT)
    for key in (
        "Path",
        "TargetFile",
        "FilePath",
        "NotebookPath",
        "path",
        "file_path",
        "notebook_path",
        "AbsolutePath",
        "SearchPath",
        "Query",
        "query",
        "Url",
        "url",
        "Pattern",
        "pattern",
    ):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            return truncate_text(sanitize_utf8_text(val.strip()), TOOL_SUMMARY_LIMIT)
    for val in params.values():
        if isinstance(val, str) and val.strip():
            return truncate_text(sanitize_utf8_text(val.strip()), 100)
    return ""


def extract_touched_files_from_agy_tool(tool_name: str, params: dict[str, Any]) -> list[str]:
    """Extract mutated file paths from a completed `agy` file-mutating tool call."""
    if tool_name.lower() not in FILE_MUTATING_TOOLS or not params:
        return []
    found: list[str] = []
    for key in (
        "TargetFile",
        "Path",
        "FilePath",
        "NotebookPath",
        "path",
        "file_path",
        "notebook_path",
        "AbsolutePath",
    ):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            clean = sanitize_utf8_text(val.strip())
            if clean not in found:
                found.append(clean)
            break
    return found


@dataclass
class ActiveTool:
    call_id: str
    tool_name: str
    summary: str
    started_at: float


@dataclass
class AgyTelemetry:
    """Compact live progress & usage state derived from `agy --output-format stream-json` events."""

    conversation_id: str | None = None
    permission_mode: str | None = None
    phase: str = "starting"
    turns: int = 0
    tool_calls_count: int = 0
    event_count: int = 0
    thinking_chunks: int = 0
    text_chunks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cache_read_tokens: int = 0
    total_tokens: int = 0
    result_status: str | None = None
    stop_reason: str | None = None
    error_message: str | None = None
    final_text: str = ""
    last_text_preview: str = ""
    denied_actions: list[str] = field(default_factory=list)
    touched_files: list[str] = field(default_factory=list)
    active_tools: dict[str, ActiveTool] = field(default_factory=dict)
    recent_events: deque[str] = field(default_factory=lambda: deque(maxlen=RECENT_EVENTS_LIMIT))
    _seen_tool_steps: set[str] = field(default_factory=set, repr=False)
    _last_response_step_index: int | None = field(default=None, repr=False)
    _has_authoritative_result: bool = field(default=False, repr=False)

    def _record_event(self, elapsed_sec: float, label: str) -> None:
        self.recent_events.append(f"[{elapsed_sec:.0f}s] {label}")

    def _record_touched(self, path: str) -> None:
        clean = sanitize_utf8_text(path)
        if clean and clean not in self.touched_files:
            self.touched_files.append(clean)

    def _apply_usage(self, usage: dict[str, Any], *, authoritative: bool) -> None:
        in_tok = max(0, safe_int(usage.get("input_tokens")))
        out_tok = max(0, safe_int(usage.get("output_tokens")))
        think_tok = max(0, safe_int(usage.get("thinking_tokens")))
        cache_tok = max(0, safe_int(usage.get("cache_read_tokens")))
        tot_tok = max(0, safe_int(usage.get("total_tokens")))
        if tot_tok == 0:
            tot_tok = in_tok + out_tok
        if authoritative:
            self.input_tokens = in_tok
            self.output_tokens = out_tok
            self.thinking_tokens = think_tok
            self.cache_read_tokens = cache_tok
            self.total_tokens = tot_tok
        else:
            self.input_tokens += in_tok
            self.output_tokens += out_tok
            self.thinking_tokens += think_tok
            self.cache_read_tokens += cache_tok
            self.total_tokens += tot_tok

    def apply_event(self, ev: dict[str, Any], *, now: float, started_at: float) -> str | None:
        """Process one decoded `agy` stream-json event. Returns a milestone label when noteworthy."""
        self.event_count += 1
        elapsed = max(0.0, now - started_at)
        ev_name = ev.get("event")

        raw_cid = ev.get("conversation_id")
        if isinstance(raw_cid, str) and raw_cid.strip():
            self.conversation_id = sanitize_utf8_text(raw_cid.strip())

        if ev_name == "init":
            init_obj = ev.get("init") if isinstance(ev.get("init"), dict) else {}
            pm = init_obj.get("permission_mode")
            if isinstance(pm, str) and pm.strip():
                self.permission_mode = sanitize_utf8_text(pm.strip())
            self.phase = "init"
            self._record_event(elapsed, "init")
            return "init"

        if ev_name == "step_update":
            su = ev.get("step_update")
            if not isinstance(su, dict):
                return None
            su_cid = su.get("conversation_id")
            if isinstance(su_cid, str) and su_cid.strip():
                self.conversation_id = sanitize_utf8_text(su_cid.strip())
            step_idx_raw = su.get("step_index")
            step_idx = (
                step_idx_raw
                if isinstance(step_idx_raw, int) and not isinstance(step_idx_raw, bool)
                else -1
            )
            state = sanitize_utf8_text(str(su.get("state") or "")).upper()
            step_type = sanitize_utf8_text(str(su.get("step_type") or "")).lower()

            if step_type == "agent_response":
                # Never store raw thinking blobs in memory or telemetry snapshots
                if su.get("thinking_delta") or su.get("thinking"):
                    self.thinking_chunks += 1
                    self.phase = "thinking"

                delta = su.get("text_delta")
                if isinstance(delta, str) and delta:
                    clean = sanitize_utf8_text(delta)
                    if step_idx >= 0 and step_idx == self._last_response_step_index:
                        self.final_text += clean
                    else:
                        self.final_text = clean
                        self._last_response_step_index = step_idx if step_idx >= 0 else None
                    self.text_chunks += 1
                    self.phase = "generating"
                    self.last_text_preview = truncate_text(self.final_text.strip(), TEXT_PREVIEW_LIMIT)

                if state == "DONE":
                    if not self._has_authoritative_result:
                        self.turns += 1
                        usage = su.get("usage")
                        if isinstance(usage, dict):
                            self._apply_usage(usage, authoritative=False)
                    self.phase = "turn_done"
                    msg = f"turn {self.turns} finished"
                    self._record_event(elapsed, msg)
                    return msg
                return None

            if step_type == "tool":
                tinfo = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                tool_name = sanitize_utf8_text(
                    str(su.get("tool_name") or tinfo.get("name") or "tool")
                )
                params = tinfo.get("parameters") if isinstance(tinfo.get("parameters"), dict) else {}
                call_key = f"step-{step_idx}" if step_idx >= 0 else f"tool-{self.event_count}"
                summary = summarize_agy_tool(tool_name, params)

                if state == "ACTIVE":
                    if call_key not in self._seen_tool_steps:
                        if len(self._seen_tool_steps) < 10_000:
                            self._seen_tool_steps.add(call_key)
                        self.tool_calls_count += 1
                    self.active_tools[call_key] = ActiveTool(
                        call_id=call_key,
                        tool_name=tool_name,
                        summary=summary,
                        started_at=now,
                    )
                    self.phase = f"tool:{tool_name}"
                    label = f"tool_start {tool_name}" + (f": {summary}" if summary else "")
                    self._record_event(elapsed, label)
                    return label

                if state in ("DONE", "ERROR", "FAILED", "CANCELLED"):
                    active = self.active_tools.pop(call_key, None)
                    if call_key not in self._seen_tool_steps:
                        if len(self._seen_tool_steps) < 10_000:
                            self._seen_tool_steps.add(call_key)
                        self.tool_calls_count += 1
                    dur = max(0.0, safe_float(su.get("duration_seconds")))
                    if dur == 0.0 and active is not None:
                        dur = max(0.0, now - active.started_at)
                    tool_err = tinfo.get("error")
                    has_tool_error = (
                        state != "DONE"
                        or (isinstance(tool_err, str) and bool(tool_err.strip()))
                        or (not isinstance(tool_err, str) and bool(tool_err))
                    )
                    if not has_tool_error:
                        for p in extract_touched_files_from_agy_tool(tool_name, params):
                            self._record_touched(p)
                    self.phase = "processing_tool_result" if not self.active_tools else self.phase
                    status_label = (
                        ("error" if state == "DONE" else state.lower())
                        if has_tool_error
                        else "ok"
                    )
                    label = f"tool_end {tool_name} ({status_label}, {dur:.1f}s)"
                    self._record_event(elapsed, label)
                    return label
                return None

            return None

        if ev_name == "result":
            res = ev.get("result")
            if not isinstance(res, dict):
                return None
            res_cid = res.get("conversation_id")
            if isinstance(res_cid, str) and res_cid.strip():
                self.conversation_id = sanitize_utf8_text(res_cid.strip())

            self._has_authoritative_result = True
            self.active_tools.clear()

            status = sanitize_utf8_text(str(res.get("status") or "")).upper()
            if status:
                self.result_status = status

            num_turns = max(0, safe_int(res.get("num_turns")))
            if num_turns > 0:
                self.turns = num_turns

            usage = res.get("usage")
            if isinstance(usage, dict):
                self._apply_usage(usage, authoritative=True)

            finished_reason = res.get("finished_reason")
            if isinstance(finished_reason, str) and finished_reason.strip():
                self.stop_reason = sanitize_utf8_text(finished_reason.strip())

            denied = res.get("denied_actions")
            if isinstance(denied, list):
                parsed_denied: list[str] = []
                for item in denied[:10]:
                    if isinstance(item, dict):
                        act = str(
                            item.get("action") or item.get("tool") or item.get("permission") or ""
                        ).strip()
                        disp = str(item.get("display_name") or "").strip()
                        reason = str(item.get("reason") or item.get("message") or "").strip()
                        parts: list[str] = []
                        if act:
                            parts.append(act)
                        if disp and disp != act:
                            parts.append(disp)
                        if reason and reason not in parts:
                            parts.append(reason)
                        if parts:
                            head = f"{parts[0]}: {parts[1]}" if len(parts) >= 2 else parts[0]
                            raw_piece = f"{head} ({parts[2]})" if len(parts) >= 3 else head
                        else:
                            raw_piece = str(item)
                        piece = sanitize_utf8_text(raw_piece)
                    else:
                        piece = sanitize_utf8_text(str(item))
                    if piece:
                        parsed_denied.append(truncate_text(piece, 120))
                self.denied_actions = parsed_denied

            resp_text = res.get("response")
            if isinstance(resp_text, str) and resp_text:
                self.final_text = sanitize_utf8_text(resp_text)
                self.last_text_preview = truncate_text(self.final_text.strip(), TEXT_PREVIEW_LIMIT)

            err = res.get("error")
            err_str = sanitize_utf8_text(str(err)).strip() if isinstance(err, str) and err.strip() else ""
            if err_str or (status and status != "SUCCESS"):
                self.error_message = err_str or f"agy finished with status={status}"
                self.phase = "failed"
                label = f"error: {truncate_text(self.error_message, 80)}"
                self._record_event(elapsed, label)
                return label

            self.phase = "finished"
            label = f"result ({self.turns} turns)"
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
        snap: dict[str, Any] = {
            "conversation_id": self.conversation_id,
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
                "thinking_tokens": self.thinking_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "total_tokens": self.total_tokens,
            },
            "result_status": self.result_status,
            "stop_reason": self.stop_reason,
            "last_text_preview": self.last_text_preview,
        }
        if self.denied_actions:
            snap["denied_actions"] = list(self.denied_actions)
        return snap
