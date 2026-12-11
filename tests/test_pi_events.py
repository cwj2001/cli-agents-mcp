"""Unit tests for pi JSONL event parsing and compact telemetry reduction."""

from __future__ import annotations

import json

from cli_agents_mcp.pi.events import (
    PiTelemetry,
    extract_final_text,
    extract_text_from_content,
    summarize_tool_args,
)


def test_full_pi_event_lifecycle_and_strips_thinking_blobs() -> None:
    tel = PiTelemetry()
    t0 = 1000.0

    events = [
        {"type": "session", "version": 3, "id": "019a-pi-sess", "timestamp": "2026-12-11T00:00:00Z", "cwd": "/tmp"},
        {"type": "agent_start"},
        {"type": "turn_start"},
        {
            "type": "message_start",
            "message": {
                "role": "assistant",
                "model": "gpt-6.2-sol",
                "provider": "openai-codex",
                "responseModel": "gpt-6.2-sol-2026",
                "thinkingLevel": "high",
                "content": [],
                "stopReason": "pending",
            },
        },
        {"type": "message_update", "assistantMessageEvent": {"type": "thinking_start", "contentIndex": 0}},
        {
            "type": "message_update",
            "assistantMessageEvent": {
                "type": "thinking_delta",
                "contentIndex": 0,
                "delta": "secret reasoning",
            },
        },
        {"type": "message_update", "assistantMessageEvent": {"type": "toolcall_start", "contentIndex": 1, "id": "c1", "toolName": "edit"}},
        {
            "type": "tool_execution_start",
            "toolCallId": "c1",
            "toolName": "edit",
            "args": {"path": "src/app.py", "edits": [{"oldText": "a", "newText": "b"}]},
        },
        {"type": "tool_execution_update", "toolCallId": "c1", "toolName": "edit", "partialResult": {}},
        {
            "type": "tool_execution_end",
            "toolCallId": "c1",
            "toolName": "edit",
            "result": {"content": [{"type": "text", "text": "ok"}], "details": {}},
            "isError": False,
            "durationMs": 420,
        },
        {
            "type": "tool_execution_start",
            "toolCallId": "c2",
            "toolName": "write",
            "args": {"path": "src/new.py", "content": "x = 1\n"},
        },
        {
            "type": "tool_execution_end",
            "toolCallId": "c2",
            "toolName": "write",
            "result": {"content": [{"type": "text", "text": "wrote"}]},
            "isError": False,
            "durationMs": 150,
        },
        {
            "type": "tool_execution_start",
            "toolCallId": "c3",
            "toolName": "read",
            "args": {"path": "README.md"},
        },
        {
            "type": "tool_execution_end",
            "toolCallId": "c3",
            "toolName": "read",
            "result": {"content": [{"type": "text", "text": "docs"}]},
            "isError": False,
        },
        {"type": "message_update", "assistantMessageEvent": {"type": "text_start", "contentIndex": 0}},
        {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "contentIndex": 0, "delta": "All done."}},
        {"type": "message_update", "assistantMessageEvent": {"type": "text_end", "contentIndex": 0, "content": "All done."}},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "model": "gpt-6.2-sol",
                "provider": "openai-codex",
                "stopReason": "stop",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "opaque chain",
                        "thinkingSignature": "ENCRYPTED_SIG_BLOB_12345",
                    },
                    {"type": "text", "text": "All done.", "textSignature": "OPAQUE_TXT_SIG"},
                ],
                "usage": {
                    "input": 1000,
                    "output": 250,
                    "cacheRead": 500,
                    "cacheWrite": 100,
                    "reasoning": 120,
                    "totalTokens": 1850,
                    "cost": {"total": 0.012345},
                },
            },
        },
        {"type": "turn_end", "message": {"role": "assistant"}, "toolResults": []},
        {
            "type": "agent_end",
            "willRetry": False,
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "stopReason": "stop",
                    "content": [
                        {"type": "thinking", "thinking": "hidden", "thinkingSignature": "SIG"},
                        {"type": "text", "text": "All done."},
                    ],
                },
            ],
        },
        {"type": "agent_settled", "aborted": False},
    ]

    milestones = [tel.apply_event(ev, now=t0 + i, started_at=t0) for i, ev in enumerate(events)]
    snap = tel.snapshot(now=t0 + 25)
    serialized = json.dumps(snap)

    assert "ENCRYPTED_SIG_BLOB_12345" not in serialized
    assert "OPAQUE_TXT_SIG" not in serialized
    assert "secret reasoning" not in serialized
    assert snap["session_id"] == "019a-pi-sess"
    assert snap["model"] == "gpt-6.2-sol"
    assert snap["provider"] == "openai-codex"
    assert snap["response_model"] == "gpt-6.2-sol-2026"
    assert snap["thinking_level"] == "high"
    assert snap["phase"] == "finished"
    assert snap["turns"] == 1
    assert snap["tool_calls_count"] == 3
    assert snap["touched_files"] == ["src/app.py", "src/new.py"]
    assert snap["active_tools"] == []
    assert snap["usage"] == {
        "input_tokens": 1000,
        "output_tokens": 250,
        "cache_read_tokens": 500,
        "cache_write_tokens": 100,
        "reasoning_tokens": 120,
        "total_tokens": 1850,
        "cost_usd": 0.012345,
    }
    assert snap["stop_reason"] == "stop"
    assert snap["is_settled"] is True
    assert snap["aborted"] is False
    assert tel.final_text == "All done."
    assert any(m == "tool_end edit (ok, 0.4s)" for m in milestones)
    assert any(m == "agent_settled" for m in milestones)


def test_failed_edit_not_recorded_and_missing_start_counted() -> None:
    tel = PiTelemetry()
    t0 = 100.0
    tel.apply_event(
        {"type": "tool_execution_start", "toolCallId": "c1", "toolName": "edit", "args": {"path": "bad.py"}},
        now=t0,
        started_at=t0,
    )
    tel.apply_event(
        {"type": "tool_execution_end", "toolCallId": "c1", "toolName": "edit", "isError": True},
        now=t0 + 1,
        started_at=t0,
    )
    # tool_execution_end without prior start still counts as a tool call
    tel.apply_event(
        {"type": "tool_execution_end", "toolCallId": "c-orphan", "toolName": "bash", "isError": False},
        now=t0 + 2,
        started_at=t0,
    )
    assert tel.touched_files == []
    assert tel.tool_calls_count == 2


def test_retry_recovery_clears_transient_error_and_failed_retry_preserves_error() -> None:
    tel = PiTelemetry()
    t0 = 50.0
    tel.apply_event(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "error",
                "errorMessage": "529 overloaded",
                "content": [],
            },
        },
        now=t0 + 1,
        started_at=t0,
    )
    m_ae = tel.apply_event({"type": "agent_end", "willRetry": True, "messages": []}, now=t0 + 2, started_at=t0)
    m_rs = tel.apply_event(
        {"type": "auto_retry_start", "attempt": 1, "maxAttempts": 3, "delayMs": 2000, "errorMessage": "529 overloaded"},
        now=t0 + 3,
        started_at=t0,
    )
    assert m_ae == "agent_end (will_retry)"
    assert m_rs == "retry 1/3"
    assert tel.phase == "retrying"
    assert tel.error_message == "529 overloaded"

    m_re = tel.apply_event({"type": "auto_retry_end", "success": True, "attempt": 2}, now=t0 + 5, started_at=t0)
    assert m_re == "retry ok"
    tel.apply_event(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "stop",
                "content": [{"type": "text", "text": "Recovered!"}],
            },
        },
        now=t0 + 6,
        started_at=t0,
    )
    tel.apply_event({"type": "agent_settled", "aborted": False}, now=t0 + 7, started_at=t0)
    assert tel.stop_reason == "stop"
    assert tel.error_message is None
    assert tel.final_text == "Recovered!"
    assert tel.is_settled is True

    # Failed retry retains finalError
    tel2 = PiTelemetry()
    tel2.apply_event(
        {"type": "auto_retry_end", "success": False, "attempt": 3, "finalError": "quota exhausted"},
        now=t0 + 1,
        started_at=t0,
    )
    tel2.apply_event({"type": "agent_settled", "aborted": True}, now=t0 + 2, started_at=t0)
    assert tel2.error_message == "quota exhausted"
    assert tel2.aborted is True
    assert tel2.phase == "aborted"


def test_compaction_thinking_level_changed_and_malformed_usage() -> None:
    tel = PiTelemetry()
    t0 = 10.0
    m1 = tel.apply_event({"type": "compaction_start", "reason": "overflow"}, now=t0 + 1, started_at=t0)
    assert m1 == "compaction_start (overflow)"
    assert tel.phase == "compacting"

    m2 = tel.apply_event(
        {
            "type": "compaction_end",
            "reason": "overflow",
            "aborted": False,
            "result": {
                "summary": "sum",
                "usage": {
                    "input": 200,
                    "output": 50,
                    "totalTokens": 250,
                    "cost": {"total": 0.001},
                },
            },
        },
        now=t0 + 2,
        started_at=t0,
    )
    assert m2 == "compaction_end (ok)"
    tel.apply_event({"type": "thinking_level_changed", "level": "xhigh"}, now=t0 + 3, started_at=t0)
    assert tel.thinking_level == "xhigh"

    # Non-finite / malformed usage + lone surrogates must never crash or corrupt JSON
    tel.apply_event(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "model": "m-\ud800",
                "stopReason": "stop",
                "content": [{"type": "text", "text": "ok-\udcff"}],
                "usage": {
                    "input": float("inf"),
                    "output": True,
                    "cacheRead": "not-a-number",
                    "totalTokens": None,
                    "cost": {"total": float("nan")},
                },
            },
        },
        now=t0 + 4,
        started_at=t0,
    )
    snap = tel.snapshot(now=t0 + 5)
    assert snap["usage"]["input_tokens"] == 200
    assert snap["usage"]["output_tokens"] == 50
    assert snap["usage"]["cost_usd"] == 0.001
    assert "\ud800" not in (snap["model"] or "")
    assert "\udcff" not in tel.final_text
    json.dumps(snap).encode("utf-8")


def test_helpers_summarize_and_extract() -> None:
    assert summarize_tool_args("bash", {"command": "git status  &&  ls"}) == "git status && ls"
    assert summarize_tool_args("powershell", {"cmd": "Get-ChildItem"}) == "Get-ChildItem"
    assert summarize_tool_args("grep", {"pattern": "TODO"}) == "TODO"
    assert summarize_tool_args("read", {"paths": ["a.py", "b.py"]}) == "a.py, b.py"
    assert summarize_tool_args("custom", {"foo": "bar"}) == "foo=bar"
    assert summarize_tool_args("custom", None) == ""
    assert extract_text_from_content("  hello  ") == "hello"
    assert extract_final_text([{"role": "assistant", "content": [{"type": "text", "text": "one"}]}, {"role": "user", "content": "x"}]) == "one"
