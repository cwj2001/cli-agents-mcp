"""Unit tests for OpenCode JSONL event parsing and compact telemetry."""

from __future__ import annotations

import json

from cli_agents_mcp.opencode.events import OpencodeTelemetry


def test_opencode_full_lifecycle_strips_reasoning_and_tracks_touched_files() -> None:
    tel = OpencodeTelemetry()
    t0 = 1000.0

    m1 = tel.apply_event(
        {
            "type": "step_start",
            "timestamp": 1000000,
            "sessionID": "ses_abc123",
            "part": {"id": "prt_1", "sessionID": "ses_abc123", "messageID": "msg_1", "type": "step-start"},
        },
        now=t0 + 1,
        started_at=t0,
    )
    assert m1 == "turn 1 started"
    assert tel.session_id == "ses_abc123"
    assert tel.turns == 1

    # Reasoning chunk must never be stored in snapshot
    tel.apply_event(
        {
            "type": "reasoning",
            "timestamp": 1001000,
            "sessionID": "ses_abc123",
            "part": {"id": "prt_r1", "messageID": "msg_1", "type": "reasoning", "text": "SECRET_THOUGHT_BLOB"},
        },
        now=t0 + 2,
        started_at=t0,
    )
    assert tel.thinking_chunks == 1
    assert tel.phase == "thinking"

    # Turn 1 intermediate text (delta + second part in same messageID)
    tel.apply_event(
        {
            "type": "text",
            "timestamp": 1002000,
            "sessionID": "ses_abc123",
            "part": {"id": "prt_t1", "messageID": "msg_1", "type": "text", "text": "Checking "},
        },
        now=t0 + 3,
        started_at=t0,
    )
    tel.apply_event(
        {
            "type": "text",
            "timestamp": 1002100,
            "sessionID": "ses_abc123",
            "part": {"id": "prt_t1", "messageID": "msg_1", "type": "text", "text": "files."},
        },
        now=t0 + 3.1,
        started_at=t0,
    )
    assert tel.final_text == "Checking files."

    # Tool use: read (not mutating), edit (nested v2.5.1 metadata.metadata.files), patch (direct metadata.files), write (input.path)
    tel.apply_event(
        {
            "type": "tool_use",
            "timestamp": 1003000,
            "sessionID": "ses_abc123",
            "part": {
                "partID": "prt_u0",
                "id": "call_0",
                "tool": "read",
                "state": {"status": "completed", "input": {"path": "README.md"}, "time": {"start": 1002500, "end": 1003000}},
            },
        },
        now=t0 + 4,
        started_at=t0,
    )
    tel.apply_event(
        {
            "type": "tool_use",
            "timestamp": 1004000,
            "sessionID": "ses_abc123",
            "part": {
                "partID": "prt_u1",
                "id": "call_1",
                "tool": "edit",
                "state": {
                    "status": "completed",
                    "input": {"path": "src/a.py"},
                    "metadata": {"metadata": {"files": [{"file": "src/a.py", "status": "modified"}]}},
                    "time": {"start": 1003000, "end": 1004000},
                },
            },
        },
        now=t0 + 5,
        started_at=t0,
    )
    tel.apply_event(
        {
            "type": "tool_use",
            "timestamp": 1005000,
            "sessionID": "ses_abc123",
            "part": {
                "partID": "prt_u2",
                "id": "call_2",
                "tool": "patch",
                "state": {
                    "status": "completed",
                    "input": {},
                    "metadata": {"files": [{"file": "src/b.py"}, {"file": "src/c.py"}]},
                    "time": {"start": 1004000, "end": 1005000},
                },
            },
        },
        now=t0 + 6,
        started_at=t0,
    )
    tel.apply_event(
        {
            "type": "tool_use",
            "timestamp": 1006000,
            "sessionID": "ses_abc123",
            "part": {
                "partID": "prt_u3",
                "id": "call_3",
                "tool": "write",
                "state": {
                    "status": "completed",
                    "input": {"filePath": "src/new.py"},
                    "time": {"start": 1005000, "end": 1006000},
                },
            },
        },
        now=t0 + 7,
        started_at=t0,
    )
    # Duplicate call_3 reconciliation must not double-count tool_calls_count
    tel.apply_event(
        {
            "type": "tool_use",
            "timestamp": 1006000,
            "sessionID": "ses_abc123",
            "part": {
                "partID": "prt_u3",
                "id": "call_3",
                "tool": "write",
                "state": {"status": "completed", "input": {"filePath": "src/new.py"}},
            },
        },
        now=t0 + 7,
        started_at=t0,
    )

    # Step finish for turn 1 (tool-calls)
    tel.apply_event(
        {
            "type": "step_finish",
            "timestamp": 1007000,
            "sessionID": "ses_abc123",
            "part": {
                "id": "prt_sf1",
                "messageID": "msg_1",
                "type": "step-finish",
                "reason": "tool-calls",
                "cost": 0.0025,
                "tokens": {"input": 100, "output": 20, "reasoning": 5, "cache": {"read": 50, "write": 10}},
            },
        },
        now=t0 + 8,
        started_at=t0,
    )
    assert tel.phase == "processing_tool_result"

    # Turn 2 final answer replaces msg_1 text
    tel.apply_event(
        {"type": "step_start", "sessionID": "ses_abc123", "part": {"messageID": "msg_2", "type": "step-start"}},
        now=t0 + 9,
        started_at=t0,
    )
    tel.apply_event(
        {
            "type": "text",
            "sessionID": "ses_abc123",
            "part": {"id": "prt_t2a", "messageID": "msg_2", "type": "text", "text": "Part 1"},
        },
        now=t0 + 10,
        started_at=t0,
    )
    tel.apply_event(
        {
            "type": "text",
            "sessionID": "ses_abc123",
            "part": {"id": "prt_t2b", "messageID": "msg_2", "type": "text", "text": "Part 2"},
        },
        now=t0 + 10.5,
        started_at=t0,
    )
    tel.apply_event(
        {
            "type": "step_finish",
            "sessionID": "ses_abc123",
            "part": {
                "messageID": "msg_2",
                "type": "step-finish",
                "reason": "stop",
                "cost": 0.001,
                "tokens": {"input": 50, "output": 30, "reasoning": 0, "cache": {"read": 25, "write": 0}},
            },
        },
        now=t0 + 11,
        started_at=t0,
    )

    assert tel.final_text == "Part 1\nPart 2"
    assert tel.turns == 2
    assert tel.tool_calls_count == 4
    assert tel.touched_files == ["src/a.py", "src/b.py", "src/c.py", "src/new.py"]
    assert tel.phase == "finished"
    assert tel.stop_reason == "stop"

    snap = tel.snapshot(now=t0 + 11)
    assert "SECRET_THOUGHT_BLOB" not in json.dumps(snap)
    assert snap["usage"] == {
        "input_tokens": 150,
        "output_tokens": 50,
        "reasoning_tokens": 5,
        "cache_read_tokens": 75,
        "cache_write_tokens": 10,
        "total_tokens": 290,
        "cost_usd": 0.0035,
    }


def test_opencode_failed_tool_not_touched_and_error_retry_background_events() -> None:
    tel = OpencodeTelemetry()
    t0 = 2000.0

    tel.apply_event(
        {
            "type": "tool_use",
            "sessionID": "ses_err",
            "part": {
                "id": "call_fail",
                "tool": "edit",
                "state": {"status": "error", "input": {"path": "should_not_record.py"}, "error": "permission denied"},
            },
        },
        now=t0 + 1,
        started_at=t0,
    )
    assert tel.touched_files == []

    m_retry = tel.apply_event(
        {"type": "retry", "sessionID": "ses_err", "attempt": 2, "error": {"message": "rate limit"}},
        now=t0 + 2,
        started_at=t0,
    )
    assert m_retry == "retry attempt 2: rate limit"
    assert tel.phase == "retrying"

    m_wait = tel.apply_event(
        {"type": "background_wait", "sessionID": "ses_err", "jobs": [{"id": "j1"}, {"id": "j2"}]},
        now=t0 + 3,
        started_at=t0,
    )
    assert m_wait == "waiting for 2 background jobs"
    assert tel.phase == "waiting"

    m_err = tel.apply_event(
        {"type": "error", "sessionID": "ses_err", "error": {"type": "api", "message": "upstream 502"}},
        now=t0 + 4,
        started_at=t0,
    )
    assert m_err == "error: upstream 502"
    assert tel.phase == "failed"
    assert tel.error_message == "upstream 502"


def test_opencode_nonfinite_usage_and_surrogates_sanitized() -> None:
    tel = OpencodeTelemetry()
    tel.apply_event(
        {
            "type": "text",
            "sessionID": "ses_\ud800ok",
            "part": {"id": "p1", "messageID": "m1", "type": "text", "text": "bad\ud800surr"},
        },
        now=10.0,
        started_at=0.0,
    )
    tel.apply_event(
        {
            "type": "step_finish",
            "part": {
                "reason": "stop",
                "cost": float("inf"),
                "tokens": {
                    "input": float("nan"),
                    "output": float("inf"),
                    "reasoning": -5,
                    "cache": {"read": "bad", "write": None},
                },
            },
        },
        now=11.0,
        started_at=0.0,
    )
    snap = tel.snapshot(now=11.0)
    encoded = json.dumps(snap, allow_nan=False, ensure_ascii=False)
    assert "bad\ufffdsurr" in encoded
    assert snap["session_id"] == "ses_\ufffdok"
    assert snap["last_text_preview"] == "bad\ufffdsurr"
    assert snap["usage"]["total_tokens"] == 0
    assert snap["usage"]["cost_usd"] == 0.0
