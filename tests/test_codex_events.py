"""Unit tests for codex exec --json JSONL event parsing and telemetry reduction."""

from __future__ import annotations

from cli_agents_mcp.codex.events import CodexTelemetry


def test_codex_event_lifecycle_and_file_changes() -> None:
    tel = CodexTelemetry()
    t0 = 100.0

    assert tel.apply_event({"type": "thread.started", "thread_id": "tid-123"}, t0 + 0.1, t0) == "thread_started"
    assert tel.thread_id == "tid-123"
    assert tel.apply_event({"type": "turn.started"}, t0 + 0.2, t0) == "turn 1 started"

    m = tel.apply_event(
        {"type": "item.started", "item": {"id": "r1", "type": "reasoning", "text": "thinking..."}},
        t0 + 0.3,
        t0,
    )
    assert m == "turn 1: thinking"
    assert tel.phase == "thinking"

    m = tel.apply_event(
        {
            "type": "item.started",
            "item": {
                "id": "c1",
                "type": "command_execution",
                "command": "pytest -q tests/",
                "status": "in_progress",
            },
        },
        t0 + 0.5,
        t0,
    )
    assert m == "tool_start bash: pytest -q tests/"
    assert "c1" in tel.active_tools

    m = tel.apply_event(
        {
            "type": "item.completed",
            "item": {
                "id": "c1",
                "type": "command_execution",
                "command": "pytest -q tests/",
                "aggregated_output": "HUGE_RAW_TEST_LOG_IGNORED",
                "exit_code": 0,
                "status": "completed",
            },
        },
        t0 + 1.5,
        t0,
    )
    assert m == "tool_end bash (exit=0, 1.0s)"
    assert not tel.active_tools

    m = tel.apply_event(
        {
            "type": "item.completed",
            "item": {
                "id": "fc1",
                "type": "file_change",
                "changes": [{"path": "src/main.py", "kind": "update"}],
                "status": "completed",
            },
        },
        t0 + 2.0,
        t0,
    )
    assert m == "file_change: src/main.py"
    assert tel.touched_files == ["src/main.py"]

    tel.apply_event(
        {
            "type": "item.completed",
            "item": {"id": "msg1", "type": "agent_message", "text": "All tests pass."},
        },
        t0 + 2.5,
        t0,
    )
    assert tel.final_text == "All tests pass."

    tel.apply_event(
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 2000,
                "cached_input_tokens": 1000,
                "cache_write_input_tokens": 0,
                "output_tokens": 80,
                "reasoning_output_tokens": 30,
            },
        },
        t0 + 3.0,
        t0,
    )
    snap = tel.snapshot(t0 + 3.0)
    assert "HUGE_RAW_TEST_LOG_IGNORED" not in str(snap)
    assert snap["usage"]["input_tokens"] == 2000
    assert snap["usage"]["cached_input_tokens"] == 1000
    assert snap["usage"]["total_tokens"] == 2080
    assert snap["turn_completed"] is True


def test_codex_turn_failed_and_bad_usage() -> None:
    tel = CodexTelemetry()
    tel.apply_event({"type": "turn.completed", "usage": {"input_tokens": "bad", "output_tokens": None}}, 1.0, 0.0)
    assert tel.input_tokens == 0
    assert tel.apply_event({"type": "turn.failed", "error": {"message": "rate limited"}}, 2.0, 0.0) == "turn_failed"
    assert tel.error_message == "rate limited"
    assert tel.phase == "failed"


def test_codex_failed_or_started_file_change_not_recorded_as_touched() -> None:
    tel = CodexTelemetry()
    # item.started file_change must NOT prematurely record touched_files
    tel.apply_event(
        {
            "type": "item.started",
            "item": {
                "id": "fc-fail",
                "type": "file_change",
                "changes": [{"path": "src/failed.py", "kind": "update"}],
                "status": "in_progress",
            },
        },
        1.0,
        0.0,
    )
    assert tel.touched_files == []

    # item.completed with failed/declined/cancelled/error status must NOT record
    for i, bad_status in enumerate(("failed", "error", "cancelled", "declined")):
        tel.apply_event(
            {
                "type": "item.completed",
                "item": {
                    "id": f"fc-{bad_status}",
                    "type": "file_change",
                    "changes": [{"path": f"src/{bad_status}.py", "kind": "update"}],
                    "status": bad_status,
                },
            },
            2.0 + i,
            0.0,
        )
    assert tel.touched_files == []

    # item.completed with completed status records cleanly
    tel.apply_event(
        {
            "type": "item.completed",
            "item": {
                "id": "fc-ok",
                "type": "file_change",
                "changes": [{"path": "src/ok.py", "kind": "update"}],
                "status": "completed",
            },
        },
        10.0,
        0.0,
    )
    assert tel.touched_files == ["src/ok.py"]


def test_codex_infinity_usage_and_surrogate_telemetry_sanitized() -> None:
    import json

    tel = CodexTelemetry()
    tel.apply_event({"type": "thread.started", "thread_id": "tid-\ud800"}, 0.1, 0.0)
    tel.apply_event(
        {
            "type": "item.completed",
            "item": {
                "id": "fc1",
                "type": "file_change",
                "changes": [{"path": "a\ud800b.py", "kind": "update"}],
                "status": "completed",
            },
        },
        1.0,
        0.0,
    )
    tel.apply_event(
        {"type": "turn.failed", "error": {"message": "err \ud800 boom"}},
        2.0,
        0.0,
    )
    tel.apply_event(
        {"type": "turn.completed", "usage": {"input_tokens": 1e309, "output_tokens": float("nan")}},
        3.0,
        0.0,
    )
    snap = tel.snapshot(3.0)
    assert snap["thread_id"] == "tid-\ufffd"
    assert snap["touched_files"] == ["a\ufffdb.py"]
    assert snap["usage"]["input_tokens"] == 0
    assert snap["usage"]["output_tokens"] == 0
    assert tel.error_message == "err \ufffd boom"
    json.dumps(snap, ensure_ascii=False).encode("utf-8")
