"""Unit tests for Antigravity CLI (`agy --output-format stream-json`) telemetry reducer."""

from __future__ import annotations

import json

from cli_agents_mcp.agy.events import AgyTelemetry


def test_agy_full_lifecycle_strips_thinking_and_tracks_touched_files() -> None:
    tel = AgyTelemetry()
    t0 = 1000.0

    m0 = tel.apply_event(
        {
            "event": "init",
            "conversation_id": "conv-1234",
            "init": {"cwd": "/repo", "permission_mode": "request-review", "tools": ["read_file", "edit_file"]},
        },
        now=t0 + 0.1,
        started_at=t0,
    )
    assert m0 == "init"
    assert tel.conversation_id == "conv-1234"
    assert tel.permission_mode == "request-review"

    # Streaming response step 1 (with thinking_delta that must NEVER be retained)
    tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "conversation_id": "conv-1234",
                "step_index": 1,
                "state": "ACTIVE",
                "step_type": "agent_response",
                "thinking_delta": "SECRET_THINKING_BLOB",
                "text_delta": "Let me ",
            },
        },
        now=t0 + 1.0,
        started_at=t0,
    )
    tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "conversation_id": "conv-1234",
                "step_index": 1,
                "state": "DONE",
                "step_type": "agent_response",
                "text_delta": "check.",
                "duration_seconds": 1.2,
                "usage": {"input_tokens": 100, "output_tokens": 10, "thinking_tokens": 5, "cache_read_tokens": 20, "total_tokens": 110},
            },
        },
        now=t0 + 2.0,
        started_at=t0,
    )
    assert tel.final_text == "Let me check."
    assert tel.thinking_chunks == 1

    # Read tool (non-mutating), successful write_to_file, and failed edit_file (not recorded!)
    m_ts = tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": "/repo/a.py"}},
            },
        },
        now=t0 + 2.5,
        started_at=t0,
    )
    assert m_ts == "tool_start read_file: /repo/a.py"
    assert len(tel.active_tools) == 1

    tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "read_file",
                "duration_seconds": 0.2,
                "tool_info": {"name": "read_file", "parameters": {"Path": "/repo/a.py"}},
            },
        },
        now=t0 + 2.7,
        started_at=t0,
    )
    assert len(tel.active_tools) == 0

    tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 3,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "replace_file_content",
                "duration_seconds": 0.3,
                "tool_info": {"name": "replace_file_content", "parameters": {"TargetFile": "/repo/mod.py"}},
            },
        },
        now=t0 + 3.0,
        started_at=t0,
    )
    tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 4,
                "state": "ERROR",
                "step_type": "tool",
                "tool_name": "write_to_file",
                "duration_seconds": 0.1,
                "tool_info": {"name": "write_to_file", "parameters": {"Path": "/repo/denied.py"}},
            },
        },
        now=t0 + 3.1,
        started_at=t0,
    )
    assert tel.touched_files == ["/repo/mod.py"]
    assert tel.tool_calls_count == 3

    # Step 5 final streaming delta + authoritative result
    tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 5,
                "state": "ACTIVE",
                "step_type": "agent_response",
                "text_delta": "Final ",
            },
        },
        now=t0 + 4.0,
        started_at=t0,
    )
    tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 5,
                "state": "DONE",
                "step_type": "agent_response",
                "text_delta": "answer.",
            },
        },
        now=t0 + 4.5,
        started_at=t0,
    )
    assert tel.final_text == "Final answer."

    m_res = tel.apply_event(
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-1234",
                "status": "SUCCESS",
                "response": "Final answer.\n",
                "num_turns": 2,
                "usage": {
                    "input_tokens": 500,
                    "output_tokens": 40,
                    "thinking_tokens": 25,
                    "cache_read_tokens": 300,
                    "total_tokens": 540,
                },
                "finished_reason": "stop",
            },
        },
        now=t0 + 5.0,
        started_at=t0,
    )
    assert m_res == "result (2 turns)"
    assert tel.phase == "finished"
    assert tel.turns == 2
    assert tel.stop_reason == "stop"

    snap = tel.snapshot(now=t0 + 5.0)
    dumped = json.dumps(snap, allow_nan=False)
    assert "SECRET_THINKING_BLOB" not in dumped
    assert snap["usage"] == {
        "input_tokens": 500,
        "output_tokens": 40,
        "thinking_tokens": 25,
        "cache_read_tokens": 300,
        "total_tokens": 540,
    }


def test_agy_error_result_denied_actions_and_sanitization() -> None:
    tel = AgyTelemetry()
    tel.apply_event(
        {
            "event": "result",
            "result": {
                "conversation_id": "conv_\ud800bad",
                "status": "ERROR",
                "response": "",
                "error": "bad\ud800err",
                "num_turns": 1,
                "usage": {
                    "input_tokens": float("inf"),
                    "output_tokens": float("nan"),
                    "thinking_tokens": -3,
                    "cache_read_tokens": "oops",
                    "total_tokens": None,
                },
                "denied_actions": [{"action": "command", "reason": "headless auto-deny"}],
                "finished_reason": "error",
            },
        },
        now=10.0,
        started_at=0.0,
    )
    assert tel.phase == "failed"
    assert tel.result_status == "ERROR"
    assert tel.error_message == "bad\ufffderr"
    snap = tel.snapshot(now=10.0)
    encoded = json.dumps(snap, allow_nan=False, ensure_ascii=False)
    assert "conv_\ufffdbad" in encoded
    assert snap["usage"]["total_tokens"] == 0
    assert snap["denied_actions"] == ["command: headless auto-deny"]


def test_agy_done_tool_with_error_notebook_path_and_denied_display_name() -> None:
    tel = AgyTelemetry()

    # 1. state == "DONE" with non-empty tool_info.error must report error and NOT add touched_files
    m_err = tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "edit_file",
                "duration_seconds": 0.2,
                "tool_info": {
                    "name": "edit_file",
                    "parameters": {"Path": "/repo/failed_edit.py"},
                    "error": "Target not found",
                },
            },
        },
        now=10.0,
        started_at=0.0,
    )
    assert m_err == "tool_end edit_file (error, 0.2s)"
    assert tel.touched_files == []

    # Whitespace-only error is treated as no error
    m_nb_start = tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "notebook_edit",
                "tool_info": {
                    "name": "notebook_edit",
                    "parameters": {"NotebookPath": "/repo/analysis.ipynb"},
                },
            },
        },
        now=11.0,
        started_at=0.0,
    )
    assert m_nb_start == "tool_start notebook_edit: /repo/analysis.ipynb"

    m_nb_done = tel.apply_event(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "notebook_edit",
                "duration_seconds": 0.4,
                "tool_info": {
                    "name": "notebook_edit",
                    "parameters": {"NotebookPath": "/repo/analysis.ipynb"},
                    "error": "   ",
                },
            },
        },
        now=11.4,
        started_at=0.0,
    )
    assert m_nb_done == "tool_end notebook_edit (ok, 0.4s)"
    assert tel.touched_files == ["/repo/analysis.ipynb"]

    # 2. denied_actions preserves both action and display_name (plus optional reason)
    tel.apply_event(
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-den",
                "status": "SUCCESS",
                "response": "Blocked.",
                "num_turns": 1,
                "denied_actions": [
                    {"action": "command", "display_name": "rm -rf /tmp/x"},
                    {
                        "action": "write_file",
                        "display_name": "/repo/secret.txt",
                        "reason": "denied by policy",
                    },
                    {"display_name": "mcp: github/delete_repo"},
                    {"action": "command", "display_name": "command", "reason": "auto-deny"},
                ],
            },
        },
        now=12.0,
        started_at=0.0,
    )
    assert tel.denied_actions == [
        "command: rm -rf /tmp/x",
        "write_file: /repo/secret.txt (denied by policy)",
        "mcp: github/delete_repo",
        "command: auto-deny",
    ]

