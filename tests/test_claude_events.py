"""Unit tests for Claude Code stream-json event parsing and compact telemetry reduction."""

from __future__ import annotations

import json

from cli_agents_mcp.claude.events import (
    ClaudeTelemetry,
    extract_text_from_content,
    summarize_tool_args,
)


def test_full_claude_event_lifecycle_strips_thinking_and_tracks_files() -> None:
    tel = ClaudeTelemetry()
    t0 = 1000.0

    events = [
        {"type": "system", "subtype": "hook_started", "session_id": "ses-claude-1"},
        {
            "type": "system",
            "subtype": "init",
            "session_id": "ses-claude-1",
            "model": "example-provider/claude-sonnet-5-5",
            "permissionMode": "acceptEdits",
            "tools": ["Read", "Edit", "Write", "Bash"],
        },
        {
            "type": "stream_event",
            "session_id": "ses-claude-1",
            "parent_tool_use_id": None,
            "event": {"type": "message_start", "message": {"model": "claude-sonnet-5-5"}},
        },
        {
            "type": "stream_event",
            "session_id": "ses-claude-1",
            "parent_tool_use_id": None,
            "event": {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
        },
        {
            "type": "stream_event",
            "session_id": "ses-claude-1",
            "parent_tool_use_id": None,
            "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "SECRET_THOUGHT"}},
        },
        {
            "type": "assistant",
            "session_id": "ses-claude-1",
            "parent_tool_use_id": None,
            "message": {
                "model": "claude-sonnet-5-5",
                "content": [
                    {"type": "thinking", "thinking": "OPAQUE_REASONING", "signature": "ENC_SIG_999"},
                    {"type": "tool_use", "id": "toolu_1", "name": "Edit", "input": {"file_path": "src/a.py"}},
                ],
            },
        },
        {
            "type": "user",
            "session_id": "ses-claude-1",
            "message": {"content": [{"type": "tool_result", "tool_use_id": "toolu_1", "is_error": False}]},
        },
        {
            "type": "assistant",
            "session_id": "ses-claude-1",
            "parent_tool_use_id": None,
            "message": {
                "model": "claude-sonnet-5-5",
                "content": [
                    {"type": "tool_use", "id": "toolu_2", "name": "Write", "input": {"file_path": "src/b.py"}},
                    {"type": "tool_use", "id": "toolu_3", "name": "Read", "input": {"file_path": "README.md"}},
                ],
            },
        },
        {
            "type": "user",
            "session_id": "ses-claude-1",
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": False},
                    {"type": "tool_result", "tool_use_id": "toolu_3", "is_error": False},
                ]
            },
        },
        {
            "type": "assistant",
            "session_id": "ses-claude-1",
            "parent_tool_use_id": None,
            "message": {
                "model": "claude-sonnet-5-5",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Intermediate answer."}],
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "session_id": "ses-claude-1",
            "is_error": False,
            "num_turns": 2,
            "stop_reason": "end_turn",
            "total_cost_usd": 0.0456,
            "usage": {
                "input_tokens": 1200,
                "output_tokens": 300,
                "cache_read_input_tokens": 4000,
                "cache_creation_input_tokens": 500,
                "output_tokens_details": {"thinking_tokens": 150},
            },
            "result": "Final authoritative answer.",
        },
    ]

    milestones = [tel.apply_event(ev, now=t0 + i, started_at=t0) for i, ev in enumerate(events)]
    snap = tel.snapshot(now=t0 + 20)
    serialized = json.dumps(snap)

    assert "SECRET_THOUGHT" not in serialized
    assert "OPAQUE_REASONING" not in serialized
    assert "ENC_SIG_999" not in serialized
    assert snap["session_id"] == "ses-claude-1"
    assert snap["model"] == "claude-sonnet-5-5"
    assert snap["permission_mode"] == "acceptEdits"
    assert snap["phase"] == "finished"
    assert snap["turns"] == 2
    assert snap["tool_calls_count"] == 3
    assert snap["touched_files"] == ["src/a.py", "src/b.py"]
    assert snap["active_tools"] == []
    assert snap["usage"] == {
        "input_tokens": 1200,
        "output_tokens": 300,
        "cache_read_tokens": 4000,
        "cache_creation_tokens": 500,
        "thinking_tokens": 150,
        "total_tokens": 6000,
        "cost_usd": 0.0456,
    }
    assert snap["stop_reason"] == "end_turn"
    assert snap["is_error"] is False
    assert tel.final_text == "Final authoritative answer."
    assert "init" in milestones
    assert "result (success)" in milestones


def test_subagent_assistant_text_never_overwrites_top_level_and_failed_edit_skipped() -> None:
    tel = ClaudeTelemetry()
    t0 = 10.0

    tel.apply_event(
        {
            "type": "assistant",
            "parent_tool_use_id": None,
            "message": {
                "model": "claude-opus-5-5",
                "content": [
                    {"type": "tool_use", "id": "t_edit", "name": "Edit", "input": {"file_path": "bad.py"}},
                    {"type": "text", "text": "Top-level answer"},
                ],
            },
        },
        now=t0 + 1,
        started_at=t0,
    )
    tel.apply_event(
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "tool_use_id": "t_edit", "is_error": True}]},
        },
        now=t0 + 2,
        started_at=t0,
    )
    # Subagent message with parent_tool_use_id must NOT overwrite top-level final_text or model
    tel.apply_event(
        {
            "type": "assistant",
            "parent_tool_use_id": "toolu_subagent_1",
            "message": {
                "model": "claude-haiku-4-5",
                "content": [{"type": "text", "text": "Subagent chatter"}],
            },
        },
        now=t0 + 3,
        started_at=t0,
    )
    assert tel.touched_files == []
    assert tel.final_text == "Top-level answer"
    assert tel.model == "claude-opus-5-5"


def test_error_result_compaction_and_malformed_usage_sanitization() -> None:
    tel = ClaudeTelemetry()
    t0 = 5.0
    assert tel.apply_event({"type": "system", "subtype": "compact_boundary"}, now=t0 + 1, started_at=t0) == "compaction"
    assert tel.phase == "compacting"

    tel.apply_event(
        {
            "type": "result",
            "subtype": "error_max_budget_usd",
            "is_error": True,
            "total_cost_usd": float("nan"),
            "usage": {"input_tokens": float("inf"), "output_tokens": True},
            "errors": ["Budget limit \ud800 exceeded"],
        },
        now=t0 + 2,
        started_at=t0,
    )
    snap = tel.snapshot(now=t0 + 3)
    assert snap["phase"] == "failed"
    assert snap["result_subtype"] == "error_max_budget_usd"
    assert snap["is_error"] is True
    assert snap["usage"]["input_tokens"] == 0
    assert snap["usage"]["cost_usd"] == 0.0
    assert tel.error_message and "\ud800" not in tel.error_message
    json.dumps(snap).encode("utf-8")


def test_result_model_usage_sums_across_models_and_falls_back_to_usage() -> None:
    tel = ClaudeTelemetry()
    t0 = 20.0
    tel.apply_event(
        {
            "type": "result",
            "subtype": "success",
            "session_id": "ses-multi",
            "is_error": False,
            "num_turns": 3,
            "total_cost_usd": 0.1234,
            # Per-turn usage (smaller than whole-job modelUsage)
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 50,
                "cache_creation_input_tokens": 10,
                "output_tokens_details": {"thinking_tokens": 42},
            },
            "modelUsage": {
                "claude-sonnet-5-5": {
                    "inputTokens": 1000,
                    "outputTokens": 250,
                    "cacheReadInputTokens": 3000,
                    "cacheCreationInputTokens": 400,
                },
                "claude-haiku-4-5": {
                    "inputTokens": 200,
                    "outputTokens": 50,
                    "cacheReadInputTokens": 500,
                    "cacheCreationInputTokens": 100,
                },
                "ignored-non-dict": "bad",
            },
            "result": "Done",
        },
        now=t0 + 1,
        started_at=t0,
    )
    snap = tel.snapshot(now=t0 + 2)
    assert snap["usage"] == {
        "input_tokens": 1200,
        "output_tokens": 300,
        "cache_read_tokens": 3500,
        "cache_creation_tokens": 500,
        "thinking_tokens": 42,
        "total_tokens": 5500,
        "cost_usd": 0.1234,
    }

    # Empty modelUsage falls back cleanly to result.usage
    tel2 = ClaudeTelemetry()
    tel2.apply_event(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "usage": {
                "input_tokens": 70,
                "output_tokens": 30,
                "cache_read_input_tokens": 10,
                "cache_creation_input_tokens": 5,
            },
            "modelUsage": {},
            "result": "Fallback",
        },
        now=t0 + 1,
        started_at=t0,
    )
    assert tel2.snapshot(now=t0 + 2)["usage"]["total_tokens"] == 115


def test_claude_helpers() -> None:
    assert summarize_tool_args("Bash", {"command": "pytest  -q"}) == "pytest -q"
    assert summarize_tool_args("Edit", {"file_path": "a/b.py"}) == "a/b.py"
    assert summarize_tool_args("NotebookEdit", {"notebook_path": "nb.ipynb"}) == "nb.ipynb"
    assert summarize_tool_args("Custom", {"x": 1}) == "x=1"
    assert summarize_tool_args("Custom", None) == ""
    assert extract_text_from_content("  ok  ") == "ok"
