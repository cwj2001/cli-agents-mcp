"""Unit tests for omp JSONL event parsing and telemetry reduction."""

from __future__ import annotations

from cli_agents_mcp.omp.events import RECENT_EVENT_LIMIT, OmpTelemetry, summarize_tool_args


def test_full_event_lifecycle_and_strips_thinking_blobs() -> None:
    tel = OmpTelemetry()
    t0 = 1000.0

    assert tel.apply_event({"type": "session", "id": "sid-1", "cwd": "/tmp"}, t0 + 0.1, t0) is None
    assert tel.session_id == "sid-1"
    assert tel.apply_event({"type": "agent_start"}, t0 + 0.2, t0) == "agent_start"
    assert tel.apply_event({"type": "turn_start"}, t0 + 0.3, t0) == "turn 1 started"

    tel.apply_event(
        {
            "type": "message_start",
            "message": {"role": "assistant", "provider": "openai-codex", "model": "gpt-6.2-sol"},
        },
        t0 + 0.4,
        t0,
    )
    assert tel.model == "gpt-6.2-sol"
    assert tel.provider == "openai-codex"

    m = tel.apply_event(
        {"type": "message_update", "assistantMessageEvent": {"type": "thinking_start"}},
        t0 + 0.5,
        t0,
    )
    assert m == "turn 1: thinking"
    assert tel.phase == "thinking"

    m = tel.apply_event(
        {
            "type": "tool_execution_start",
            "toolCallId": "tc-1",
            "toolName": "edit",
            "args": {"path": "src/app.py", "oldText": "a", "newText": "b"},
        },
        t0 + 1.0,
        t0,
    )
    assert m == "tool_start edit: src/app.py"
    assert tel.touched_files == []

    m = tel.apply_event(
        {"type": "tool_execution_end", "toolCallId": "tc-1", "toolName": "edit", "isError": False},
        t0 + 2.0,
        t0,
    )
    assert m == "tool_end edit (ok, 1.0s)"
    assert tel.touched_files == ["src/app.py"]
    assert not tel.active_tools

    tel.apply_event(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "stop",
                "usage": {
                    "input": 1000,
                    "output": 50,
                    "cacheRead": 200,
                    "totalTokens": 1250,
                    "cost": {"total": 0.0125},
                },
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "secret",
                        "thinkingSignature": "HUGE_ENCRYPTED_BLOB",
                    },
                    {"type": "text", "text": "Refactored src/app.py cleanly."},
                ],
            },
        },
        t0 + 2.5,
        t0,
    )

    m = tel.apply_event(
        {
            "type": "agent_end",
            "isTerminal": True,
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "ignored", "thinkingSignature": "BLOB"},
                        {"type": "text", "text": "Refactored src/app.py cleanly."},
                    ],
                },
            ],
        },
        t0 + 3.0,
        t0,
    )
    assert m == "agent_end"
    assert tel.final_text == "Refactored src/app.py cleanly."
    snap = tel.snapshot(t0 + 3.0)
    assert "HUGE_ENCRYPTED_BLOB" not in str(snap)
    assert snap["usage"]["total_tokens"] == 1250
    assert snap["usage"]["cost_usd"] == 0.0125


def test_malformed_usage_fields_do_not_crash_telemetry() -> None:
    tel = OmpTelemetry()
    tel.apply_event(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "usage": {
                    "input": "not-a-number",
                    "output": True,
                    "cacheRead": None,
                    "totalTokens": {"bad": 1},
                    "cost": {"total": "N/A"},
                },
                "content": [{"type": "text", "text": "still captured"}],
            },
        },
        1.0,
        0.0,
    )
    assert tel.input_tokens == 0
    assert tel.output_tokens == 0
    assert tel.cost_usd == 0.0
    assert tel.final_text == "still captured"


def test_recent_events_ring_buffer_and_arg_summary() -> None:
    tel = OmpTelemetry()
    for i in range(RECENT_EVENT_LIMIT + 5):
        tel.apply_event(
            {"type": "tool_execution_start", "toolCallId": f"c{i}", "toolName": "read", "args": {"path": f"f{i}.py"}},
            float(i),
            0.0,
        )
    assert len(tel.recent_events) == RECENT_EVENT_LIMIT
    assert tel.touched_files == []
    assert summarize_tool_args("bash", {"command": "pytest -q\n  tests/"}) == "pytest -q tests/"


def test_failed_edit_not_recorded_as_touched_file() -> None:
    tel = OmpTelemetry()
    tel.apply_event(
        {"type": "tool_execution_start", "toolCallId": "e1", "toolName": "edit", "args": {"path": "missing.py"}},
        1.0,
        0.0,
    )
    assert tel.touched_files == []
    tel.apply_event(
        {"type": "tool_execution_end", "toolCallId": "e1", "toolName": "edit", "isError": True},
        1.5,
        0.0,
    )
    assert tel.touched_files == []

    tel.apply_event(
        {"type": "tool_execution_start", "toolCallId": "e2", "toolName": "edit", "args": {"path": "ok.py"}},
        2.0,
        0.0,
    )
    tel.apply_event(
        {"type": "tool_execution_end", "toolCallId": "e2", "toolName": "edit", "isError": False},
        2.5,
        0.0,
    )
    assert tel.touched_files == ["ok.py"]


def test_ast_edit_paths_and_nonterminal_agent_end() -> None:
    tel = OmpTelemetry()
    tel.apply_event(
        {
            "type": "tool_execution_start",
            "toolCallId": "a1",
            "toolName": "ast_edit",
            "args": {"paths": ["src/a.py", "src/b.py"]},
        },
        1.0,
        0.0,
    )
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "a1",
            "toolName": "ast_edit",
            "isError": False,
            "result": {"details": {"changedFiles": ["src/a.py", "src/c.py"]}},
        },
        2.0,
        0.0,
    )
    assert tel.touched_files == ["src/a.py", "src/c.py"]

    label = tel.apply_event({"type": "agent_end", "isTerminal": False, "messages": []}, 3.0, 0.0)
    assert label == "agent_end (waiting_async)"
    assert tel.phase == "waiting_async"
    assert tel.is_terminal is False


def test_ast_edit_noop_and_unapplied_preview_not_recorded() -> None:
    tel = OmpTelemetry()
    # Explicit empty files=[] must NOT fall back to input glob args
    tel.apply_event(
        {"type": "tool_execution_start", "toolCallId": "n1", "toolName": "ast_edit", "args": {"paths": ["src/**/*.py"]}},
        1.0,
        0.0,
    )
    tel.apply_event(
        {"type": "tool_execution_end", "toolCallId": "n1", "toolName": "ast_edit", "isError": False, "result": {"details": {"files": []}}},
        1.5,
        0.0,
    )
    assert tel.touched_files == []

    # applied=False dry-run preview must NOT record proposed files
    tel.apply_event(
        {"type": "tool_execution_start", "toolCallId": "n2", "toolName": "ast_edit", "args": {"paths": ["src/x.py"]}},
        2.0,
        0.0,
    )
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "n2",
            "toolName": "ast_edit",
            "isError": False,
            "result": {"details": {"applied": False, "files": ["src/x.py"]}},
        },
        2.5,
        0.0,
    )
    assert tel.touched_files == []


def test_resolve_apply_records_ast_edit_files_and_discard_does_not() -> None:
    tel = OmpTelemetry()
    # 1. ast_edit stages preview (applied=False) -> not recorded yet
    tel.apply_event(
        {"type": "tool_execution_start", "toolCallId": "a1", "toolName": "ast_edit", "args": {"paths": ["src/a.py"]}},
        1.0,
        0.0,
    )
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "a1",
            "toolName": "ast_edit",
            "isError": False,
            "result": {"details": {"applied": False, "files": ["src/a.py"]}},
        },
        1.5,
        0.0,
    )
    assert tel.touched_files == []

    # 2. resolve with action="discard" must NOT record files
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "r0",
            "toolName": "resolve",
            "isError": False,
            "result": {
                "details": {
                    "action": "discard",
                    "sourceToolName": "ast_edit",
                    "sourceResultDetails": {"files": ["src/discarded.py"]},
                }
            },
        },
        1.8,
        0.0,
    )
    assert tel.touched_files == []

    # 3. resolve with action="apply" records sourceResultDetails files
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "r1",
            "toolName": "resolve",
            "isError": False,
            "result": {
                "details": {
                    "action": "apply",
                    "sourceToolName": "ast_edit",
                    "sourceResultDetails": {
                        "applied": True,
                        "files": ["src/a.py"],
                        "fileChanges": [{"path": "src/b.py", "count": 2}],
                    },
                }
            },
        },
        2.0,
        0.0,
    )
    assert tel.touched_files == ["src/a.py", "src/b.py"]


def test_bash_dispatched_resolve_records_applied_files_without_false_positives() -> None:
    tel = OmpTelemetry()

    # 1. Normal bash command (no toolCommands) -> no touched files
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "b0",
            "toolName": "bash",
            "isError": False,
            "result": {"content": [{"type": "text", "text": "ok"}], "details": {}},
        },
        1.0,
        0.0,
    )
    assert tel.touched_files == []

    # 2. Discarded, help-mode, non-zero exitCode, reject, or unapplied preview bash resolve -> no touched files
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "b1",
            "toolName": "bash",
            "isError": False,
            "result": {
                "details": {
                    "toolCommands": [
                        {
                            "tool": "resolve",
                            "mode": "execute",
                            "exitCode": 0,
                            "inner": {
                                "action": "discard",
                                "sourceToolName": "ast_edit",
                                "sourceResultDetails": {"files": ["src/discarded.py"]},
                            },
                        },
                        {
                            "tool": "resolve",
                            "mode": "help",
                            "exitCode": 0,
                            "inner": {
                                "action": "apply",
                                "sourceResultDetails": {"files": ["src/help.py"]},
                            },
                        },
                        {
                            "tool": "resolve",
                            "mode": "execute",
                            "exitCode": 1,
                            "inner": {
                                "action": "apply",
                                "sourceResultDetails": {"files": ["src/failed_cmd.py"]},
                            },
                        },
                        {
                            "tool": "reject",
                            "mode": "execute",
                            "exitCode": 0,
                            "inner": {
                                "action": "discard",
                                "sourceResultDetails": {"files": ["src/rejected.py"]},
                            },
                        },
                        {
                            "tool": "ast_edit",
                            "mode": "execute",
                            "exitCode": 0,
                            "args": {"paths": ["src/preview.py"]},
                            "inner": {"applied": False, "files": ["src/preview.py"]},
                        },
                    ]
                }
            },
        },
        2.0,
        0.0,
    )
    assert tel.touched_files == []

    # 2b. Successful inner bash-dispatched resolve (exitCode==0) STILL records files even when outer bash has isError=True
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "b2",
            "toolName": "bash",
            "isError": True,
            "result": {
                "details": {
                    "toolCommands": [
                        {
                            "tool": "resolve",
                            "mode": "execute",
                            "exitCode": 0,
                            "inner": {
                                "action": "apply",
                                "sourceResultDetails": {"files": ["src/applied_before_err.py"]},
                            },
                        },
                        {
                            "tool": "resolve",
                            "mode": "execute",
                            "exitCode": 1,
                            "inner": {
                                "action": "apply",
                                "sourceResultDetails": {"files": ["src/inner_failed.py"]},
                            },
                        },
                    ]
                }
            },
        },
        3.0,
        0.0,
    )
    assert tel.touched_files == ["src/applied_before_err.py"]

    # 3. Applied bash-dispatched resolve + applied bash-dispatched ast_edit -> recorded
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "b3",
            "toolName": "bash",
            "isError": False,
            "result": {
                "details": {
                    "toolCommands": [
                        {
                            "tool": "resolve",
                            "mode": "execute",
                            "exitCode": 0,
                            "args": {"reason": "looks good"},
                            "inner": {
                                "action": "apply",
                                "reason": "looks good",
                                "sourceToolName": "ast_edit",
                                "sourceResultDetails": {
                                    "applied": True,
                                    "files": ["src/from_bash.py"],
                                    "fileChanges": [{"path": "src/from_bash_2.py", "count": 1}],
                                },
                            },
                        },
                        {
                            "tool": "ast_edit",
                            "mode": "execute",
                            "exitCode": 0,
                            "inner": {"applied": True, "files": ["src/direct_bash_ast.py"]},
                        },
                    ]
                }
            },
        },
        4.0,
        0.0,
    )
    assert tel.touched_files == [
        "src/applied_before_err.py",
        "src/from_bash.py",
        "src/from_bash_2.py",
        "src/direct_bash_ast.py",
    ]


def test_per_file_results_and_skipped_tool_start_count() -> None:
    tel = OmpTelemetry()
    # Multi-file patch result.details.perFileResults with one applied and one failed entry,
    # AND no prior tool_execution_start (e.g. skipped oversized start event) still increments tool_calls_count!
    tel.apply_event(
        {
            "type": "tool_execution_end",
            "toolCallId": "p1",
            "toolName": "edit",
            "isError": False,
            "result": {
                "details": {
                    "perFileResults": [
                        {"path": "src/ok1.py", "applied": True},
                        {"filePath": "src/ok2.py", "success": True},
                        {"path": "src/failed.py", "applied": False},
                        {"path": "src/errored.py", "error": "boom"},
                    ]
                }
            },
        },
        1.0,
        0.0,
    )
    assert tel.tool_calls_count == 1
    assert tel.touched_files == ["src/ok1.py", "src/ok2.py"]


def test_infinity_usage_and_surrogate_sanitization_in_omp_telemetry() -> None:
    tel = OmpTelemetry()
    tel.apply_event(
        {
            "type": "tool_execution_start",
            "toolCallId": "s1",
            "toolName": "edit",
            "args": {"path": "src/bad\ud800name.py"},
        },
        1.0,
        0.0,
    )
    tel.apply_event(
        {"type": "tool_execution_end", "toolCallId": "s1", "toolName": "edit", "isError": False},
        2.0,
        0.0,
    )
    tel.apply_event(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "model": "m\ud800",
                "usage": {
                    "input": 1e309,
                    "output": float("inf"),
                    "totalTokens": float("nan"),
                    "cost": {"total": 1e309},
                },
                "content": [{"type": "text", "text": "ans \ud800 ok"}],
            },
        },
        3.0,
        0.0,
    )
    snap = tel.snapshot(3.0)
    assert snap["usage"]["input_tokens"] == 0
    assert snap["usage"]["output_tokens"] == 0
    assert snap["usage"]["total_tokens"] == 0
    assert snap["usage"]["cost_usd"] == 0.0
    assert snap["touched_files"] == ["src/bad\ufffdname.py"]
    assert snap["model"] == "m\ufffd"
    assert snap["last_text_preview"] == "ans \ufffd ok"
    assert tel.final_text == "ans \ufffd ok"
    # Verify entire snapshot encodes cleanly as strict UTF-8 JSON
    import json

    json.dumps(snap, ensure_ascii=False).encode("utf-8")
