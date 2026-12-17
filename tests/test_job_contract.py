"""Cross-adapter outcomes observed by a caller, with local executables only."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from cli_agents_mcp import runtime
from cli_agents_mcp.agy.manager import AgyJobManager
from cli_agents_mcp.claude.manager import ClaudeJobManager
from cli_agents_mcp.codex.manager import CodexJobManager
from cli_agents_mcp.omp import manager as omp_manager
from cli_agents_mcp.omp.manager import OmpJobManager
from cli_agents_mcp.opencode import manager as opencode_manager
from cli_agents_mcp.opencode.manager import OpencodeJobManager
from cli_agents_mcp.pi import manager as pi_manager
from cli_agents_mcp.pi.manager import PiJobManager

ADAPTERS = {
    "agy": AgyJobManager,
    "claude": ClaudeJobManager,
    "codex": CodexJobManager,
    "omp": OmpJobManager,
    "opencode": OpencodeJobManager,
    "pi": PiJobManager,
}


def local_manager(cli: str, tmp_path: Path, script: str):
    binary = tmp_path / cli
    binary.write_text(f"#!{sys.executable}\n{script}\n", encoding="utf-8")
    binary.chmod(0o700)
    return ADAPTERS[cli](
        state_dir=tmp_path / "jobs", watchdog_interval_sec=0.05, **{f"{cli}_bin": str(binary)}
    )


@pytest.mark.parametrize("cli", ADAPTERS)
@pytest.mark.parametrize("output", ["", "not a JSON event"])
async def test_zero_exit_without_a_result_is_not_success(tmp_path, cli, output):
    mgr = local_manager(cli, tmp_path, f"import sys; sys.stdin.read(); print({output!r})")
    try:
        handle = await mgr.start(cwd=str(tmp_path), prompt="Summarize this directory")
        result = await mgr.wait(handle["job_id"])
        assert result["exit_code"] == 0
        assert result["state"] == "failed"
        assert result["error"] and not result["final_text"]
        assert result["terminated"] is True
        assert mgr.status(handle["job_id"])["terminated"] is True
    finally:
        await mgr.shutdown()


async def run_events(tmp_path, cli, events):
    stream = "\n".join(json.dumps(event) for event in events)
    mgr = local_manager(cli, tmp_path, f"import sys; sys.stdin.read(); print({stream!r})")
    try:
        handle = await mgr.start(cwd=str(tmp_path), prompt="Finish the review")
        return await mgr.wait(handle["job_id"])
    finally:
        await mgr.shutdown()


ASSISTANT = {"role": "assistant", "content": [{"type": "text", "text": "Checking the files"}]}
CODEX_MESSAGE = {"type": "item.completed", "item": {"type": "agent_message", "text": "Checking"}}
OPENCODE_TEXT = {"type": "text", "part": {"text": "Checking"}}


@pytest.mark.parametrize(
    ("cli", "events"),
    [
        ("codex", [{"type": "turn.started"}, CODEX_MESSAGE]),
        ("omp", [{"type": "message_end", "message": ASSISTANT}, {"type": "agent_end", "isTerminal": False}]),
        ("omp", [{"type": "message_end", "message": dict(ASSISTANT, stopReason="toolUse")}, {"type": "turn_end"}]),
        ("omp", [{"type": "agent_end", "messages": [ASSISTANT]}, {"type": "turn_start"}]),
        ("pi", [{"type": "message_end", "message": ASSISTANT}]),
        ("pi", [{"type": "message_end", "message": ASSISTANT}, {"type": "agent_end", "willRetry": True}]),
        ("opencode", [OPENCODE_TEXT]),
        ("opencode", [OPENCODE_TEXT, {"type": "step_finish", "part": {"reason": "tool-calls"}}]),
        ("claude", [{"type": "assistant", "message": ASSISTANT}]),
        ("agy", [{"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "Checking"}}]),
    ],
)
async def test_incomplete_turn_is_not_a_finished_answer(tmp_path, cli, events):
    result = await run_events(tmp_path, cli, events)
    assert result["exit_code"] == 0
    assert result["state"] == "failed" and result["error"]


async def test_codex_no_previous_answer_on_empty_final_turn(tmp_path):
    result = await run_events(tmp_path, "codex", [
        {"type": "turn.started"}, CODEX_MESSAGE, {"type": "turn.completed"},
        {"type": "turn.started"}, {"type": "turn.completed"},
    ])
    assert result["state"] == "failed"
    assert not result["final_text"]


@pytest.mark.parametrize("terminal", [True, False])
async def test_omp_replayed_end_checks_terminal_flag_after_large_payload(tmp_path, monkeypatch, terminal):
    monkeypatch.setattr(omp_manager, "DEFAULT_STREAM_LIMIT", 2048)
    messages = [{"role": "user", "content": "x" * 8192}, ASSISTANT]
    result = await run_events(tmp_path, "omp", [{"type": "agent_end", "messages": messages, "isTerminal": terminal}])
    assert result["state"] == ("done" if terminal else "failed")
    if terminal:
        assert result["final_text"] == "Checking the files"


async def test_opencode_empty_last_step_does_not_reuse_tool_progress(tmp_path):
    result = await run_events(tmp_path, "opencode", [
        {"type": "step_start", "part": {"messageID": "first"}},
        OPENCODE_TEXT,
        {"type": "step_finish", "part": {"reason": "tool-calls"}},
        {"type": "step_start", "part": {"messageID": "second"}},
        {"type": "step_finish", "part": {"reason": "stop"}},
    ])
    assert result["state"] == "failed"
    assert not result["final_text"]


async def test_omp_unreadable_agent_end_overrides_intermediate_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(omp_manager, "DEFAULT_STREAM_LIMIT", 2048)

    def fail_replay(stream):
        stream.close()
        return runtime.AgentReplay(read_error=True, transient=True)

    monkeypatch.setattr(omp_manager, "_recover_text_from_omp_events_open_file", fail_replay)
    result = await run_events(tmp_path, "omp", [
        {"type": "message_end", "message": ASSISTANT},
        {"type": "turn_end"},
        {"type": "agent_end", "messages": [{"role": "user", "content": "x" * 8192}], "isTerminal": False},
    ])
    assert result["state"] == "failed"


@pytest.mark.parametrize("retry", [False, True])
async def test_pi_oversized_agent_end_without_settled(tmp_path, monkeypatch, retry):
    monkeypatch.setattr(pi_manager, "DEFAULT_STREAM_LIMIT", 2048)
    messages = [{"role": "user", "content": "x" * 8192}, dict(ASSISTANT, stopReason="stop")]
    result = await run_events(tmp_path, "pi", [{"type": "agent_end", "messages": messages, "willRetry": retry}])
    assert result["state"] == ("failed" if retry else "done")
    assert result["stop_reason"] == "stop"


async def test_pi_replayed_error_remains_a_failure_after_settled(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_manager, "DEFAULT_STREAM_LIMIT", 2048)
    message = dict(ASSISTANT, stopReason="error", errorMessage="request failed", content="x" * 8192)
    result = await run_events(tmp_path, "pi", [
        {"type": "message_end", "message": message},
        {"type": "agent_end", "messages": []},
        {"type": "agent_settled", "aborted": False},
    ])
    assert result["state"] == "failed" and result["stop_reason"] == "error"


@pytest.mark.parametrize("cli", ["pi", "omp"])
@pytest.mark.parametrize("large", [False, True])
async def test_empty_last_message_cannot_complete_with_previous_text(tmp_path, monkeypatch, cli, large):
    monkeypatch.setattr(pi_manager if cli == "pi" else omp_manager, "DEFAULT_STREAM_LIMIT", 2048)
    history = [
        {"role": "user", "content": "x" * (4096 if large else 1)},
        dict(ASSISTANT, stopReason="toolUse"),
        {"role": "assistant", "stopReason": "stop", "content": []},
    ]
    result = await run_events(tmp_path, cli, [{"type": "agent_end", "messages": history}])
    assert result["state"] == "failed" and not result["final_text"]


async def test_pi_settled_live_answer_survives_oversized_history(tmp_path, monkeypatch):
    monkeypatch.setattr(pi_manager, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(pi_manager, "MAX_REPLAY_MATCH_LINE_BYTES", 4096)
    answer = dict(ASSISTANT, stopReason="stop")
    history = [{"role": "toolResult", "content": "x" * 8192}, answer]
    result = await run_events(tmp_path, "pi", [
        {"type": "message_end", "message": answer},
        {"type": "agent_end", "messages": history},
        {"type": "agent_settled", "aborted": False},
    ])
    assert result["state"] == "done"
    assert result["final_text"] == "Checking the files"


@pytest.mark.parametrize("cli", ["pi", "omp"])
async def test_replay_preserves_empty_error_instead_of_reporting_read_failure(tmp_path, monkeypatch, cli):
    monkeypatch.setattr(pi_manager if cli == "pi" else omp_manager, "DEFAULT_STREAM_LIMIT", 2048)
    history = [
        {"role": "user", "content": "x" * 4096},
        {"role": "assistant", "stopReason": "error", "content": []},
    ]
    result = await run_events(tmp_path, cli, [
        {"type": "message_end", "message": ASSISTANT},
        {"type": "agent_end", "messages": history},
    ])
    assert result["state"] == "failed" and not result["final_text"]
    assert result["stop_reason"] == "error"
    assert "exceeded replay limit" not in result["error"]


def break_event_log(monkeypatch, adapter):
    open_artifact = adapter.open_artifact_append
    monkeypatch.setattr(adapter, "DEFAULT_STREAM_LIMIT", 2048)

    class PartialSpool:
        def __init__(self, f):
            self.file = f

        def write(self, chunk):
            # Persist just the first event, even if the process wrote the entire stream at once.
            if not self.file.tell():
                self.file.write(chunk.partition(b"\n")[0] + b"\n")
                self.file.flush()
            raise OSError("disk full")

        def __getattr__(self, name):
            return getattr(self.file, name)

    def open_spool(dir_fd, filename):
        f = open_artifact(dir_fd, filename)
        return PartialSpool(f) if filename == "events.jsonl" else f

    monkeypatch.setattr(adapter, "open_artifact_append", open_spool)


@pytest.mark.parametrize("reason", ["stop", "length"])
async def test_pi_settled_answer_does_not_depend_on_aggregate_log_write(tmp_path, monkeypatch, reason):
    break_event_log(monkeypatch, pi_manager)
    answer = dict(ASSISTANT, stopReason=reason)
    result = await run_events(tmp_path, "pi", [
        {"type": "message_end", "message": answer},
        {"type": "agent_end", "messages": [{"role": "toolResult", "content": "x" * 4096}, answer]},
        {"type": "agent_settled", "aborted": False},
    ])
    assert result["state"] == "done" and result["stop_reason"] == reason
    assert result["final_text"] == "Checking the files"


@pytest.mark.parametrize("cli", ["opencode", "pi", "omp"])
async def test_partial_event_log_cannot_restore_earlier_progress(tmp_path, monkeypatch, cli):
    break_event_log(monkeypatch, {"opencode": opencode_manager, "pi": pi_manager, "omp": omp_manager}[cli])
    if cli == "opencode":
        events = [
            OPENCODE_TEXT,
            {"type": "step_finish", "part": {"reason": "tool-calls"}},
            {"type": "step_start", "part": {"messageID": "second"}},
            {"type": "step_finish", "part": {"reason": "stop"}},
        ]
    else:
        events = [
            {"type": "message_end", "message": dict(ASSISTANT, stopReason="toolUse")},
            {"type": "agent_end", "messages": [{"role": "user", "content": "x" * 4096}]},
        ]
        if cli == "pi":
            events.append({"type": "agent_settled", "aborted": False})
    result = await run_events(tmp_path, cli, events)
    assert result["state"] == "failed" and not result["final_text"]


@pytest.mark.parametrize("cli", ["claude", "omp", "pi"])
async def test_restart_without_session_does_not_offer_restore(tmp_path, cli):
    mgr = local_manager(cli, tmp_path, "import sys; sys.stdin.read()")
    try:
        job = await mgr.start(cwd=str(tmp_path), prompt="Inspect")
        await mgr.wait(job["job_id"])
    finally:
        await mgr.shutdown()
    # Simulate the last durable snapshot before an abrupt server exit.
    meta_file = tmp_path / "jobs" / job["job_id"] / "meta.json"
    meta = json.loads(meta_file.read_text())
    meta.update(state="running", finished_at=None, terminated=False, owner_pid=99999999, error=None)
    meta_file.write_text(json.dumps(meta))
    recovered = local_manager(cli, tmp_path, "raise SystemExit(1)")
    try:
        status = recovered.status(job["job_id"])
        assert status["state"] == "failed"
        assert status["session_id"] is None
        assert f"{cli}_resume" not in status["error"]
        assert "start a new job" in status["error"]
    finally:
        await recovered.shutdown()


@pytest.mark.parametrize("cli", ["claude", "pi", "omp"])
async def test_stall_before_session_start_does_not_promise_recovery(tmp_path, cli):
    mgr = local_manager(cli, tmp_path, "import signal; signal.pause()")
    try:
        handle = await mgr.start(cwd=str(tmp_path), prompt="Inspect", idle_timeout_sec=1)
        result = await asyncio.wait_for(mgr.wait(handle["job_id"]), timeout=8)
        assert result["state"] == "stalled"
        assert result["session_id"] is None
        assert f"{cli}_resume" not in result["error"]
        assert "start a new job" in result["error"]
    finally:
        await mgr.shutdown()


async def test_omp_cancel_before_session_event_returns_no_session(tmp_path):
    mgr = local_manager("omp", tmp_path, "import signal; signal.pause()")
    try:
        started = await mgr.start(cwd=str(tmp_path), prompt="Inspect")
        result = await mgr.cancel(started["job_id"])
        assert result["state"] == "cancelled" and result["session_id"] is None
        with pytest.raises(ValueError, match="No OMP session ID"):
            await mgr.resume(job_id=started["job_id"], mode="restore")
    finally:
        await mgr.shutdown()


async def test_omp_stall_after_session_event_offers_restore(tmp_path):
    mgr = local_manager("omp", tmp_path, """
import json, signal, sys
sid = sys.argv[sys.argv.index("--session-id") + 1]
print(json.dumps({"type": "session", "id": sid}), flush=True)
signal.pause()
""")
    try:
        handle = await mgr.start(cwd=str(tmp_path), prompt="Inspect", idle_timeout_sec=1)
        result = await asyncio.wait_for(mgr.wait(handle["job_id"]), timeout=8)
        assert result["state"] == "stalled"
        assert "omp_resume" in result["error"] and handle["job_id"] in result["error"]
    finally:
        await mgr.shutdown()


@pytest.mark.parametrize("cli", ["codex", "omp", "claude", "agy"])
@pytest.mark.parametrize("entry", [" ", "missing-directory"])
async def test_invalid_extra_directory_rejected_before_launch(tmp_path, cli, entry):
    mgr = local_manager(cli, tmp_path, "raise SystemExit(1)")
    try:
        with pytest.raises(ValueError, match="add_dirs"):
            await mgr.start(cwd=str(tmp_path), prompt="Inspect", add_dirs=[entry])
    finally:
        await mgr.shutdown()


@pytest.mark.parametrize("cli", ["omp", "pi", "opencode", "agy"])
async def test_model_discovery_timeout_reaps_all_helpers(tmp_path, monkeypatch, cli):
    monkeypatch.setattr(runtime, "MODEL_DISCOVERY_TIMEOUT_SEC", 1)
    mgr = local_manager(cli, tmp_path, '''
import os, signal
from pathlib import Path
Path(__file__).with_name(f"{os.getpid()}.pid").touch()
signal.pause()
''')
    try:
        with pytest.raises(TimeoutError, match="model discovery"):
            await asyncio.wait_for(mgr.list_models(), timeout=8)
        pids = [int(p.stem) for p in tmp_path.glob("*.pid")]
        assert len(pids) == (2 if cli == "omp" else 1)
        assert not any(runtime.is_pid_alive(pid) for pid in pids)
    finally:
        await mgr.shutdown()
