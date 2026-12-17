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
from cli_agents_mcp.omp.manager import OmpJobManager
from cli_agents_mcp.opencode.manager import OpencodeJobManager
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


@pytest.mark.parametrize("cli", ["codex", "omp"])
async def test_incomplete_turn_is_not_a_finished_answer(tmp_path, cli):
    if cli == "codex":
        events = [
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Checking the files"}},
        ]
    else:
        events = [
            {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "Checking"}]}},
            {"type": "agent_end", "isTerminal": False},
        ]
    stream = "\n".join(json.dumps(event) for event in events)
    mgr = local_manager(cli, tmp_path, f"import sys; sys.stdin.read(); print({stream!r})")
    try:
        handle = await mgr.start(cwd=str(tmp_path), prompt="Finish the review")
        result = await mgr.wait(handle["job_id"])
        assert result["state"] == "failed" and result["error"]
    finally:
        await mgr.shutdown()


@pytest.mark.parametrize("cli", ["claude", "pi", "omp"])
async def test_stall_before_session_start_does_not_promise_recovery(tmp_path, cli):
    mgr = local_manager(cli, tmp_path, "import signal; signal.pause()")
    try:
        handle = await mgr.start(cwd=str(tmp_path), prompt="Inspect", idle_timeout_sec=1)
        result = await asyncio.wait_for(mgr.wait(handle["job_id"]), timeout=8)
        assert result["state"] == "stalled"
        assert f"{cli}_resume" not in result["error"]
        assert "start a new job" in result["error"]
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
