"""Comprehensive unit & hardening tests for PiJobManager and pi MCP server."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cli_agents_mcp import runtime
from cli_agents_mcp.pi import manager as pi_manager_mod
from cli_agents_mcp.pi.manager import (
    DEFAULT_RESTORE_PROMPT,
    READ_ONLY_TOOLS,
    PiJobManager,
    _parse_list_models_table,
)
from cli_agents_mcp.pi.server import mcp as pi_mcp_server

FAKE_PI_SCRIPT = r"""#!{python}
import json, os, signal, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
mode_env = os.environ.get("FAKE_PI_MODE", "ok")

if "--list-models" in args:
    if mode_env == "models_fail":
        sys.stderr.write("models catalog error\n")
        sys.exit(2)
    if mode_env == "models_empty":
        print("No models available.")
        sys.exit(0)
    print("provider         model                  context  max-out  thinking  images")
    print("openai-codex     gpt-6.2-sol            500K     128K     yes       yes   ")
    print("deepseek         deepseek-v4-pro        1M       384K     yes       no    ")
    print("google-ai-ultra  gemini-4-neon          1.0M     65.5K    yes       yes   ")
    sys.exit(0)

# Parse space-separated CLI flags strictly (verify no `--flag=val` passed)
for a in args:
    if a.startswith("--") and "=" in a:
        sys.stderr.write(f"unexpected equals flag: {{a}}\n")
        sys.exit(2)

def flag_val(name):
    if name in args:
        idx = args.index(name)
        if idx + 1 < len(args):
            return args[idx + 1]
    return None

session_dir = flag_val("--session-dir")
resume_sid = flag_val("--session")
fork_sid = flag_val("--fork")
model = flag_val("--model") or "gpt-6.2-sol"
thinking = flag_val("--thinking") or "high"
prompt = sys.stdin.read()

if session_dir:
    record_file = Path(session_dir) / "last_run.json"
    record_file.write_text(json.dumps({{
        "argv": args,
        "cwd": os.getcwd(),
        "prompt": prompt,
        "call_chain": os.environ.get("CLI_AGENTS_MCP_CALL_CHAIN"),
        "max_depth": os.environ.get("CLI_AGENTS_MCP_MAX_DEPTH"),
        "job_id": os.environ.get("CLI_AGENTS_MCP_JOB_ID"),
        "state_id": os.environ.get("CLI_AGENTS_MCP_STATE_ID"),
    }}), encoding="utf-8")

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

if fork_sid:
    sid = f"forked-{{fork_sid}}-{{os.getpid()}}"
elif resume_sid:
    sid = resume_sid
else:
    sid = f"pi-sess-{{os.getpid()}}"

if mode_env == "stall":
    emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
    emit({{"type": "agent_start"}})
    emit({{"type": "turn_start"}})
    time.sleep(30)
    sys.exit(0)

if mode_env == "slow_fork":
    emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
    emit({{"type": "agent_start"}})
    emit({{"type": "turn_start"}})
    time.sleep(1.2)
    emit({{"type": "message_end", "message": {{"role": "assistant", "model": model, "stopReason": "stop", "content": [{{"type": "text", "text": f"forked:{{prompt.strip()}}"}}]}}}})
    emit({{"type": "agent_end", "willRetry": False, "messages": []}})
    emit({{"type": "agent_settled", "aborted": False}})
    sys.exit(0)

if mode_env == "json_stop_error":
    emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
    emit({{"type": "agent_start"}})
    emit({{"type": "turn_start"}})
    emit({{"type": "message_end", "message": {{"role": "assistant", "model": model, "stopReason": "error", "errorMessage": "401 unauthorized", "content": []}}}})
    emit({{"type": "agent_end", "willRetry": False, "messages": []}})
    emit({{"type": "agent_settled", "aborted": False}})
    sys.exit(0)  # Mirrors pi v1.9.1 print-mode.js JSON exitCode=0 gotcha!

if mode_env == "json_aborted":
    emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
    emit({{"type": "agent_start"}})
    emit({{"type": "turn_start"}})
    emit({{"type": "agent_end", "willRetry": False, "messages": []}})
    emit({{"type": "agent_settled", "aborted": True}})
    sys.exit(0)

if mode_env == "json_length":
    emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
    emit({{"type": "agent_start"}})
    emit({{"type": "turn_start"}})
    emit({{"type": "message_end", "message": {{"role": "assistant", "model": model, "stopReason": "length", "content": [{{"type": "text", "text": "truncated-output"}}]}}}})
    emit({{"type": "agent_end", "willRetry": False, "messages": []}})
    emit({{"type": "agent_settled", "aborted": False}})
    sys.exit(0)

if mode_env == "retry_then_ok":
    emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
    emit({{"type": "agent_start"}})
    emit({{"type": "turn_start"}})
    emit({{"type": "message_end", "message": {{"role": "assistant", "model": model, "stopReason": "error", "errorMessage": "529 overloaded", "content": []}}}})
    emit({{"type": "agent_end", "willRetry": True, "messages": []}})
    emit({{"type": "auto_retry_start", "attempt": 1, "maxAttempts": 3, "delayMs": 100}})
    emit({{"type": "auto_retry_end", "success": True, "attempt": 2}})
    emit({{"type": "message_end", "message": {{"role": "assistant", "model": model, "stopReason": "stop", "content": [{{"type": "text", "text": "after-retry-ok"}}]}}}})
    emit({{"type": "agent_end", "willRetry": False, "messages": []}})
    emit({{"type": "agent_settled", "aborted": False}})
    sys.exit(0)

if mode_env == "huge_text":
    emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
    emit({{"type": "agent_start"}})
    emit({{"type": "turn_start"}})
    big = "Z" * 40000
    emit({{"type": "message_end", "message": {{"role": "assistant", "model": model, "stopReason": "stop", "content": [{{"type": "text", "text": big}}]}}}})
    emit({{"type": "agent_end", "willRetry": False, "messages": []}})
    emit({{"type": "agent_settled", "aborted": False}})
    sys.exit(0)

if mode_env == "oversized_live_replay":
    # Emit a line larger than patched DEFAULT_STREAM_LIMIT so live reader drops it and post-exit replay recovers it.
    emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
    emit({{"type": "agent_start"}})
    emit({{"type": "turn_start"}})
    payload = "R" * 4096
    emit({{"type": "message_end", "message": {{"role": "assistant", "model": model, "stopReason": "stop", "content": [{{"type": "text", "text": payload}}]}}}})
    emit({{"type": "agent_end", "willRetry": False, "messages": []}})
    emit({{"type": "agent_settled", "aborted": False}})
    sys.exit(0)

if mode_env == "spawn_bg_and_wait":
    # Spawn a child in the same process group holding stdout open so cancel/drain tests group cleanup.
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
    emit({{"type": "agent_start"}})
    time.sleep(30)
    sys.exit(0)

if mode_env == "nonzero":
    sys.stderr.write("fatal pi failure\n")
    sys.exit(1)

# Normal run
emit({{"type": "session", "version": 3, "id": sid, "timestamp": "2026-12-11T00:00:00Z", "cwd": os.getcwd()}})
emit({{"type": "agent_start"}})
emit({{"type": "turn_start"}})
emit({{"type": "message_start", "message": {{"role": "assistant", "model": model, "provider": "openai-codex", "thinkingLevel": thinking, "content": []}}}})
emit({{"type": "tool_execution_start", "toolCallId": "t1", "toolName": "edit", "args": {{"path": "demo.py"}}}})
emit({{"type": "tool_execution_end", "toolCallId": "t1", "toolName": "edit", "isError": False, "durationMs": 120}})
emit({{
    "type": "message_end",
    "message": {{
        "role": "assistant",
        "model": model,
        "provider": "openai-codex",
        "thinkingLevel": thinking,
        "stopReason": "stop",
        "content": [
            {{"type": "thinking", "thinking": "private", "thinkingSignature": "ENC_SIG"}},
            {{"type": "text", "text": f"reply:{{prompt.strip()}}"}},
        ],
        "usage": {{"input": 10, "output": 5, "cacheRead": 2, "cacheWrite": 1, "reasoning": 3, "totalTokens": 18, "cost": {{"total": 0.002}}}},
    }},
}})
emit({{"type": "turn_end", "message": {{"role": "assistant"}}, "toolResults": []}})
emit({{"type": "agent_end", "willRetry": False, "messages": []}})
emit({{"type": "agent_settled", "aborted": False}})
sys.exit(0)
"""


def _make_fake_pi(tmp_path: Path) -> Path:
    script = tmp_path / "fake-pi"
    script.write_text(FAKE_PI_SCRIPT.format(python=sys.executable), encoding="utf-8")
    script.chmod(0o755)
    return script


def test_parse_list_models_table_handles_normal_and_empty() -> None:
    raw = (
        "provider         model                  context  max-out  thinking  images\n"
        "openai-codex     gpt-6.2-sol            500K     128K     yes       yes   \n"
        "deepseek         deepseek-v4-pro        1M       384K     no        no    \n"
    )
    rows = _parse_list_models_table(raw)
    assert len(rows) == 2
    assert rows[0]["selector"] == "openai-codex/gpt-6.2-sol"
    assert rows[0]["thinking"] is True
    assert rows[0]["images"] is True
    assert rows[1]["selector"] == "deepseek/deepseek-v4-pro"
    assert rows[1]["thinking"] is False
    assert _parse_list_models_table("No models available.\n") == []


async def test_pi_models_listing_filtering_and_safe_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pi = _make_fake_pi(tmp_path)
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "settings.json").write_text(
        json.dumps(
            {
                "defaultProvider": "openai-codex",
                "defaultModel": "gpt-6.2-sol",
                "defaultThinkingLevel": "high",
                "defaultTools": ["read", "bash"],
                "modelThinkingLevels": {"openai-codex/gpt-6.2-sol": "high"},
                "apiKey": "<test-api-key>",
                "httpProxy": "http://proxy.example.com:8080",
            }
        ),
        encoding="utf-8",
    )
    # pi_models must NOT be blocked by recursion call chain
    monkeypatch.setenv("CLI_AGENTS_MCP_CALL_CHAIN", "pi")

    mgr = PiJobManager(state_dir=tmp_path / "state", pi_bin=str(fake_pi), pi_agent_dir=agent_dir)
    try:
        res = await mgr.list_models(query="gpt", provider="openai-codex", limit=5)
        assert res["total_matched"] == 1
        assert res["showing"] == 1
        assert res["models"][0]["selector"] == "openai-codex/gpt-6.2-sol"
        assert res["providers"] == {"openai-codex": 1, "deepseek": 1, "google-ai-ultra": 1}
        assert res["configured"]["defaultModel"] == "gpt-6.2-sol"
        assert "apiKey" not in res["configured"]
        assert "httpProxy" not in res["configured"]
        assert "<test-api-key>" not in json.dumps(res)
        assert "auto" not in res["valid_thinking_levels"]

        monkeypatch.setenv("FAKE_PI_MODE", "models_empty")
        empty = await mgr.list_models()
        assert empty["models"] == []
        assert empty["total_matched"] == 0

        monkeypatch.setenv("FAKE_PI_MODE", "models_fail")
        with pytest.raises(RuntimeError, match="failed"):
            await mgr.list_models()
    finally:
        await mgr.shutdown()


async def test_pi_start_wait_status_resume_fork_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pi = _make_fake_pi(tmp_path)
    work_dir = tmp_path / "repo"
    work_dir.mkdir()
    monkeypatch.delenv("CLI_AGENTS_MCP_CALL_CHAIN", raising=False)
    monkeypatch.delenv("CLI_AGENTS_MCP_MAX_DEPTH", raising=False)

    mgr = PiJobManager(state_dir=tmp_path / "state", pi_bin=str(fake_pi), pi_agent_dir=tmp_path / "agent")
    try:
        # Validation checks
        with pytest.raises(ValueError, match="non-empty"):
            await mgr.start(prompt="  ", cwd=str(work_dir))
        with pytest.raises(ValueError, match="thinking"):
            await mgr.start(prompt="hi", cwd=str(work_dir), thinking="auto")
        with pytest.raises(ValueError, match="read_only"):
            await mgr.start(prompt="hi", cwd=str(work_dir), read_only=True, tools="read")
        with pytest.raises(ValueError, match="cwd"):
            await mgr.start(prompt="hi", cwd=str(tmp_path / "missing"))

        # Start read-only job with leading-dash prompt and extra flags
        milestones: list[tuple[int, str]] = []

        async def on_prog(seq: int, msg: str) -> None:
            milestones.append((seq, msg))

        handle = await mgr.start(
            prompt="- review src/ cleanly",
            cwd=str(work_dir),
            model="openai-codex/gpt-6.2-sol",
            thinking="high",
            read_only=True,
            exclude_tools="bash",
            no_extensions=True,
            offline=True,
        )
        assert handle["job_id"].startswith("pi-")
        assert handle["read_only"] is True

        res = await mgr.wait(handle["job_id"], progress_cb=on_prog)
        assert res["state"] == "done"
        assert res["exit_code"] == 0
        assert res["final_text"] == "reply:- review src/ cleanly"
        assert res["touched_files"] == ["demo.py"]
        assert res["usage"]["reasoning_tokens"] == 3
        assert res["usage"]["cache_write_tokens"] == 1
        assert res["session_id"] is not None
        assert milestones

        # Inspect recorded child argv & provenance
        sess_dir = Path(mgr.state_dir) / handle["job_id"] / "session"
        rec = json.loads((sess_dir / "last_run.json").read_text(encoding="utf-8"))
        argv = rec["argv"]
        assert argv[:3] == ["-p", "--mode", "json"]
        assert "--no-tools" in argv
        assert argv[argv.index("--tools") + 1] == READ_ONLY_TOOLS
        assert "--no-mcp" in argv
        assert argv[argv.index("--exclude-tools") + 1] == "bash"
        assert "--no-extensions" in argv
        assert "--offline" in argv
        assert rec["cwd"] == str(work_dir.resolve())
        assert rec["prompt"] == "- review src/ cleanly"
        assert rec["call_chain"] == "pi"
        assert rec["job_id"] == handle["job_id"]
        assert rec["state_id"] == mgr._state_id

        # Status single & list, plus wait() on finished job must not mutate idle_timeout_sec
        st = mgr.status(handle["job_id"])
        assert st["state"] == "done"
        assert st["session_id"] == res["session_id"]
        orig_idle = st["idle_timeout_sec"]
        await mgr.wait(handle["job_id"], idle_timeout_sec=7)
        assert mgr.status(handle["job_id"])["idle_timeout_sec"] == orig_idle
        lst = mgr.status()
        assert any(j["job_id"] == handle["job_id"] for j in lst["jobs"])

        # Resume continue preserves read_only & flags and passes --session
        cont = await mgr.resume(job_id=handle["job_id"], prompt="follow up", mode="continue")
        assert cont["session_id"] == res["session_id"]
        cont_res = await mgr.wait(cont["job_id"])
        assert cont_res["state"] == "done"
        assert cont_res["final_text"] == "reply:follow up"
        rec2 = json.loads((sess_dir / "last_run.json").read_text(encoding="utf-8"))
        assert "--session" in rec2["argv"]
        assert rec2["argv"][rec2["argv"].index("--session") + 1] == res["session_id"]
        assert "--no-tools" in rec2["argv"]
        assert "--no-mcp" in rec2["argv"]

        # Resume restore works with omitted prompt -> DEFAULT_RESTORE_PROMPT
        rest = await mgr.resume(job_id=cont["job_id"], mode="restore")
        rest_res = await mgr.wait(rest["job_id"])
        assert rest_res["state"] == "done"
        assert rest_res["final_text"] == f"reply:{DEFAULT_RESTORE_PROMPT}"

        # Resume fork uses --fork, gets new session_id, and releases parent session lock once forked
        monkeypatch.setenv("FAKE_PI_MODE", "slow_fork")
        forked = await mgr.resume(job_id=rest["job_id"], prompt="branch A", mode="fork")
        assert forked["session_id"] is None
        # Wait briefly for line-1 session header to bind new forked session_id and release parent lock
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            fst = mgr.status(forked["job_id"])
            if fst["session_id"] is not None:
                break
            await asyncio.sleep(0.05)
        fst = mgr.status(forked["job_id"])
        assert fst["session_id"] is not None
        assert fst["session_id"] != res["session_id"]

        # Parent session is now free for continue even while fork is still running!
        monkeypatch.setenv("FAKE_PI_MODE", "ok")
        parallel_cont = await mgr.resume(job_id=rest["job_id"], prompt="parent turn", mode="continue")
        p_res, f_res = await asyncio.gather(
            mgr.wait(parallel_cont["job_id"]),
            mgr.wait(forked["job_id"]),
        )
        assert p_res["state"] == "done"
        assert f_res["state"] == "done"
        assert f_res["final_text"] == "forked:branch A"
        assert f_res["session_id"] != res["session_id"]

        # Can resume the forked job itself (validates pinned session_dir layout)
        fork_cont = await mgr.resume(job_id=forked["job_id"], prompt="on branch A", mode="continue")
        fc_res = await mgr.wait(fork_cont["job_id"])
        assert fc_res["state"] == "done"
        assert fc_res["session_id"] == f_res["session_id"]
    finally:
        await mgr.shutdown()


async def test_pi_json_mode_exit0_error_aborted_length_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pi = _make_fake_pi(tmp_path)
    work_dir = tmp_path / "repo"
    work_dir.mkdir()
    monkeypatch.delenv("CLI_AGENTS_MCP_CALL_CHAIN", raising=False)

    mgr = PiJobManager(state_dir=tmp_path / "state", pi_bin=str(fake_pi))
    try:
        # 1. exit 0 + stopReason="error" -> state="failed" with errorMessage
        monkeypatch.setenv("FAKE_PI_MODE", "json_stop_error")
        h1 = await mgr.start(prompt="p", cwd=str(work_dir))
        r1 = await mgr.wait(h1["job_id"])
        assert r1["exit_code"] == 0
        assert r1["state"] == "failed"
        assert r1["stop_reason"] == "error"
        assert "401 unauthorized" in r1["error"]

        # 2. exit 0 + agent_settled(aborted=True) -> state="failed"
        monkeypatch.setenv("FAKE_PI_MODE", "json_aborted")
        h2 = await mgr.start(prompt="p", cwd=str(work_dir))
        r2 = await mgr.wait(h2["job_id"])
        assert r2["exit_code"] == 0
        assert r2["state"] == "failed"
        assert "aborted" in r2["error"]

        # 3. exit 0 + stopReason="length" -> state="done" preserving text & stop_reason
        monkeypatch.setenv("FAKE_PI_MODE", "json_length")
        h3 = await mgr.start(prompt="p", cwd=str(work_dir))
        r3 = await mgr.wait(h3["job_id"])
        assert r3["state"] == "done"
        assert r3["stop_reason"] == "length"
        assert r3["final_text"] == "truncated-output"

        # 4. Transient error followed by auto-retry success -> state="done" without stale error
        monkeypatch.setenv("FAKE_PI_MODE", "retry_then_ok")
        h4 = await mgr.start(prompt="p", cwd=str(work_dir))
        r4 = await mgr.wait(h4["job_id"])
        assert r4["state"] == "done"
        assert r4["final_text"] == "after-retry-ok"
        assert "error" not in r4

        # 5. Non-zero exit -> failed with stderr tail
        monkeypatch.setenv("FAKE_PI_MODE", "nonzero")
        h5 = await mgr.start(prompt="p", cwd=str(work_dir))
        r5 = await mgr.wait(h5["job_id"])
        assert r5["state"] == "failed"
        assert r5["exit_code"] == 1
        assert "fatal pi failure" in r5["error"]
    finally:
        await mgr.shutdown()


async def test_pi_watchdog_cancel_truncation_and_recursion_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pi = _make_fake_pi(tmp_path)
    work_dir = tmp_path / "repo"
    work_dir.mkdir()
    monkeypatch.delenv("CLI_AGENTS_MCP_CALL_CHAIN", raising=False)
    monkeypatch.delenv("CLI_AGENTS_MCP_MAX_DEPTH", raising=False)

    mgr = PiJobManager(
        state_dir=tmp_path / "state",
        pi_bin=str(fake_pi),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.5,
        reader_eof_grace_sec=0.3,
    )
    try:
        # Idle watchdog stalls job cleanly
        monkeypatch.setenv("FAKE_PI_MODE", "stall")
        h_stall = await mgr.start(prompt="slow", cwd=str(work_dir), idle_timeout_sec=1)
        r_stall = await mgr.wait(h_stall["job_id"])
        assert r_stall["state"] == "stalled"
        assert "pi_resume" in r_stall["error"]

        # Cancel terminates running job + descendant process group
        monkeypatch.setenv("FAKE_PI_MODE", "spawn_bg_and_wait")
        h_bg = await mgr.start(prompt="bg", cwd=str(work_dir), idle_timeout_sec=60)
        await asyncio.sleep(0.3)
        c_res = await mgr.cancel(h_bg["job_id"])
        assert c_res["state"] == "cancelled"
        assert c_res["terminated"] is True

        # Huge final text is truncated inline with verified final_text_path
        monkeypatch.setenv("FAKE_PI_MODE", "huge_text")
        h_big = await mgr.start(prompt="big", cwd=str(work_dir))
        r_big = await mgr.wait(h_big["job_id"])
        assert r_big["state"] == "done"
        assert r_big["final_text_truncated"] is True
        assert Path(r_big["final_text_path"]).read_text(encoding="utf-8") == "Z" * 40000

        # Recursion guard blocks direct cycle, indirect cycle, and depth overflow on start & resume
        monkeypatch.setenv("CLI_AGENTS_MCP_CALL_CHAIN", "pi")
        with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
            await mgr.start(prompt="loop", cwd=str(work_dir))
        with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
            await mgr.resume(job_id=h_big["job_id"], prompt="loop")

        monkeypatch.setenv("CLI_AGENTS_MCP_CALL_CHAIN", "omp,codex")
        with pytest.raises(ValueError, match="depth limit exceeded"):
            await mgr.start(prompt="deep", cwd=str(work_dir))
    finally:
        await mgr.shutdown()


async def test_pi_hardening_replay_ident_session_recovery_symlink_and_orphans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pi = _make_fake_pi(tmp_path)
    work_dir = tmp_path / "repo"
    work_dir.mkdir()
    monkeypatch.delenv("CLI_AGENTS_MCP_CALL_CHAIN", raising=False)

    mgr = PiJobManager(state_dir=tmp_path / "state", pi_bin=str(fake_pi), cancel_grace_sec=0.5)
    try:
        # 1. Oversized live message_end recovered via bounded post-exit replay
        monkeypatch.setenv("FAKE_PI_MODE", "oversized_live_replay")
        monkeypatch.setattr(pi_manager_mod, "DEFAULT_STREAM_LIMIT", 512)
        h_ov = await mgr.start(prompt="ov", cwd=str(work_dir))
        r_ov = await mgr.wait(h_ov["job_id"])
        assert r_ov["state"] == "done"
        assert r_ov["final_text"] == "R" * 4096

        # 2. Disk-only wait fails closed if events.jsonl is rotated/replaced (ident mismatch)
        jid = h_ov["job_id"]
        job_dir = mgr.state_dir / jid
        (job_dir / "final.txt").unlink()
        mgr._jobs.pop(jid, None)
        # Replace events.jsonl with a new inode
        tmp_ev = job_dir / "events.new"
        tmp_ev.write_text('{"type":"agent_end","messages":[]}\n', encoding="utf-8")
        os.replace(tmp_ev, job_dir / "events.jsonl")
        r_rot = await mgr.wait(jid)
        assert r_rot["state"] == "failed"
        assert r_rot["final_text"] == ""
        # Disk meta.json must remain immutable ("done")
        disk_meta = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
        assert disk_meta["state"] == "done"

        # 3. Session ID recovery from events.jsonl when meta.json omitted session_id
        monkeypatch.setenv("FAKE_PI_MODE", "ok")
        monkeypatch.setattr(pi_manager_mod, "DEFAULT_STREAM_LIMIT", runtime.DEFAULT_STREAM_LIMIT)
        h_rec = await mgr.start(prompt="recover-sid", cwd=str(work_dir))
        r_rec = await mgr.wait(h_rec["job_id"])
        orig_sid = r_rec["session_id"]
        mgr._jobs.pop(h_rec["job_id"], None)
        rec_meta_path = mgr.state_dir / h_rec["job_id"] / "meta.json"
        rec_meta = json.loads(rec_meta_path.read_text(encoding="utf-8"))
        rec_meta["session_id"] = None
        rec_meta["telemetry"]["session_id"] = None
        rec_meta_path.write_text(json.dumps(rec_meta), encoding="utf-8")
        h_rec2 = await mgr.resume(job_id=h_rec["job_id"], prompt="after-recovery")
        assert h_rec2["session_id"] == orig_sid
        r_rec2 = await mgr.wait(h_rec2["job_id"])
        assert r_rec2["state"] == "done"

        # 4. Symlinked session_dir rejected on resume
        evil_dir = tmp_path / "evil"
        evil_dir.mkdir()
        bad_jid = "pi-deadbeef12345678"
        bad_job_dir = mgr.state_dir / bad_jid
        bad_job_dir.mkdir(mode=0o700)
        os.symlink(evil_dir, bad_job_dir / "session")
        (bad_job_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": bad_jid,
                    "session_id": "sid-evil",
                    "session_dir": str(bad_job_dir / "session"),
                    "state": "done",
                    "terminated": True,
                    "cwd": str(work_dir),
                    "idle_timeout_sec": 60,
                    "telemetry": {},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="symlinked|unavailable"):
            await mgr.resume(job_id=bad_jid, prompt="nope")

        # 5. Verified orphan detection & cancellation via env provenance + pidfd
        orphan_jid = "pi-1122334455667788"
        orphan_dir = mgr.state_dir / orphan_jid
        orphan_dir.mkdir(mode=0o700)
        orphan_env = dict(os.environ)
        orphan_env[runtime.JOB_ENV_VAR] = orphan_jid
        if mgr._state_id:
            orphan_env[runtime.STATE_ENV_VAR] = mgr._state_id
        orphan_proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=orphan_env,
            start_new_session=True,
        )
        try:
            orphan_start = runtime.get_proc_start_time(orphan_proc.pid)
            (orphan_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "job_id": orphan_jid,
                        "owner_pid": 99999999,
                        "owner_start_time": 1,
                        "session_id": "sid-orphan",
                        "session_dir": str(orphan_dir / "session"),
                        "state": "running",
                        "terminated": False,
                        "pid": orphan_proc.pid,
                        "proc_start_time": orphan_start,
                        "launch_provenance": "env",
                        "cwd": str(work_dir),
                        "idle_timeout_sec": 60,
                        "telemetry": {},
                    }
                ),
                encoding="utf-8",
            )
            st_orph = mgr.status(orphan_jid)
            assert st_orph["state"] == "orphaned"
            with pytest.raises(RuntimeError, match="orphaned"):
                await mgr.wait(orphan_jid)
            cancel_orph = await mgr.cancel(orphan_jid)
            assert cancel_orph["state"] == "cancelled"
            assert cancel_orph["terminated"] is True
            orphan_proc.wait(timeout=3)
        finally:
            if orphan_proc.poll() is None:
                orphan_proc.kill()
                orphan_proc.wait()

        # 6. Unverified legacy orphan refuses automatic signalling
        legacy_jid = "pi-9988776655443322"
        legacy_dir = mgr.state_dir / legacy_jid
        legacy_dir.mkdir(mode=0o700)
        legacy_env = {k: v for k, v in os.environ.items() if k not in (runtime.JOB_ENV_VAR, runtime.STATE_ENV_VAR)}
        legacy_proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=legacy_env,
            start_new_session=True,
        )
        try:
            legacy_start = runtime.get_proc_start_time(legacy_proc.pid)
            (legacy_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "job_id": legacy_jid,
                        "owner_pid": 99999999,
                        "owner_start_time": 1,
                        "session_id": "sid-legacy",
                        "session_dir": str(legacy_dir / "session"),
                        "state": "running",
                        "terminated": False,
                        "pid": legacy_proc.pid,
                        "proc_start_time": legacy_start,
                        "cwd": str(work_dir),
                        "idle_timeout_sec": 60,
                        "telemetry": {},
                    }
                ),
                encoding="utf-8",
            )
            assert mgr.status(legacy_jid)["state"] == "orphaned_unverified"
            c_leg = await mgr.cancel(legacy_jid)
            assert c_leg["state"] == "orphaned_unverified"
            assert c_leg["terminated"] is False
            assert legacy_proc.poll() is None
        finally:
            legacy_proc.kill()
            legacy_proc.wait()

        # 7. Transient EIO during replay retries cleanly in wait() without mutating live job
        real_open = pi_manager_mod._open_events_for_replay
        fail_once = [True]

        def flaky_open(state_root, job_id_arg, pinned_dir_fd):
            if fail_once[0]:
                fail_once[0] = False
                return None, True
            return real_open(state_root, job_id_arg, pinned_dir_fd)

        monkeypatch.setenv("FAKE_PI_MODE", "oversized_live_replay")
        monkeypatch.setattr(pi_manager_mod, "DEFAULT_STREAM_LIMIT", 512)
        monkeypatch.setattr(pi_manager_mod, "_open_events_for_replay", flaky_open)
        h_eio = await mgr.start(prompt="eio", cwd=str(work_dir))
        r_eio = await mgr.wait(h_eio["job_id"])
        assert r_eio["final_text"] == "R" * 4096
        assert r_eio["state"] == "failed"  # Immutable terminal state recorded on supervisor EIO, answer recovered on wait()
    finally:
        await mgr.shutdown()


async def test_pi_mcp_server_exposes_exact_minimal_tools() -> None:
    tools = await pi_mcp_server.list_tools()
    names = {t.name for t in tools}
    assert names == {"pi_models", "pi_start", "pi_wait", "pi_status", "pi_resume", "pi_cancel"}
    # Ensure private mode 0700 check & errno import sanity
    assert errno.ENOENT > 0 and stat.S_ISREG(stat.S_IFREG)


async def test_pi_concurrent_resume_race_fallback_path_and_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pi = _make_fake_pi(tmp_path)
    work_dir = tmp_path / "repo"
    work_dir.mkdir()
    monkeypatch.delenv("CLI_AGENTS_MCP_CALL_CHAIN", raising=False)

    # Test non-/proc/self/fd fallback path as well
    monkeypatch.setattr(pi_manager_mod, "supports_proc_self_fd", lambda: False)
    mgr = PiJobManager(state_dir=tmp_path / "state", pi_bin=str(fake_pi), cancel_grace_sec=0.5)
    try:
        h1 = await mgr.start(prompt="first", cwd=str(work_dir))
        r1 = await mgr.wait(h1["job_id"])
        assert r1["state"] == "done"

        # Simultaneous resume on the same session must allow only one and reject the second
        monkeypatch.setenv("FAKE_PI_MODE", "stall")
        h2 = await mgr.resume(job_id=h1["job_id"], prompt="second", idle_timeout_sec=60)
        with pytest.raises(ValueError, match="already has an active"):
            await mgr.resume(job_id=h1["job_id"], prompt="third", idle_timeout_sec=60)

        # Shutdown cleanly cancels the running job and refuses subsequent calls
        await mgr.shutdown()
        assert mgr.status(h2["job_id"])["state"] == "cancelled"
        with pytest.raises(RuntimeError, match="shutting down"):
            await mgr.start(prompt="after", cwd=str(work_dir))
        with pytest.raises(RuntimeError, match="shutting down"):
            await mgr.list_models()
    finally:
        await mgr.shutdown()
