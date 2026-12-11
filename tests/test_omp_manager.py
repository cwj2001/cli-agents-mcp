"""Async tests for OmpJobManager using a deterministic fake omp binary."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from cli_agents_mcp.omp.manager import OmpJobManager
from cli_agents_mcp.runtime import build_child_env, resolve_binary


def _make_fake_omp(tmp_path: Path, name: str = "fake_omp.py") -> Path:
    script = tmp_path / name
    script.write_text(
        f"""#!{sys.executable}
import json, os, signal, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

if args and args[0] == "models":
    emit({{
        "models": [
            {{"provider": "openai-codex", "id": "gpt-6.2-sol", "selector": "openai-codex/gpt-6.2-sol", "name": "GPT 6.2 Sol", "thinking": ["low", "high", "xhigh"], "contextWindow": 922000, "maxTokens": 128000}},
            {{"provider": "cliproxy", "id": "claude-opus-5", "selector": "cliproxy/claude-opus-5", "name": "Claude Opus 5", "thinking": ["low", "high"], "contextWindow": 1000000, "maxTokens": 8192}},
        ]
    }})
    sys.exit(0)

if args and args[0] == "config":
    emit({{
        "modelRoles": {{"value": {{"slow": "openai-codex/gpt-6.2-sol:xhigh"}}}},
        "defaultThinkingLevel": {{"value": "auto"}},
    }})
    sys.exit(0)

def get_opt(flag):
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args):
            return args[i + 1]
    return None

session_dir = get_opt("--session-dir")
sid = get_opt("--session-id") or get_opt("--resume") or "restored-sid"
model = get_opt("--model") or "openai-codex/gpt-6.2-sol"
prompt = sys.stdin.read() if not sys.stdin.isatty() else ""

if session_dir and "--restore" not in args:
    sfile = Path(session_dir) / f"2026-12-11T00-00-00Z_{{sid}}.jsonl"
    sfile.write_text(json.dumps({{"argv": args, "prompt": prompt}}) + "\\n")

emit({{"type": "session", "version": 3, "id": sid, "cwd": os.getcwd()}})
emit({{"type": "agent_start"}})
emit({{"type": "turn_start"}})
emit({{"type": "message_start", "message": {{"role": "assistant", "provider": "openai-codex", "model": model}}}})

if "MODE=IGNORE_SIGTERM" in prompt:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    emit({{"type": "message_update", "assistantMessageEvent": {{"type": "thinking_start"}}}})
    time.sleep(30)
    sys.exit(0)

if "MODE=STALL" in prompt:
    emit({{"type": "message_update", "assistantMessageEvent": {{"type": "thinking_start"}}}})
    time.sleep(30)
    sys.exit(0)

if "MODE=CR_STDERR" in prompt:
    # Emits carriage-return progress without newlines every 0.25s for 1.25s
    for i in range(5):
        sys.stderr.write(f"\\rstep {{i}}/5")
        sys.stderr.flush()
        time.sleep(0.25)
    final = "CR_ALIVE_OK"
elif "MODE=LEAK_CHILD" in prompt:
    # Spawns a descendant inheriting stdout/stderr, then leader exits immediately
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    final = "LEAK_CLEANED"
elif "MODE=SLOW_ALIVE" in prompt:
    for _ in range(5):
        emit({{"type": "message_update", "assistantMessageEvent": {{"type": "thinking_delta"}}}})
        time.sleep(0.25)
    final = "ALIVE_COMPLETED"
elif "MODE=HUGE_LINE" in prompt:
    big = "X" * 200_000
    emit({{"type": "tool_execution_start", "toolCallId": "big1", "toolName": "bash", "args": {{"command": "echo big"}}}})
    emit({{"type": "tool_execution_end", "toolCallId": "big1", "toolName": "bash", "result": {{"content": [{{"type": "text", "text": big}}]}}}})
    final = "HUGE_OK"
elif "MODE=COST_LIMIT" in prompt:
    sys.exit(3)
elif "MODE=FAIL" in prompt:
    sys.stderr.write("boom: provider error\\n")
    sys.stderr.flush()
    sys.exit(2)
elif "--restore" in args:
    final = "RESTORED_OK:" + get_opt("--restore") + "|ARGV:" + " ".join(args)
elif "--resume" in args:
    final = "RESUMED_OK:" + prompt + "|ARGV:" + " ".join(args)
else:
    emit({{"type": "tool_execution_start", "toolCallId": "t1", "toolName": "edit", "args": {{"path": "demo.py"}}}})
    time.sleep(0.05)
    emit({{"type": "tool_execution_end", "toolCallId": "t1", "toolName": "edit", "isError": False}})
    final = "ECHO:" + prompt + "|ARGV:" + " ".join(args)

emit({{
    "type": "message_end",
    "message": {{
        "role": "assistant",
        "model": model,
        "provider": "openai-codex",
        "stopReason": "stop",
        "usage": {{"input": 100, "output": 20, "cacheRead": 10, "totalTokens": 130, "cost": {{"total": 0.001}}}},
        "content": [{{"type": "text", "text": final}}],
    }},
}})
emit({{"type": "turn_end"}})
emit({{
    "type": "agent_end",
    "isTerminal": True,
    "messages": [{{"role": "assistant", "content": [{{"type": "text", "text": final}}]}}],
}})
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


@pytest.mark.asyncio
async def test_models_listing_and_filtering(tmp_path: Path) -> None:
    fake = _make_fake_omp(tmp_path)
    mgr = OmpJobManager(state_dir=tmp_path / "state", omp_bin=str(fake))

    all_res = await mgr.list_models()
    assert all_res["total_matched"] == 2
    assert all_res["configured"]["modelRoles"]["slow"] == "openai-codex/gpt-6.2-sol:xhigh"

    filtered = await mgr.list_models(query="gpt-6.2", provider="openai-codex")
    assert filtered["total_matched"] == 1
    assert filtered["models"][0]["selector"] == "openai-codex/gpt-6.2-sol"


def test_bare_override_never_prepends_dot_to_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    real_cli = _make_fake_omp(bin_dir, name="myomp")

    monkeypatch.setenv("PATH", str(bin_dir))
    resolved = resolve_binary("omp", explicit="myomp")
    assert Path(resolved) == real_cli.resolve()
    assert Path(resolved).is_absolute()

    env = build_child_env((".", "", "relative/dir", str(bin_dir)))
    parts = env["PATH"].split(os.pathsep)
    assert "." not in parts
    assert "relative/dir" not in parts
    assert str(bin_dir) in parts


@pytest.mark.asyncio
async def test_start_wait_readonly_profile_restore_and_security(tmp_path: Path) -> None:
    fake = _make_fake_omp(tmp_path)
    mgr = OmpJobManager(
        state_dir=tmp_path / "state",
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.5,
        reader_eof_grace_sec=0.4,
    )

    # read_only passes --no-tools --tools read,grep,glob and --cwd, and preserves profile on resume
    started = await mgr.start(
        prompt="hello world",
        cwd=str(tmp_path),
        model="openai-codex/gpt-6.2-sol",
        thinking="xhigh",
        read_only=True,
        profile="workprof",
    )
    job_id = started["job_id"]
    sid = started["session_id"]

    # Directory created with mode 0700
    job_dir = tmp_path / "state" / job_id
    assert stat.S_IMODE(job_dir.stat().st_mode) == 0o700

    res = await mgr.wait(job_id)
    assert res["state"] == "done"
    assert "--no-tools --tools read,grep,glob" in res["final_text"]
    assert f"--cwd {tmp_path.resolve()}" in res["final_text"]
    assert "--profile workprof" in res["final_text"]

    # Resume preserves profile and picks newest session file by mtime
    now_ts = time.time()
    session_dir = job_dir / "session"
    older = session_dir / f"zzzz_{sid}.jsonl"
    newer = session_dir / f"aaaa_{sid}.jsonl"
    older.write_text("{}\n")
    newer.write_text("{}\n")
    os.utime(older, (now_ts + 10, now_ts + 10))
    os.utime(newer, (now_ts + 20, now_ts + 20))

    restored = await mgr.resume(job_id=job_id, mode="restore")
    restored_res = await mgr.wait(restored["job_id"])
    assert restored_res["state"] == "done"
    assert f"aaaa_{sid}.jsonl" in restored_res["final_text"]
    assert "--profile workprof" in restored_res["final_text"]

    # Path traversal job_id rejected
    with pytest.raises(ValueError, match="Invalid job_id"):
        mgr.status("../outside")
    with pytest.raises(ValueError, match="Invalid job_id"):
        await mgr.wait("/etc/passwd")

    # Poisoned final_text_path in meta.json is ignored by wait()
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")
    poison_id = "omp-deadbeef01"
    poison_dir = tmp_path / "state" / poison_id
    poison_dir.mkdir(parents=True)
    (poison_dir / "final.txt").write_text("SAFE_OUTPUT", encoding="utf-8")
    (poison_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": poison_id,
                "session_id": "s1",
                "session_dir": str(poison_dir / "session"),
                "state": "done",
                "pid": 99999999,
                "owner_pid": 99999999,
                "cwd": str(tmp_path),
                "telemetry": {},
                "events_path": str(poison_dir / "events.jsonl"),
                "final_text_path": str(secret_file),
            }
        ),
        encoding="utf-8",
    )
    poison_res = await mgr.wait(poison_id)
    assert poison_res["final_text"] == "SAFE_OUTPUT"

    # Crash recovery recovers text from events.jsonl when final.txt is absent
    crash_id = "omp-deadbeef02"
    crash_dir = tmp_path / "state" / crash_id
    crash_dir.mkdir(parents=True)
    (crash_dir / "events.jsonl").write_text(
        json.dumps(
            {
                "type": "agent_end",
                "isTerminal": True,
                "messages": [{"role": "assistant", "content": [{"type": "text", "text": "RECOVERED_FROM_LOG"}]}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    crash_meta = crash_dir / "meta.json"
    crash_meta.write_text(
        json.dumps(
            {
                "job_id": crash_id,
                "session_id": "dead-sid",
                "session_dir": str(crash_dir / "session"),
                "state": "running",
                "pid": 99999999,
                "owner_pid": 99999999,
                "cwd": str(tmp_path),
                "telemetry": {},
                "events_path": str(crash_dir / "events.jsonl"),
                "final_text_path": str(crash_dir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    crash_res = await mgr.wait(crash_id)
    assert crash_res["state"] == "failed"
    assert crash_res["final_text"] == "RECOVERED_FROM_LOG"
    assert json.loads(crash_meta.read_text(encoding="utf-8"))["state"] == "failed"

    # Cross-server live job owned by alive owner_pid is NOT overwritten and wait() raises clearly
    other_id = "omp-deadbeef03"
    other_dir = tmp_path / "state" / other_id
    other_dir.mkdir(parents=True)
    (other_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": other_id,
                "session_id": "other-sid",
                "session_dir": str(other_dir / "session"),
                "state": "running",
                "pid": 99999999,
                "owner_pid": os.getpid(),  # owner still alive
                "cwd": str(tmp_path),
                "telemetry": {},
                "events_path": str(other_dir / "events.jsonl"),
                "final_text_path": str(other_dir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    assert mgr.status(other_id)["state"] == "running"
    with pytest.raises(RuntimeError, match="another server instance"):
        await mgr.wait(other_id)

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_liveness_cr_stderr_leaked_child_cancel_escalation_and_concurrent_resume(tmp_path: Path) -> None:
    fake = _make_fake_omp(tmp_path)
    mgr = OmpJobManager(
        state_dir=tmp_path / "state",
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.4,
        reader_eof_grace_sec=0.3,
    )

    # 1. Surviving descendant holding stdout open after leader exits does NOT hang wait()
    leak = await mgr.start(prompt="MODE=LEAK_CHILD", cwd=str(tmp_path))
    leak_res = await asyncio.wait_for(mgr.wait(leak["job_id"]), timeout=5.0)
    assert leak_res["state"] == "done"
    assert leak_res["final_text"] == "LEAK_CLEANED"

    # 2. Carriage-return stderr progress without newlines refreshes activity and does NOT stall
    cr = await mgr.start(prompt="MODE=CR_STDERR", cwd=str(tmp_path), idle_timeout_sec=1)
    cr_res = await mgr.wait(cr["job_id"])
    assert cr_res["state"] == "done"
    assert cr_res["final_text"] == "CR_ALIVE_OK"

    # 3. Idle timeout kills stalled job; streaming job survives
    stalled = await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=1)
    assert (await mgr.wait(stalled["job_id"]))["state"] == "stalled"

    alive = await mgr.start(prompt="MODE=SLOW_ALIVE", cwd=str(tmp_path), idle_timeout_sec=1)
    assert (await mgr.wait(alive["job_id"]))["final_text"] == "ALIVE_COMPLETED"

    # 4. Concurrent resume on the same session_id is blocked
    first_follow = await mgr.resume(job_id=alive["job_id"], mode="continue", prompt="MODE=STALL", idle_timeout_sec=60)
    await asyncio.sleep(0.1)
    with pytest.raises(ValueError, match="already has a running job"):
        await mgr.resume(job_id=alive["job_id"], mode="continue", prompt="second")
    await mgr.cancel(first_follow["job_id"])

    # 5. Cancelling a cancel() call mid-grace-period on SIGTERM-ignoring child still escalates to SIGKILL
    stubborn = await mgr.start(prompt="MODE=IGNORE_SIGTERM", cwd=str(tmp_path), idle_timeout_sec=60)
    await asyncio.sleep(0.15)
    cancel_req = asyncio.create_task(mgr.cancel(stubborn["job_id"]))
    await asyncio.sleep(0.05)
    cancel_req.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_req
    # shutdown() waits for the manager-owned termination task to finish SIGKILL
    await asyncio.wait_for(mgr.shutdown(), timeout=5.0)
    assert mgr.status(stubborn["job_id"])["state"] == "cancelled"

    # 6. Oversized line, cost limit, failure
    huge = await mgr.start(prompt="MODE=HUGE_LINE", cwd=str(tmp_path))
    assert (await mgr.wait(huge["job_id"]))["final_text"] == "HUGE_OK"

    cost = await mgr.start(prompt="MODE=COST_LIMIT", cwd=str(tmp_path), max_cost_usd=0.5)
    assert (await mgr.wait(cost["job_id"]))["state"] == "cost_limit"

    fail = await mgr.start(prompt="MODE=FAIL", cwd=str(tmp_path))
    fail_res = await mgr.wait(fail["job_id"])
    assert fail_res["state"] == "failed"
    assert "provider error" in (fail_res.get("error") or "")

    await mgr.shutdown()
