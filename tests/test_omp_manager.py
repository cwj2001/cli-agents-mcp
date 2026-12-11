"""Async tests for OmpJobManager using a deterministic fake omp binary."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from cli_agents_mcp.omp.manager import OmpJobManager


def _make_fake_omp(tmp_path: Path) -> Path:
    script = tmp_path / "fake_omp.py"
    script.write_text(
        f"""#!{sys.executable}
import json, os, sys, time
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

if "MODE=STALL" in prompt:
    emit({{"type": "message_update", "assistantMessageEvent": {{"type": "thinking_start"}}}})
    time.sleep(30)
    sys.exit(0)

if "MODE=SLOW_ALIVE" in prompt:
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
    final = "RESTORED_OK:" + get_opt("--restore")
elif "--resume" in args:
    final = "RESUMED_OK:" + prompt
else:
    emit({{"type": "tool_execution_start", "toolCallId": "t1", "toolName": "edit", "args": {{"path": "demo.py"}}}})
    time.sleep(0.1)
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


@pytest.mark.asyncio
async def test_start_wait_idle_restore_by_mtime_and_dead_pid_persist(tmp_path: Path) -> None:
    fake = _make_fake_omp(tmp_path)
    mgr = OmpJobManager(
        state_dir=tmp_path / "state",
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=1.0,
    )

    started = await mgr.start(
        prompt="hello world",
        cwd=str(tmp_path),
        model="openai-codex/gpt-6.2-sol",
        thinking="xhigh",
    )
    job_id = started["job_id"]
    sid = started["session_id"]

    res = await mgr.wait(job_id)
    assert res["state"] == "done"
    assert res["touched_files"] == ["demo.py"]
    assert "--thinking xhigh" in res["final_text"]

    # Create two matching session files where lexicographically earlier name has NEWER mtime
    import time

    now_ts = time.time()
    session_dir = tmp_path / "state" / job_id / "session"
    older = session_dir / f"zzzz_{sid}.jsonl"
    newer = session_dir / f"aaaa_{sid}.jsonl"
    older.write_text("{}\n")
    newer.write_text("{}\n")
    os.utime(older, (now_ts + 10, now_ts + 10))
    os.utime(newer, (now_ts + 20, now_ts + 20))

    restored = await mgr.resume(job_id=job_id, mode="restore")
    restored_res = await mgr.wait(restored["job_id"])
    assert restored_res["state"] == "done"
    assert restored_res["final_text"].endswith(f"aaaa_{sid}.jsonl")

    # Verify stale running meta.json with dead PID is reconciled AND persisted back to disk
    dead_dir = tmp_path / "state" / "omp-deadbeef01"
    dead_dir.mkdir(parents=True)
    meta_path = dead_dir / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "job_id": "omp-deadbeef01",
                "session_id": "dead-sid",
                "session_dir": str(dead_dir / "session"),
                "state": "running",
                "pid": 99999999,
                "cwd": str(tmp_path),
                "telemetry": {},
                "events_path": str(dead_dir / "events.jsonl"),
                "final_text_path": str(dead_dir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    st = mgr.status("omp-deadbeef01")
    assert st["state"] == "failed"
    persisted = json.loads(meta_path.read_text(encoding="utf-8"))
    assert persisted["state"] == "failed"

    # Idle-timeout kills stalled, keeps alive running
    stalled = await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=1)
    assert (await mgr.wait(stalled["job_id"]))["state"] == "stalled"

    alive = await mgr.start(prompt="MODE=SLOW_ALIVE", cwd=str(tmp_path), idle_timeout_sec=1)
    alive_res = await mgr.wait(alive["job_id"])
    assert alive_res["state"] == "done"
    assert alive_res["final_text"] == "ALIVE_COMPLETED"

    # Oversized line, cancel, cost limit, failure
    huge = await mgr.start(prompt="MODE=HUGE_LINE", cwd=str(tmp_path))
    assert (await mgr.wait(huge["job_id"]))["final_text"] == "HUGE_OK"

    running = await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=60)
    await asyncio.sleep(0.15)
    assert (await mgr.cancel(running["job_id"]))["state"] == "cancelled"

    cost = await mgr.start(prompt="MODE=COST_LIMIT", cwd=str(tmp_path), max_cost_usd=0.5)
    assert (await mgr.wait(cost["job_id"]))["state"] == "cost_limit"

    fail = await mgr.start(prompt="MODE=FAIL", cwd=str(tmp_path))
    fail_res = await mgr.wait(fail["job_id"])
    assert fail_res["state"] == "failed"
    assert "provider error" in (fail_res.get("error") or "")

    await mgr.shutdown()
