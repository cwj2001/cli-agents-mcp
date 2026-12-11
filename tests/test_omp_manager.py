"""Async tests for OmpJobManager using a deterministic fake omp binary."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from cli_agents_mcp.omp.manager import OmpJobManager
from cli_agents_mcp.runtime import (
    binary_bin_dirs,
    build_child_env,
    get_proc_start_time,
    is_pgid_alive,
    resolve_binary,
)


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

if session_dir:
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
    for i in range(5):
        sys.stderr.write(f"\\rstep {{i}}/5")
        sys.stderr.flush()
        time.sleep(0.25)
    final = "CR_ALIVE_OK"
elif "MODE=LEAK_CHILD" in prompt:
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    final = "LEAK_CLEANED"
elif "MODE=BG_CLOSED_STDIO" in prompt:
    # Descendant in same process group redirects stdio to DEVNULL
    subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    final = "BG_CLEANED"
elif "MODE=SLOW_PROGRESS" in prompt:
    for i in range(5):
        emit({{"type": "tool_execution_start", "toolCallId": f"s{{i}}", "toolName": "read", "args": {{"path": f"f{{i}}.py"}}}})
        emit({{"type": "tool_execution_end", "toolCallId": f"s{{i}}", "toolName": "read", "isError": False}})
    final = "FINAL_NOT_LOST"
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


def test_symlink_launcher_preserved_and_dot_never_prepended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_dir = tmp_path / "lib"
    bin_dir = tmp_path / "bin"
    lib_dir.mkdir()
    bin_dir.mkdir()
    target = _make_fake_omp(lib_dir, name="real_cli.js")
    link = bin_dir / "mycli"
    link.symlink_to(target)

    monkeypatch.setenv("PATH", str(bin_dir))
    resolved = resolve_binary("mycli", explicit="mycli")
    # Must preserve the symlink launcher path so bin_dir (where node lives) is added to PATH
    assert Path(resolved) == link
    dirs = binary_bin_dirs(resolved)
    assert str(bin_dir) == dirs[0]

    env = build_child_env((".", "", "relative/dir", *dirs))
    parts = env["PATH"].split(os.pathsep)
    assert "." not in parts
    assert "relative/dir" not in parts
    assert str(bin_dir) in parts


@pytest.mark.asyncio
async def test_start_resume_add_dirs_symlinks_readonly_meta_and_orphans(tmp_path: Path) -> None:
    fake = _make_fake_omp(tmp_path)
    existing_root = tmp_path / "shared_root"
    existing_root.mkdir(mode=0o755)
    os.chmod(existing_root, 0o755)
    extra_dir = tmp_path / "extra_ws"
    extra_dir.mkdir()

    mgr = OmpJobManager(
        state_dir=existing_root,
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.5,
        reader_eof_grace_sec=0.4,
    )
    # Existing state_dir root permissions must NOT be clobbered
    assert stat.S_IMODE(existing_root.stat().st_mode) == 0o755

    started = await mgr.start(
        prompt="hello world",
        cwd=str(tmp_path),
        model="openai-codex/gpt-6.2-sol",
        thinking="xhigh",
        read_only=True,
        profile="workprof",
        add_dirs=[str(extra_dir)],
    )
    job_id = started["job_id"]
    job_dir = existing_root / job_id
    assert stat.S_IMODE(job_dir.stat().st_mode) == 0o700

    res = await mgr.wait(job_id)
    assert res["state"] == "done"
    assert "--no-tools --tools read,grep,glob" in res["final_text"]
    assert f"--add-dir {extra_dir}" in res["final_text"]
    assert "--profile workprof" in res["final_text"]

    # mode="restore" uses non-interactive --resume with default prompt, preserving profile & add_dirs
    restored = await mgr.resume(job_id=job_id, mode="restore")
    restored_res = await mgr.wait(restored["job_id"])
    assert restored_res["state"] == "done"
    assert "--restore" not in restored_res["final_text"]
    assert "--resume" in restored_res["final_text"]
    assert "--profile workprof" in restored_res["final_text"]
    assert f"--add-dir {extra_dir}" in restored_res["final_text"]

    # Symlinked final.txt is refused (never leaks target file)
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")
    sym_id = "omp-deadbeef01"
    sym_dir = existing_root / sym_id
    sym_dir.mkdir(parents=True)
    (sym_dir / "final.txt").symlink_to(secret_file)
    (sym_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": sym_id,
                "session_id": "s1",
                "session_dir": str(sym_dir / "session"),
                "state": "done",
                "pid": 99999999,
                "owner_pid": 99999999,
                "cwd": str(tmp_path),
                "telemetry": {},
                "events_path": str(sym_dir / "events.jsonl"),
                "final_text_path": str(sym_dir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    sym_res = await mgr.wait(sym_id)
    assert "TOP_SECRET" not in sym_res["final_text"]

    # Disk reconciliation is READ-ONLY (never mutates meta.json from non-owner)
    crash_id = "omp-deadbeef02"
    crash_dir = existing_root / crash_id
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
    assert json.loads(crash_meta.read_text(encoding="utf-8"))["state"] == "running"

    # Orphaned child (dead owner_pid, verified alive child pid) is reported as orphaned,
    # cancel() kills it AND durably persists state="cancelled".
    orphan_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    try:
        orphan_start = get_proc_start_time(orphan_proc.pid)
        orph_id = "omp-deadbeef04"
        orph_dir = existing_root / orph_id
        orph_dir.mkdir(parents=True)
        (orph_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": orph_id,
                    "session_id": "orph-sid",
                    "session_dir": str(orph_dir / "session"),
                    "state": "cancelled",  # even mid-termination crash (terminated=False) is caught!
                    "terminated": False,
                    "pid": orphan_proc.pid,
                    "proc_start_time": orphan_start,
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                    "events_path": str(orph_dir / "events.jsonl"),
                    "final_text_path": str(orph_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        assert mgr.status(orph_id)["state"] == "orphaned"
        with pytest.raises(RuntimeError, match="orphaned"):
            await mgr.wait(orph_id)
        cancel_res = await mgr.cancel(orph_id)
        assert cancel_res["state"] == "cancelled"
        orphan_proc.wait(timeout=3.0)
        # Durable persistence: subsequent status() reports cancelled, NOT failed
        assert mgr.status(orph_id)["state"] == "cancelled"
    finally:
        if orphan_proc.poll() is None:
            orphan_proc.kill()
            orphan_proc.wait()

    # PID-reuse protection: mismatched proc_start_time must NOT signal unrelated live process!
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    try:
        real_start = get_proc_start_time(unrelated.pid)
        reuse_id = "omp-deadbeef05"
        reuse_dir = existing_root / reuse_id
        reuse_dir.mkdir(parents=True)
        (reuse_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": reuse_id,
                    "session_id": "reuse-sid",
                    "session_dir": str(reuse_dir / "session"),
                    "state": "running",
                    "terminated": False,
                    "pid": unrelated.pid,
                    "proc_start_time": (real_start or 100) + 99999,
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                    "events_path": str(reuse_dir / "events.jsonl"),
                    "final_text_path": str(reuse_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        assert mgr.status(reuse_id)["state"] == "failed"
        await mgr.cancel(reuse_id)
        assert unrelated.poll() is None  # Unrelated process untouched!
    finally:
        unrelated.kill()
        unrelated.wait()

    # FIFO and directory named meta.json must neither block nor leak FDs
    fifo_id = "omp-deadbeef06"
    fifo_dir = existing_root / fifo_id
    fifo_dir.mkdir(parents=True)
    os.mkfifo(fifo_dir / "meta.json")
    assert mgr.status()["jobs"] is not None  # completes without blocking on FIFO!

    dir_id = "omp-deadbeef07"
    dir_job = existing_root / dir_id
    (dir_job / "meta.json").mkdir(parents=True)
    with pytest.raises(ValueError, match="Unknown job_id"):
        mgr.status(dir_id)

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_slow_progress_decoupled_bg_cleanup_and_simultaneous_resume_race(tmp_path: Path) -> None:
    fake = _make_fake_omp(tmp_path)
    mgr = OmpJobManager(
        state_dir=tmp_path / "state",
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.4,
        reader_eof_grace_sec=0.3,
    )

    # 1. Slow progress callback MUST NOT cause final_text loss or block completion
    slow = await mgr.start(prompt="MODE=SLOW_PROGRESS", cwd=str(tmp_path))

    async def hanging_progress(seq: int, msg: str) -> None:
        await asyncio.sleep(5.0)

    slow_res = await asyncio.wait_for(mgr.wait(slow["job_id"], progress_cb=hanging_progress), timeout=5.0)
    assert slow_res["state"] == "done"
    assert slow_res["final_text"] == "FINAL_NOT_LOST"

    # 2. Background descendant that closed stdio is still terminated on job completion
    bg = await mgr.start(prompt="MODE=BG_CLOSED_STDIO", cwd=str(tmp_path))
    bg_res = await mgr.wait(bg["job_id"])
    assert bg_res["state"] == "done"
    assert bg_res["final_text"] == "BG_CLEANED"
    assert not is_pgid_alive(bg["pid"])

    # 3. Surviving descendant holding stdout open does NOT hang wait()
    leak = await mgr.start(prompt="MODE=LEAK_CHILD", cwd=str(tmp_path))
    leak_res = await asyncio.wait_for(mgr.wait(leak["job_id"]), timeout=5.0)
    assert leak_res["state"] == "done"
    assert leak_res["final_text"] == "LEAK_CLEANED"

    # 4. Simultaneous concurrent resumes (same manager AND second manager sharing state_dir)
    r1, r2 = await asyncio.gather(
        mgr.resume(job_id=slow["job_id"], mode="continue", prompt="MODE=STALL", idle_timeout_sec=60),
        mgr.resume(job_id=slow["job_id"], mode="continue", prompt="second"),
        return_exceptions=True,
    )
    successes = [r for r in (r1, r2) if isinstance(r, dict)]
    errors = [r for r in (r1, r2) if isinstance(r, ValueError)]
    assert len(successes) == 1
    assert len(errors) == 1

    mgr2 = OmpJobManager(state_dir=tmp_path / "state", omp_bin=str(fake))
    with pytest.raises(ValueError, match="already has an active job"):
        await mgr2.resume(job_id=slow["job_id"], mode="continue", prompt="cross-server")
    await mgr.cancel(successes[0]["job_id"])
    await mgr2.shutdown()

    # 5. Carriage-return stderr keeps job alive; idle timeout kills stalled
    cr = await mgr.start(prompt="MODE=CR_STDERR", cwd=str(tmp_path), idle_timeout_sec=1)
    assert (await mgr.wait(cr["job_id"]))["final_text"] == "CR_ALIVE_OK"

    stalled = await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=1)
    assert (await mgr.wait(stalled["job_id"]))["state"] == "stalled"

    # 6. Cancelling cancel() mid-grace-period on SIGTERM-ignoring child still cleans up on shutdown
    stubborn = await mgr.start(prompt="MODE=IGNORE_SIGTERM", cwd=str(tmp_path), idle_timeout_sec=60)
    await asyncio.sleep(0.15)
    cancel_req = asyncio.create_task(mgr.cancel(stubborn["job_id"]))
    await asyncio.sleep(0.05)
    cancel_req.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_req
    await asyncio.wait_for(mgr.shutdown(), timeout=5.0)
    assert mgr.status(stubborn["job_id"])["state"] == "cancelled"
