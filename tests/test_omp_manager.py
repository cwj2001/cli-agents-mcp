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

from cli_agents_mcp.omp import manager as omp_manager_mod
from cli_agents_mcp.omp.manager import OmpJobManager
from cli_agents_mcp.runtime import (
    JOB_ENV_VAR,
    STATE_ENV_VAR,
    binary_bin_dirs,
    build_child_env,
    get_proc_start_time,
    is_pgid_alive,
    resolve_binary,
    state_id_from_fd,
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
elif "MODE=OVERSIZED_THEN_FINAL" in prompt:
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "EARLY_INTERMEDIATE"}}]}},
    }})
    emit({{
        "type": "tool_execution_end",
        "toolCallId": "huge1",
        "toolName": "bash",
        "result": {{"content": [{{"type": "text", "text": "B" * 4000}}]}},
    }})
    final = "FINAL_LIVE_ANSWER_MUST_SURVIVE"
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

    # Orphaned child with verified launch provenance (CLI_AGENTS_MCP_JOB_ID + CLI_AGENTS_MCP_STATE_ID)
    # is reported as orphaned, cancel() kills it AND durably persists state="cancelled".
    orph_id = "omp-deadbeef04"
    orph_env = dict(os.environ)
    orph_env[JOB_ENV_VAR] = orph_id
    orph_env[STATE_ENV_VAR] = state_id_from_fd(mgr._state_root_fd) or ""
    orphan_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=orph_env,
        start_new_session=True,
    )
    try:
        orphan_start = get_proc_start_time(orphan_proc.pid)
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
                    "launch_provenance": "env",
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
        assert cancel_res["terminated"] is True
        assert cancel_res["persisted"] is True
        orphan_proc.wait(timeout=3.0)
        # Durable persistence: subsequent status() reports cancelled, NOT failed
        assert mgr.status(orph_id)["state"] == "cancelled"
    finally:
        if orphan_proc.poll() is None:
            orphan_proc.kill()
            orphan_proc.wait()

    # Forged meta.json pointing to an unrelated same-user process (even with real PID & real start time!)
    # MUST NOT signal that process (missing trusted env launch provenance).
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    try:
        real_start = get_proc_start_time(unrelated.pid)
        forged_id = "omp-deadbeef05"
        forged_dir = existing_root / forged_id
        forged_dir.mkdir(parents=True)
        (forged_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": forged_id,
                    "session_id": "forged-sid",
                    "session_dir": str(forged_dir / "session"),
                    "state": "running",
                    "terminated": False,
                    "pid": unrelated.pid,
                    "proc_start_time": real_start,
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                    "events_path": str(forged_dir / "events.jsonl"),
                    "final_text_path": str(forged_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        assert mgr.status(forged_id)["state"] == "failed"
        await mgr.cancel(forged_id)
        assert unrelated.poll() is None  # Unrelated same-user process completely untouched!

        # Legacy pre-upgrade record (no proc_start_time / no launch_provenance) with live PGID:
        # must report orphaned_unverified, block resume/wait, and REFUSE automatic signal!
        legacy_id = "omp-deadbeef08"
        legacy_dir = existing_root / legacy_id
        (legacy_dir / "session").mkdir(parents=True)
        (legacy_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": legacy_id,
                    "session_id": "legacy-sid",
                    "session_dir": str(legacy_dir / "session"),
                    "state": "running",
                    "pid": unrelated.pid,
                    "owner_pid": 99999999,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                    "events_path": str(legacy_dir / "events.jsonl"),
                    "final_text_path": str(legacy_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        assert mgr.status(legacy_id)["state"] == "orphaned_unverified"
        with pytest.raises(RuntimeError, match="legacy/unverified"):
            await mgr.wait(legacy_id)
        with pytest.raises(ValueError, match="orphaned_unverified"):
            await mgr.resume(job_id=legacy_id, mode="restore")
        leg_cancel = await mgr.cancel(legacy_id)
        assert leg_cancel["state"] == "orphaned_unverified"
        assert leg_cancel["terminated"] is False
        assert unrelated.poll() is None  # Still untouched!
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


@pytest.mark.asyncio
async def test_round4_hardening_locks_symlink_pinned_root_orphan_resume_and_spool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_omp(tmp_path)

    # 1. Symlinked .locks must NOT chmod target directory outside state_dir
    victim = tmp_path / "victim_dir"
    victim.mkdir(mode=0o755)
    os.chmod(victim, 0o755)
    bad_root = tmp_path / "bad_state"
    bad_root.mkdir()
    (bad_root / ".locks").symlink_to(victim)
    with pytest.raises(OSError, match="symlink|non-directory"):
        OmpJobManager(state_dir=bad_root, omp_bin=str(fake))
    assert stat.S_IMODE(victim.stat().st_mode) == 0o755

    # 2. Pinned state_root_fd stays immune if state_dir is swapped with a symlink at runtime
    real_root = tmp_path / "pinned_state"
    mgr = OmpJobManager(state_dir=real_root, omp_bin=str(fake), cancel_grace_sec=0.3)
    started = await mgr.start(prompt="pinned check", cwd=str(tmp_path))
    res = await mgr.wait(started["job_id"])
    assert res["state"] == "done"

    moved_root = tmp_path / "moved_state"
    decoy_root = tmp_path / "decoy_state"
    decoy_job = decoy_root / started["job_id"]
    decoy_job.mkdir(parents=True)
    (decoy_job / "meta.json").write_text(
        json.dumps({"job_id": started["job_id"], "session_id": "DECOY", "state": "failed"}),
        encoding="utf-8",
    )
    (decoy_job / "final.txt").write_text("DECOY_TEXT", encoding="utf-8")
    real_root.rename(moved_root)
    real_root.symlink_to(decoy_root)

    # Clear in-memory cache so wait() must read from pinned dir_fd (not decoy!)
    mgr._jobs.pop(started["job_id"], None)
    pinned_res = await mgr.wait(started["job_id"])
    assert pinned_res["state"] == "done"
    assert "DECOY_TEXT" not in pinned_res["final_text"]
    assert "ECHO:pinned check" in pinned_res["final_text"]
    await mgr.shutdown()

    # 3. Orphaned follow-up blocks resuming completed parent even after server crash releases flock
    state3 = tmp_path / "state3"
    mgr3 = OmpJobManager(state_dir=state3, omp_bin=str(fake), cancel_grace_sec=0.3)
    parent = await mgr3.start(prompt="parent run", cwd=str(tmp_path))
    await mgr3.wait(parent["job_id"])
    sid = parent["session_id"]

    # Simulate an orphaned follow-up job on the same session whose owner server crashed
    followup_id = "omp-feedface01"
    f_env = dict(os.environ)
    f_env[JOB_ENV_VAR] = followup_id
    f_env[STATE_ENV_VAR] = state_id_from_fd(mgr3._state_root_fd) or ""
    f_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=f_env,
        start_new_session=True,
    )
    try:
        f_dir = state3 / followup_id
        f_dir.mkdir(parents=True)
        (f_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": followup_id,
                    "parent_job_id": parent["job_id"],
                    "session_id": sid,
                    "session_dir": str(state3 / parent["job_id"] / "session"),
                    "state": "running",
                    "terminated": False,
                    "pid": f_proc.pid,
                    "proc_start_time": get_proc_start_time(f_proc.pid),
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                    "events_path": str(f_dir / "events.jsonl"),
                    "final_text_path": str(f_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="active or orphaned job"):
            await mgr3.resume(job_id=parent["job_id"], mode="continue", prompt="overlapping!")

        # 4. Surviving orphan (e.g. PermissionError) MUST NOT persist terminated=True
        async def fake_still_alive(*args, **kwargs):
            return "still_alive", [f_proc.pid]

        monkeypatch.setattr(omp_manager_mod, "terminate_verified_orphan_group", fake_still_alive)
        fail_cancel = await mgr3.cancel(followup_id)
        assert fail_cancel["state"] == "orphaned"
        assert fail_cancel["terminated"] is False
        assert json.loads((f_dir / "meta.json").read_text())["terminated"] is False
        monkeypatch.undo()

        # 5. Failed meta.json write on orphan cancel surfaces error AND retains cancelled state for retry
        real_write_json = omp_manager_mod.atomic_write_artifact_json

        def failing_write_json(dir_fd, filename, data):
            raise OSError("No space left on device")

        monkeypatch.setattr(omp_manager_mod, "atomic_write_artifact_json", failing_write_json)
        unpersisted = await mgr3.cancel(followup_id)
        f_proc.wait(timeout=3.0)
        assert unpersisted["state"] == "cancelled"
        assert unpersisted["terminated"] is True
        assert unpersisted["persisted"] is False
        assert "No space left on device" in unpersisted["error"]
        # Subsequent status still sees retained cancelled state instead of flipping to failed
        assert mgr3.status(followup_id)["state"] == "cancelled"

        # When volume recovers, next lookup lazily persists meta.json
        monkeypatch.setattr(omp_manager_mod, "atomic_write_artifact_json", real_write_json)
        assert mgr3.status(followup_id)["state"] == "cancelled"
        assert json.loads((f_dir / "meta.json").read_text())["state"] == "cancelled"
        assert followup_id not in mgr3._unpersisted_orphan_meta
    finally:
        if f_proc.poll() is None:
            f_proc.kill()
            f_proc.wait()

    # 6. Cache eviction retains job when final.txt failed to persist (never discards only answer)
    monkeypatch.setattr(omp_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)
    real_write_text = omp_manager_mod.atomic_write_artifact_text

    def fail_final_txt(dir_fd, filename, content):
        if filename == "final.txt":
            raise OSError("Disk quota exceeded")
        return real_write_text(dir_fd, filename, content)

    monkeypatch.setattr(omp_manager_mod, "atomic_write_artifact_text", fail_final_txt)
    unsaved = await mgr3.start(prompt="keep me in cache", cwd=str(tmp_path))
    u_res = await mgr3.wait(unsaved["job_id"])
    assert "ECHO:keep me in cache" in u_res["final_text"]
    monkeypatch.setattr(omp_manager_mod, "atomic_write_artifact_text", real_write_text)
    for i in range(3):
        j = await mgr3.start(prompt=f"rollover {i}", cwd=str(tmp_path))
        await mgr3.wait(j["job_id"])
    # unsaved MUST remain cached so a second wait() still returns its answer
    assert unsaved["job_id"] in mgr3._jobs
    assert "ECHO:keep me in cache" in (await mgr3.wait(unsaved["job_id"]))["final_text"]

    # 7. Oversized tool output + incomplete spool MUST NOT overwrite the live final answer
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    real_open_append = omp_manager_mod.open_artifact_append

    class _PartialSpool:
        def __init__(self, inner):
            self._inner = inner
            self._written = 0

        def write(self, data: bytes) -> int:
            if self._written > 600:
                raise OSError("No space left on device")
            self._written += len(data)
            return self._inner.write(data)

        def flush(self) -> None:
            self._inner.flush()

        def close(self) -> None:
            self._inner.close()

    def failing_spool(dir_fd, filename):
        f = real_open_append(dir_fd, filename)
        if filename == "events.jsonl" and f is not None:
            return _PartialSpool(f)
        return f

    monkeypatch.setattr(omp_manager_mod, "open_artifact_append", failing_spool)
    ov = await mgr3.start(prompt="MODE=OVERSIZED_THEN_FINAL", cwd=str(tmp_path))
    ov_res = await mgr3.wait(ov["job_id"])
    assert ov_res["state"] == "done"
    assert ov_res["final_text"] == "FINAL_LIVE_ANSWER_MUST_SURVIVE"
    monkeypatch.undo()

    # 8. PGID reuse with dead new leader + live unrelated child MUST NOT signal unrelated child
    pgid_launcher = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); print(p.pid, flush=True)",
        ],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    child_pid = int(pgid_launcher.stdout.readline().decode().strip())
    reused_pgid = pgid_launcher.pid
    pgid_launcher.wait(timeout=3.0)
    try:
        reused_id = "omp-deadbeef19"
        reused_dir = state3 / reused_id
        reused_dir.mkdir(parents=True)
        (reused_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": reused_id,
                    "session_id": "reused-pgid-sid",
                    "session_dir": str(reused_dir / "session"),
                    "state": "running",
                    "terminated": False,
                    "pid": reused_pgid,
                    "proc_start_time": 1,  # older than unrelated child in reused PGID!
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                    "events_path": str(reused_dir / "events.jsonl"),
                    "final_text_path": str(reused_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        assert mgr3.status(reused_id)["state"] == "failed"
        await mgr3.cancel(reused_id)
        # Unrelated descendant in reused PGID MUST still be alive!
        os.kill(child_pid, 0)
    finally:
        try:
            os.kill(child_pid, 9)
        except OSError:
            pass

    await mgr3.shutdown()
