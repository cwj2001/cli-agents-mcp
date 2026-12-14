"""Comprehensive unit & hardening tests for ClaudeJobManager and claude MCP server."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cli_agents_mcp import runtime
from cli_agents_mcp.claude import manager as claude_manager_mod
from cli_agents_mcp.claude.manager import (
    DEFAULT_RESTORE_PROMPT,
    READ_ONLY_SETTINGS_JSON,
    READ_ONLY_TOOLS,
    ClaudeJobManager,
    _recover_session_id_from_events_fd,
)
from cli_agents_mcp.claude.server import mcp as claude_mcp_server

FAKE_CLAUDE_SCRIPT = r"""#!{python}
import json, os, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
mode_env = os.environ.get("FAKE_CLAUDE_MODE", "ok")

def flag_val(name):
    if name in args:
        idx = args.index(name)
        if idx + 1 < len(args):
            return args[idx + 1]
    return None

resume_sid = flag_val("--resume")
is_fork = "--fork-session" in args
model = flag_val("--model") or "claude-sonnet-5-5"
perm = flag_val("--permission-mode") or "acceptEdits"
prompt = sys.stdin.read()

record_path = os.environ.get("FAKE_CLAUDE_RECORD")
if record_path:
    Path(record_path).write_text(json.dumps({{
        "argv": args,
        "cwd": os.getcwd(),
        "prompt": prompt,
        "call_chain": os.environ.get("CLI_AGENTS_MCP_CALL_CHAIN"),
        "max_depth": os.environ.get("CLI_AGENTS_MCP_MAX_DEPTH"),
        "claudecode": os.environ.get("CLAUDECODE"),
        "entrypoint": os.environ.get("CLAUDE_CODE_ENTRYPOINT"),
        "job_id": os.environ.get("CLI_AGENTS_MCP_JOB_ID"),
        "state_id": os.environ.get("CLI_AGENTS_MCP_STATE_ID"),
    }}), encoding="utf-8")

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

if is_fork and resume_sid:
    sid = f"forked-{{resume_sid}}-{{os.getpid()}}"
elif resume_sid:
    sid = resume_sid
else:
    sid = f"claude-sess-{{os.getpid()}}"

if mode_env == "stall":
    emit({{"type": "system", "subtype": "init", "session_id": sid, "model": model, "permissionMode": perm}})
    time.sleep(30)
    sys.exit(0)

if mode_env == "slow_fork":
    emit({{"type": "system", "subtype": "init", "session_id": sid, "model": model, "permissionMode": perm}})
    time.sleep(1.2)
    emit({{"type": "result", "subtype": "success", "session_id": sid, "is_error": False, "num_turns": 1, "stop_reason": "end_turn", "result": f"forked:{{prompt.strip()}}"}})
    sys.exit(0)

if mode_env == "clear_session":
    sid1 = f"clear-old-{{os.getpid()}}"
    sid2 = f"clear-new-{{os.getpid()}}"
    emit({{"type": "system", "subtype": "init", "session_id": sid1, "model": model, "permissionMode": perm}})
    time.sleep(0.15)
    emit({{"type": "system", "subtype": "init", "session_id": sid2, "model": model, "permissionMode": perm}})
    time.sleep(0.6)
    emit({{"type": "result", "subtype": "success", "session_id": sid2, "is_error": False, "num_turns": 1, "stop_reason": "end_turn", "result": f"cleared:{{sid2}}"}})
    sys.exit(0)

if mode_env == "spawn_bg_and_wait":
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    emit({{"type": "system", "subtype": "init", "session_id": sid, "model": model, "permissionMode": perm}})
    time.sleep(30)
    sys.exit(0)

if mode_env == "budget_limit":
    emit({{"type": "system", "subtype": "init", "session_id": sid, "model": model, "permissionMode": perm}})
    emit({{"type": "result", "subtype": "error_max_budget_usd", "session_id": sid, "is_error": True, "num_turns": 2, "total_cost_usd": 1.05, "result": "Max budget exceeded"}})
    sys.exit(0)

if mode_env == "result_error":
    emit({{"type": "system", "subtype": "init", "session_id": sid, "model": model, "permissionMode": perm}})
    emit({{"type": "result", "subtype": "error_during_execution", "session_id": sid, "is_error": True, "num_turns": 1, "result": "API 401 invalid key"}})
    sys.exit(0)

if mode_env == "huge_text":
    emit({{"type": "system", "subtype": "init", "session_id": sid, "model": model, "permissionMode": perm}})
    big = "C" * 40000
    emit({{"type": "result", "subtype": "success", "session_id": sid, "is_error": False, "num_turns": 1, "stop_reason": "end_turn", "result": big}})
    sys.exit(0)

if mode_env == "oversized_live_replay":
    emit({{"type": "system", "subtype": "init", "session_id": sid, "model": model, "permissionMode": perm}})
    payload = "Q" * 4096
    emit({{"type": "result", "subtype": "success", "session_id": sid, "is_error": False, "num_turns": 1, "stop_reason": "end_turn", "result": payload}})
    sys.exit(0)

if mode_env == "nonzero":
    sys.stderr.write("claude fatal stderr\n")
    sys.exit(1)

# Normal run with subagent noise + Edit tool + final result
emit({{"type": "system", "subtype": "init", "session_id": sid, "model": model, "permissionMode": perm}})
emit({{"type": "stream_event", "session_id": sid, "parent_tool_use_id": None, "event": {{"type": "message_start", "message": {{"model": model}}}}}})
emit({{"type": "stream_event", "session_id": sid, "parent_tool_use_id": None, "event": {{"type": "content_block_start", "index": 0, "content_block": {{"type": "thinking"}}}}}})
emit({{"type": "assistant", "session_id": sid, "parent_tool_use_id": None, "message": {{"model": model, "content": [{{"type": "tool_use", "id": "tu1", "name": "Edit", "input": {{"file_path": "app.py"}}}}]}}}})
emit({{"type": "user", "session_id": sid, "message": {{"content": [{{"type": "tool_result", "tool_use_id": "tu1", "is_error": False}}]}}}})
emit({{"type": "assistant", "session_id": sid, "parent_tool_use_id": "tu_sub", "message": {{"model": "haiku", "content": [{{"type": "text", "text": "subagent text ignored"}}]}}}})
emit({{
    "type": "result",
    "subtype": "success",
    "session_id": sid,
    "is_error": False,
    "num_turns": 2,
    "stop_reason": "end_turn",
    "total_cost_usd": 0.012,
    "usage": {{"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 10, "output_tokens_details": {{"thinking_tokens": 8}}}},
    "result": f"reply:{{prompt.strip()}}",
}})
sys.exit(0)
"""


def _make_fake_claude(tmp_path: Path) -> Path:
    script = tmp_path / "fake-claude"
    script.write_text(FAKE_CLAUDE_SCRIPT.format(python=sys.executable), encoding="utf-8")
    script.chmod(0o755)
    return script


async def test_claude_models_safe_defaults_no_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "claude-cfg"
    cfg_dir.mkdir()
    (cfg_dir / "settings.json").write_text(
        json.dumps(
            {
                "model": "example-provider/claude-sonnet",
                "apiKeyHelper": "example-key-helper",
                "env": {
                    "ANTHROPIC_DEFAULT_OPUS_MODEL": "example-provider/claude-opus",
                    "ANTHROPIC_DEFAULT_SONNET_MODEL": "example-provider/claude-sonnet",
                    "ANTHROPIC_BASE_URL": "https://gateway.example.com",
                    "ANTHROPIC_API_KEY": "<test-api-key>",
                },
            }
        ),
        encoding="utf-8",
    )
    # claude_models must NOT be blocked by recursion call chain
    monkeypatch.setenv("CLI_AGENTS_MCP_CALL_CHAIN", "claude")
    monkeypatch.delenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_SMALL_FAST_MODEL", raising=False)

    mgr = ClaudeJobManager(state_dir=tmp_path / "state", claude_config_dir=cfg_dir)
    try:
        res = mgr.list_models()
        assert res["configured"]["model"] == "example-provider/claude-sonnet"
        assert res["configured"]["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "example-provider/claude-opus"
        assert "<test-api-key>" not in json.dumps(res)
        assert "apiKeyHelper" not in res["configured"]
        assert "ANTHROPIC_API_KEY" not in res["configured"]
        assert "ANTHROPIC_BASE_URL" not in res["configured"]
        assert res["aliases"] == ["sonnet", "opus", "haiku"]
        assert res["valid_effort_levels"] == ["low", "medium", "high", "xhigh", "max"]
    finally:
        await mgr.shutdown()


async def test_claude_start_wait_status_resume_fork_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude = _make_fake_claude(tmp_path)
    work_dir = tmp_path / "repo"
    work_dir.mkdir()
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    record_file = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_CLAUDE_RECORD", str(record_file))
    # Inherited CLAUDECODE must be stripped AFTER guard_call_chain_env("claude") passes!
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.delenv("CLI_AGENTS_MCP_CALL_CHAIN", raising=False)
    monkeypatch.delenv("CLI_AGENTS_MCP_MAX_DEPTH", raising=False)

    mgr = ClaudeJobManager(
        state_dir=tmp_path / "state",
        claude_bin=str(fake_claude),
        claude_config_dir=tmp_path / "cfg",
    )
    try:
        # Validation checks
        with pytest.raises(ValueError, match="non-empty"):
            await mgr.start(prompt=" ", cwd=str(work_dir))
        with pytest.raises(ValueError, match="effort"):
            await mgr.start(prompt="hi", cwd=str(work_dir), effort="ultra")
        with pytest.raises(ValueError, match="permission_mode"):
            await mgr.start(prompt="hi", cwd=str(work_dir), permission_mode="invalid")
        with pytest.raises(ValueError, match="read_only"):
            await mgr.start(prompt="hi", cwd=str(work_dir), read_only=True, tools="Read")
        with pytest.raises(ValueError, match="read_only"):
            await mgr.start(prompt="hi", cwd=str(work_dir), read_only=True, permission_mode="bypassPermissions")
        with pytest.raises(ValueError, match="max_budget_usd"):
            await mgr.start(prompt="hi", cwd=str(work_dir), max_budget_usd=0)
        with pytest.raises(ValueError, match="worktree"):
            await mgr.start(prompt="hi", cwd=str(work_dir), worktree="--evil")
        with pytest.raises(ValueError, match="add_dir"):
            await mgr.start(prompt="hi", cwd=str(work_dir), add_dirs=[str(tmp_path / "missing")])

        # Read-only start with add_dirs & leading-dash prompt
        milestones: list[tuple[int, str]] = []

        async def on_prog(seq: int, msg: str) -> None:
            milestones.append((seq, msg))

        h1 = await mgr.start(
            prompt="- review cleanly",
            cwd=str(work_dir),
            model="sonnet",
            effort="high",
            read_only=True,
            max_budget_usd=2.5,
            add_dirs=["../extra"],
            worktree="feat-wt",
        )
        assert h1["job_id"].startswith("claude-")
        assert h1["read_only"] is True
        assert h1["permission_mode"] == "plan"

        r1 = await mgr.wait(h1["job_id"], progress_cb=on_prog)
        assert r1["state"] == "done"
        assert r1["final_text"] == "reply:- review cleanly"
        assert r1["touched_files"] == ["app.py"]
        assert r1["turns"] == 2
        assert r1["usage"]["thinking_tokens"] == 8
        assert r1["usage"]["cost_usd"] == 0.012
        assert r1["session_id"] is not None
        assert milestones

        rec = json.loads(record_file.read_text(encoding="utf-8"))
        argv = rec["argv"]
        assert argv[:7] == [
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--permission-prompts",
            "none",
        ]
        assert argv[argv.index("--permission-mode") + 1] == "plan"
        assert argv[argv.index("--tools") + 1] == READ_ONLY_TOOLS
        assert argv[argv.index("--settings") + 1] == READ_ONLY_SETTINGS_JSON
        assert "--strict-mcp-config" in argv
        assert argv[argv.index("--effort") + 1] == "high"
        assert argv[argv.index("--max-budget-usd") + 1] == "2.5"
        assert argv[argv.index("--add-dir") + 1] == str(extra_dir.resolve())
        assert argv[argv.index("--worktree") + 1] == "feat-wt"
        assert rec["prompt"] == "- review cleanly"
        assert rec["call_chain"] == "claude"
        assert rec["claudecode"] is None
        assert rec["entrypoint"] is None
        assert rec["job_id"] == h1["job_id"]
        assert rec["state_id"] == mgr._state_id

        # Status single & list, plus wait() on finished job must not mutate idle_timeout_sec
        st = mgr.status(h1["job_id"])
        assert st["state"] == "done"
        orig_idle = st["idle_timeout_sec"]
        await mgr.wait(h1["job_id"], idle_timeout_sec=7)
        assert mgr.status(h1["job_id"])["idle_timeout_sec"] == orig_idle
        assert any(j["job_id"] == h1["job_id"] for j in mgr.status()["jobs"])

        # Resume continue preserves read_only (incl. disableAllHooks) & passes --resume without --worktree
        h2 = await mgr.resume(job_id=h1["job_id"], prompt="follow up", mode="continue")
        r2 = await mgr.wait(h2["job_id"])
        assert r2["state"] == "done"
        assert r2["session_id"] == r1["session_id"]
        rec2 = json.loads(record_file.read_text(encoding="utf-8"))
        assert rec2["argv"][rec2["argv"].index("--resume") + 1] == r1["session_id"]
        assert "--strict-mcp-config" in rec2["argv"]
        assert rec2["argv"][rec2["argv"].index("--settings") + 1] == READ_ONLY_SETTINGS_JSON
        assert rec2["argv"][rec2["argv"].index("--permission-mode") + 1] == "plan"
        assert "--worktree" not in rec2["argv"]

        # Resume restore defaults prompt & preserves worktree lineage without passing --worktree
        h3 = await mgr.resume(job_id=h2["job_id"], mode="restore")
        r3 = await mgr.wait(h3["job_id"])
        assert r3["final_text"] == f"reply:{DEFAULT_RESTORE_PROMPT}"
        rec3 = json.loads(record_file.read_text(encoding="utf-8"))
        assert "--worktree" not in rec3["argv"]

        # Resume fork passes --fork-session AND --worktree (isolated from worktree parent), binds new session_id, releases parent lock
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "slow_fork")
        hf = await mgr.resume(job_id=h3["job_id"], prompt="branch X", mode="fork")
        assert hf["session_id"] is None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if mgr.status(hf["job_id"])["session_id"] is not None:
                break
            await asyncio.sleep(0.05)
        fork_sid = mgr.status(hf["job_id"])["session_id"]
        assert fork_sid is not None and fork_sid != r1["session_id"]
        rec_fork = json.loads(record_file.read_text(encoding="utf-8"))
        assert "--fork-session" in rec_fork["argv"]
        wt_idx = rec_fork["argv"].index("--worktree")
        assert wt_idx == len(rec_fork["argv"]) - 1 or rec_fork["argv"][wt_idx + 1].startswith("-")

        # Parent session is now free for concurrent continue while fork finishes
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "ok")
        hp = await mgr.resume(job_id=h3["job_id"], prompt="parent turn", mode="continue")
        rp, rf = await asyncio.gather(mgr.wait(hp["job_id"]), mgr.wait(hf["job_id"]))
        assert rp["state"] == "done"
        assert rf["state"] == "done"
        assert rf["final_text"] == "forked:branch X"
        assert rf["session_id"] == fork_sid

        # Managed-workstation fallback: when managed-mcp.json exists, skip --strict-mcp-config and
        # disallow both mcp__* tools AND MCP resource tools (ReadMcpResourceTool, ListMcpResourcesTool)
        monkeypatch.setattr(claude_manager_mod, "_has_managed_mcp_config", lambda: True)
        expected_disallowed = "mcp__*,ReadMcpResourceTool,ListMcpResourcesTool"
        hm = await mgr.start(prompt="managed ro", cwd=str(work_dir), read_only=True)
        await mgr.wait(hm["job_id"])
        rec_m = json.loads(record_file.read_text(encoding="utf-8"))
        assert "--strict-mcp-config" not in rec_m["argv"]
        assert rec_m["argv"][rec_m["argv"].index("--disallowed-tools") + 1] == expected_disallowed
        assert rec_m["argv"][rec_m["argv"].index("--settings") + 1] == READ_ONLY_SETTINGS_JSON

        hm_nomcp = await mgr.start(prompt="managed no_mcp", cwd=str(work_dir), no_mcp=True)
        await mgr.wait(hm_nomcp["job_id"])
        rec_nm = json.loads(record_file.read_text(encoding="utf-8"))
        assert "--strict-mcp-config" not in rec_nm["argv"]
        assert rec_nm["argv"][rec_nm["argv"].index("--disallowed-tools") + 1] == expected_disallowed

        # Non-worktree writable job: no disableAllHooks, and fork does NOT pass --worktree
        monkeypatch.setattr(claude_manager_mod, "_has_managed_mcp_config", lambda: False)
        hw = await mgr.start(prompt="writable", cwd=str(work_dir), no_mcp=False)
        await mgr.wait(hw["job_id"])
        rec_w = json.loads(record_file.read_text(encoding="utf-8"))
        assert "--settings" not in rec_w["argv"]
        assert "--worktree" not in rec_w["argv"]
        hw_fork = await mgr.resume(job_id=hw["job_id"], prompt="plain fork", mode="fork")
        await mgr.wait(hw_fork["job_id"])
        rec_wf = json.loads(record_file.read_text(encoding="utf-8"))
        assert "--worktree" not in rec_wf["argv"]

        # Mid-run /clear session_id rotation updates job.session_id, meta.json, locks, and event recovery
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "clear_session")
        hc = await mgr.start(prompt="clear me", cwd=str(work_dir))
        old_sid: str | None = None
        new_sid: str | None = None
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            cur_sid = mgr.status(hc["job_id"])["session_id"]
            if cur_sid and cur_sid.startswith("clear-old-"):
                old_sid = cur_sid
            if cur_sid and cur_sid.startswith("clear-new-"):
                new_sid = cur_sid
                break
            await asyncio.sleep(0.02)
        assert new_sid is not None
        if old_sid is not None:
            # Old reservation released once rotated; new session reserved while job is running
            assert mgr._reservations.try_acquire(old_sid) is True
            mgr._reservations.release(old_sid)
        assert mgr._reservations.try_acquire(new_sid) is False
        persisted_mid = json.loads((tmp_path / "state" / hc["job_id"] / "meta.json").read_text(encoding="utf-8"))
        assert persisted_mid["session_id"] == new_sid
        rc = await mgr.wait(hc["job_id"])
        assert rc["state"] == "done"
        assert rc["session_id"] == new_sid
        # Event recovery returns the latest rotated session_id
        with runtime.open_job_dir_fd(mgr._root_ref(), hc["job_id"], "claude") as dfd:
            assert dfd is not None
            assert _recover_session_id_from_events_fd(dfd) == new_sid
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "ok")
    finally:
        await mgr.shutdown()


async def test_claude_cost_limit_error_results_watchdog_cancel_and_recursion_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude = _make_fake_claude(tmp_path)
    work_dir = tmp_path / "repo"
    work_dir.mkdir()
    monkeypatch.delenv("CLI_AGENTS_MCP_CALL_CHAIN", raising=False)
    monkeypatch.delenv("CLI_AGENTS_MCP_MAX_DEPTH", raising=False)

    mgr = ClaudeJobManager(
        state_dir=tmp_path / "state",
        claude_bin=str(fake_claude),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.5,
        reader_eof_grace_sec=0.3,
    )
    try:
        # Budget limit -> state="cost_limit"
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "budget_limit")
        hb = await mgr.start(prompt="p", cwd=str(work_dir), max_budget_usd=1.0)
        rb = await mgr.wait(hb["job_id"])
        assert rb["state"] == "cost_limit"
        assert "Max budget exceeded" in rb["error"]

        # Result is_error=True on exit 0 -> state="failed"
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "result_error")
        he = await mgr.start(prompt="p", cwd=str(work_dir))
        re_res = await mgr.wait(he["job_id"])
        assert re_res["exit_code"] == 0
        assert re_res["state"] == "failed"
        assert "API 401 invalid key" in re_res["error"]

        # Non-zero exit -> state="failed"
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "nonzero")
        hnz = await mgr.start(prompt="p", cwd=str(work_dir))
        rnz = await mgr.wait(hnz["job_id"])
        assert rnz["state"] == "failed"
        assert "claude fatal stderr" in rnz["error"]

        # Idle watchdog -> stalled
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "stall")
        hs = await mgr.start(prompt="slow", cwd=str(work_dir), idle_timeout_sec=1)
        rs = await mgr.wait(hs["job_id"])
        assert rs["state"] == "stalled"
        assert "claude_resume" in rs["error"]

        # Cancel terminates running job + descendant process group
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "spawn_bg_and_wait")
        hbg = await mgr.start(prompt="bg", cwd=str(work_dir), idle_timeout_sec=60)
        await asyncio.sleep(0.3)
        cbg = await mgr.cancel(hbg["job_id"])
        assert cbg["state"] == "cancelled"
        assert cbg["terminated"] is True

        # Huge final text truncated with verified final_text_path
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "huge_text")
        hbig = await mgr.start(prompt="big", cwd=str(work_dir))
        rbig = await mgr.wait(hbig["job_id"])
        assert rbig["state"] == "done"
        assert rbig["final_text_truncated"] is True
        assert Path(rbig["final_text_path"]).read_text(encoding="utf-8") == "C" * 40000

        # Recursion guard blocks direct cycle and depth overflow on start & resume
        monkeypatch.setenv("CLI_AGENTS_MCP_CALL_CHAIN", "claude")
        with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
            await mgr.start(prompt="loop", cwd=str(work_dir))
        with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
            await mgr.resume(job_id=hbig["job_id"], prompt="loop")

        monkeypatch.setenv("CLI_AGENTS_MCP_CALL_CHAIN", "omp,codex")
        with pytest.raises(ValueError, match="depth limit exceeded"):
            await mgr.start(prompt="deep", cwd=str(work_dir))
    finally:
        await mgr.shutdown()


async def test_claude_hardening_replay_ident_session_recovery_race_orphans_and_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_claude = _make_fake_claude(tmp_path)
    work_dir = tmp_path / "repo"
    work_dir.mkdir()
    monkeypatch.delenv("CLI_AGENTS_MCP_CALL_CHAIN", raising=False)

    mgr = ClaudeJobManager(state_dir=tmp_path / "state", claude_bin=str(fake_claude), cancel_grace_sec=0.5)
    try:
        # 1. Oversized live result recovered via bounded post-exit replay
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "oversized_live_replay")
        monkeypatch.setattr(claude_manager_mod, "DEFAULT_STREAM_LIMIT", 512)
        hov = await mgr.start(prompt="ov", cwd=str(work_dir))
        rov = await mgr.wait(hov["job_id"])
        assert rov["state"] == "done"
        assert rov["final_text"] == "Q" * 4096

        # 2. Disk-only wait fails closed on rotated events.jsonl while keeping disk meta immutable
        jid = hov["job_id"]
        jdir = mgr.state_dir / jid
        (jdir / "final.txt").unlink()
        mgr._jobs.pop(jid, None)
        tmp_ev = jdir / "events.new"
        tmp_ev.write_text('{"type":"result","subtype":"success","result":"spoofed"}\n', encoding="utf-8")
        os.replace(tmp_ev, jdir / "events.jsonl")
        rrot = await mgr.wait(jid)
        assert rrot["state"] == "failed"
        assert rrot["final_text"] == ""
        assert json.loads((jdir / "meta.json").read_text(encoding="utf-8"))["state"] == "done"

        # 3. Session ID recovery from events.jsonl + concurrent resume lock
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "ok")
        monkeypatch.setattr(claude_manager_mod, "DEFAULT_STREAM_LIMIT", runtime.DEFAULT_STREAM_LIMIT)
        hrec = await mgr.start(prompt="sid-rec", cwd=str(work_dir))
        rrec = await mgr.wait(hrec["job_id"])
        orig_sid = rrec["session_id"]
        mgr._jobs.pop(hrec["job_id"], None)
        mpath = mgr.state_dir / hrec["job_id"] / "meta.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["session_id"] = None
        mdata["telemetry"]["session_id"] = None
        mpath.write_text(json.dumps(mdata), encoding="utf-8")

        monkeypatch.setenv("FAKE_CLAUDE_MODE", "stall")
        hres1 = await mgr.resume(job_id=hrec["job_id"], prompt="hold", idle_timeout_sec=60)
        assert hres1["session_id"] == orig_sid
        with pytest.raises(ValueError, match="already has an active"):
            await mgr.resume(job_id=hrec["job_id"], prompt="race", idle_timeout_sec=60)
        await mgr.cancel(hres1["job_id"])

        # 4. Verified orphan detection & cancel
        orphan_jid = "claude-1122334455667788"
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
            assert mgr.status(orphan_jid)["state"] == "orphaned"
            c_orph = await mgr.cancel(orphan_jid)
            assert c_orph["state"] == "cancelled"
            assert c_orph["terminated"] is True
            orphan_proc.wait(timeout=3)
        finally:
            if orphan_proc.poll() is None:
                orphan_proc.kill()
                orphan_proc.wait()

        # 5. Unverified legacy orphan refuses signalling
        legacy_jid = "claude-9988776655443322"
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

        # 6. Transient EIO during replay retries cleanly on wait() while preserving immutable terminal state
        real_open = claude_manager_mod._open_events_for_replay
        fail_once = [True]

        def flaky_open(state_root, job_id_arg, pinned_dir_fd):
            if fail_once[0]:
                fail_once[0] = False
                return None, True
            return real_open(state_root, job_id_arg, pinned_dir_fd)

        monkeypatch.setenv("FAKE_CLAUDE_MODE", "oversized_live_replay")
        monkeypatch.setattr(claude_manager_mod, "DEFAULT_STREAM_LIMIT", 512)
        monkeypatch.setattr(claude_manager_mod, "_open_events_for_replay", flaky_open)
        heio = await mgr.start(prompt="eio", cwd=str(work_dir))
        reio = await mgr.wait(heio["job_id"])
        assert reio["final_text"] == "Q" * 4096
        assert reio["state"] == "failed"

        # 7. Shutdown cancels running jobs and refuses new launches
        monkeypatch.setattr(claude_manager_mod, "_open_events_for_replay", real_open)
        monkeypatch.setattr(claude_manager_mod, "DEFAULT_STREAM_LIMIT", runtime.DEFAULT_STREAM_LIMIT)
        monkeypatch.setenv("FAKE_CLAUDE_MODE", "stall")
        hsh = await mgr.start(prompt="sd", cwd=str(work_dir), idle_timeout_sec=60)
        await mgr.shutdown()
        assert mgr.status(hsh["job_id"])["state"] == "cancelled"
        with pytest.raises(RuntimeError, match="shutting down"):
            await mgr.start(prompt="after", cwd=str(work_dir))
    finally:
        await mgr.shutdown()


async def test_claude_mcp_server_exposes_exact_minimal_tools() -> None:
    tools = await claude_mcp_server.list_tools()
    names = {t.name for t in tools}
    assert names == {
        "claude_models",
        "claude_start",
        "claude_wait",
        "claude_status",
        "claude_resume",
        "claude_cancel",
    }
