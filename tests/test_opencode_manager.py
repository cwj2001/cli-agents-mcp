"""Async tests for OpencodeJobManager using a deterministic fake opencode binary."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import sqlite3
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cli_agents_mcp.opencode import manager as opencode_manager_mod
from cli_agents_mcp.opencode.manager import OpencodeJobManager
from cli_agents_mcp.runtime import (
    CALL_CHAIN_ENV_VAR,
    JOB_ENV_VAR,
    MAX_DEPTH_ENV_VAR,
    STATE_ENV_VAR,
    get_proc_start_time,
    has_live_group_members,
    state_id_from_fd,
)


def _make_fake_opencode(tmp_path: Path) -> Path:
    script = tmp_path / "fake_opencode.py"
    script.write_text(
        f"""#!{sys.executable}
import json, os, subprocess, sys, time

args = sys.argv[1:]

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

if args and args[0] == "models":
    sys.stdout.write("openai/gpt-6.2-sol\\n")
    sys.stdout.write("openai/gpt-6.2-astra\\n")
    sys.stdout.write("cliproxy/claude-opus-5\\n")
    sys.stdout.write("opencode/big-pickle\\n")
    sys.stdout.flush()
    sys.exit(0)

prompt = sys.stdin.read() if not sys.stdin.isatty() else ""
is_fork = "--fork" in args
sess_in = None
if "--session" in args:
    i = args.index("--session")
    if i + 1 < len(args):
        sess_in = args[i + 1]

sid = (sess_in + "-forked") if (is_fork and sess_in) else (sess_in or "ses_new_001")

emit({{"type": "step_start", "timestamp": 1000, "sessionID": sid, "part": {{"id": "prt_s1", "sessionID": sid, "messageID": "msg_1", "type": "step-start"}}}})

if "MODE=STALL" in prompt:
    time.sleep(30)
    sys.exit(0)

if "MODE=SLOW_FORK" in prompt:
    time.sleep(1.0)
    final = "FORK_SLOW_DONE:" + sid
elif "MODE=LEAK_CHILD" in prompt:
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    final = "OPENCODE_LEAK_CLEANED"
elif "MODE=FAIL_ERROR_EXIT0" in prompt:
    emit({{"type": "error", "timestamp": 1100, "sessionID": sid, "error": {{"type": "api", "message": "upstream 500 on exit 0"}}}})
    sys.exit(0)
elif "MODE=EXIT0_ERROR_OVERSIZED" in prompt:
    big = "ERROR_TURN_BIG:" + ("E" * 3500)
    emit({{"type": "text", "timestamp": 1100, "sessionID": sid, "part": {{"id": "prt_t1", "sessionID": sid, "messageID": "msg_1", "type": "text", "text": big}}}})
    emit({{"type": "error", "timestamp": 1200, "sessionID": sid, "error": {{"type": "api", "message": "upstream failed despite exit 0"}}}})
    sys.exit(0)
elif "MODE=OVERSIZED_FINAL_RECOVERABLE" in prompt:
    emit({{"type": "text", "timestamp": 1100, "sessionID": sid, "part": {{"id": "prt_t0", "sessionID": sid, "messageID": "msg_1", "type": "text", "text": "EARLY_PROGRESS"}}}})
    emit({{"type": "step_start", "timestamp": 1150, "sessionID": sid, "part": {{"id": "prt_s2", "sessionID": sid, "messageID": "msg_2", "type": "step-start"}}}})
    final = "OPENCODE_RECOVERED_BIG:" + ("R" * 3500)
    emit({{"type": "text", "timestamp": 1200, "sessionID": sid, "part": {{"id": "prt_t1", "sessionID": sid, "messageID": "msg_2", "type": "text", "text": final}}}})
    emit({{"type": "step_finish", "timestamp": 1300, "sessionID": sid, "part": {{"id": "prt_f1", "sessionID": sid, "messageID": "msg_2", "type": "step-finish", "reason": "stop", "cost": 0.0, "tokens": {{"input": 100, "output": 20, "reasoning": 0, "cache": {{"read": 0, "write": 0}}}}}}}})
    sys.exit(0)
elif "MODE=OVERSIZED_FINAL_EXCEEDS_REPLAY" in prompt:
    emit({{"type": "text", "timestamp": 1100, "sessionID": sid, "part": {{"id": "prt_t0", "sessionID": sid, "messageID": "msg_1", "type": "text", "text": "EARLY_PROGRESS"}}}})
    emit({{"type": "step_start", "timestamp": 1150, "sessionID": sid, "part": {{"id": "prt_s2", "sessionID": sid, "messageID": "msg_2", "type": "step-start"}}}})
    final = "OPENCODE_TOO_BIG:" + ("U" * 10000)
    emit({{"type": "text", "timestamp": 1200, "sessionID": sid, "part": {{"id": "prt_t1", "sessionID": sid, "messageID": "msg_2", "type": "text", "text": final}}}})
    emit({{"type": "step_finish", "timestamp": 1300, "sessionID": sid, "part": {{"id": "prt_f1", "sessionID": sid, "messageID": "msg_2", "type": "step-finish", "reason": "stop", "cost": 0.0, "tokens": {{"input": 100, "output": 20, "reasoning": 0, "cache": {{"read": 0, "write": 0}}}}}}}})
    sys.exit(0)
elif "MODE=OVERSIZED_TOOL_AFTER_ANSWER" in prompt:
    emit({{"type": "text", "timestamp": 1100, "sessionID": sid, "part": {{"id": "prt_t1", "sessionID": sid, "messageID": "msg_1", "type": "text", "text": "REAL_OPENCODE_ANSWER"}}}})
    # Oversized tool_use quoting {{"type":"text"}} must NOT mark answer unrecoverable!
    emit({{"type": "tool_use", "timestamp": 1200, "sessionID": sid, "part": {{"partID": "prt_u1", "id": "call_big", "tool": "shell", "state": {{"status": "completed", "input": {{"command": "cat big"}}, "output": json.dumps({{"type": "text", "part": {{"text": "FAKE_TOOL_TEXT"}}}}) + ("T" * 12000)}}}}}})
    emit({{"type": "step_finish", "timestamp": 1300, "sessionID": sid, "part": {{"id": "prt_f1", "sessionID": sid, "messageID": "msg_1", "type": "step-finish", "reason": "stop", "cost": 0.0, "tokens": {{"input": 100, "output": 20, "reasoning": 0, "cache": {{"read": 0, "write": 0}}}}}}}})
    sys.exit(0)
elif "MODE=ECHO_CALL_CHAIN" in prompt:
    final = (
        "OC_CHAIN="
        + os.environ.get("CLI_AGENTS_MCP_CALL_CHAIN", "")
        + "|MAX_DEPTH="
        + os.environ.get("CLI_AGENTS_MCP_MAX_DEPTH", "")
    )
else:
    emit({{"type": "tool_use", "timestamp": 1100, "sessionID": sid, "part": {{"partID": "prt_u1", "id": "call_1", "tool": "edit", "state": {{"status": "completed", "input": {{"path": "app.py"}}, "metadata": {{"metadata": {{"files": [{{"file": "app.py"}}]}}}}, "time": {{"start": 1050, "end": 1100}}}}}}}})
    final = "RUN_OK:" + prompt + "|ARGV:" + " ".join(args) + "|CFG:" + os.environ.get("OPENCODE_CONFIG_CONTENT", "")

emit({{"type": "text", "timestamp": 1200, "sessionID": sid, "part": {{"id": "prt_t1", "sessionID": sid, "messageID": "msg_1", "type": "text", "text": final}}}})
emit({{"type": "step_finish", "timestamp": 1300, "sessionID": sid, "part": {{"id": "prt_f1", "sessionID": sid, "messageID": "msg_1", "type": "step-finish", "reason": "stop", "cost": 0.001, "tokens": {{"input": 200, "output": 30, "reasoning": 5, "cache": {{"read": 50, "write": 0}}}}}}}})
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


@pytest.mark.asyncio
async def test_opencode_models_filtering_and_safe_jsonc_defaults(tmp_path: Path) -> None:
    fake = _make_fake_opencode(tmp_path)
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "opencode.jsonc").write_text(
        """
        {
          // JSONC line comment with url "https://example.com"
          "model": "openai/gpt-6.2-sol",
          /* block comment */
          "default_agent": "build",
          "provider": {
            "openai": { "apiKey": "SECRET_KEY_MUST_NEVER_LEAK" }
          },
        }
        """,
        encoding="utf-8",
    )

    mgr = OpencodeJobManager(state_dir=tmp_path / "state", opencode_bin=str(fake), config_dir=cfg_dir)
    res = await mgr.list_models(query="sol", provider="openai")
    dumped = json.dumps(res)
    assert "SECRET_KEY_MUST_NEVER_LEAK" not in dumped
    assert res["configured"] == {"model": "openai/gpt-6.2-sol", "default_agent": "build"}
    assert res["total_matched"] == 1
    assert res["models"] == [{"selector": "openai/gpt-6.2-sol", "provider": "openai", "id": "gpt-6.2-sol"}]

    all_res = await mgr.list_models(limit=2)
    assert all_res["total_matched"] == 4
    assert all_res["showing"] == 2
    await mgr.shutdown()


@pytest.mark.asyncio
async def test_opencode_start_resume_fork_flags_validation_and_recursion_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_opencode(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    attached = repo / "spec.md"
    attached.write_text("# spec\n", encoding="utf-8")
    state = tmp_path / "state"

    mgr = OpencodeJobManager(
        state_dir=state,
        opencode_bin=str(fake),
        config_dir=tmp_path / "oc_empty_cfg",
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.4,
        reader_eof_grace_sec=0.25,
    )

    # 1. Start with model + variant, read_only=True -> --agent plan, worktree name, relative file
    # 1. Start read-only (enforces --agent plan, NEVER passes --auto, preserves JSONC user config,
    #    and sets default-deny + read-only allowlist on BOTH global permission and agent.plan.permission)
    monkeypatch.setenv(
        "OPENCODE_CONFIG_CONTENT",
        """{
          // user JSONC comment with trailing comma + unsafe plan override
          "small_model": "openai/gpt-mini",
          "permissions": [{"action": "bash", "resource": "*", "effect": "allow"}],
          "agent": {
            "plan": {
              "temperature": 0.2,
              "permission": {"*": "allow", "bash": "allow",},
            },
            "build": {"temperature": 0.7,},
          },
        }""",
    )
    started = await mgr.start(
        prompt="audit module",
        cwd=str(repo),
        model="openai/gpt-6.2-sol",
        variant="high",
        read_only=True,
        worktree="review-wt",
        files=["spec.md"],
    )
    job_dir = state / started["job_id"]
    assert stat.S_IMODE(job_dir.stat().st_mode) == 0o700
    res = await mgr.wait(started["job_id"])
    assert res["state"] == "done"
    assert res["session_id"] == "ses_new_001"
    assert res["touched_files"] == ["app.py"]
    assert "--standalone --format json --archived" in res["final_text"]
    assert "--auto" not in res["final_text"]
    cfg_raw = res["final_text"].split("|CFG:", 1)[1]
    cfg_obj = json.loads(cfg_raw)
    assert cfg_obj["small_model"] == "openai/gpt-mini"
    assert "permissions" not in cfg_obj
    assert cfg_obj["permission"]["*"] == "deny"
    assert cfg_obj["permission"]["read"]["*"] == "allow"
    assert cfg_obj["permission"]["read"]["*.env"] == "deny"
    assert cfg_obj["permission"]["grep"] == "allow"
    assert cfg_obj["permission"]["glob"] == "allow"
    assert cfg_obj["permission"]["list"] == "allow"
    assert cfg_obj["agent"]["plan"]["temperature"] == 0.2
    assert cfg_obj["agent"]["plan"]["permission"] == cfg_obj["permission"]
    assert cfg_obj["agent"]["build"] == {"temperature": 0.7}
    assert "agents" not in cfg_obj
    assert "--model openai/gpt-6.2-sol#high" in res["final_text"]
    assert "--agent plan" in res["final_text"]
    assert "--worktree review-wt" in res["final_text"]
    assert f"--file {attached.resolve()}" in res["final_text"]

    # wait() on finished job must NOT mutate job.idle_timeout_sec
    orig_idle = mgr.status(started["job_id"])["idle_timeout_sec"]
    await mgr.wait(started["job_id"], idle_timeout_sec=7)
    assert mgr.status(started["job_id"])["idle_timeout_sec"] == orig_idle

    # 2. Resume continue inherits model/agent/read_only (still no --auto + default-deny perms) and overrides variant cleanly
    cont = await mgr.resume(job_id=started["job_id"], prompt="follow up", mode="continue", variant="low")
    cont_res = await mgr.wait(cont["job_id"])
    assert cont_res["state"] == "done"
    assert cont_res["session_id"] == "ses_new_001"
    assert "--session ses_new_001" in cont_res["final_text"]
    assert "--auto" not in cont_res["final_text"]
    cont_cfg = json.loads(cont_res["final_text"].split("|CFG:", 1)[1])
    assert cont_cfg["permission"]["*"] == "deny"
    assert cont_cfg["agent"]["plan"]["permission"]["*"] == "deny"
    assert "--fork" not in cont_res["final_text"]
    assert "--worktree" not in cont_res["final_text"]
    assert "--model openai/gpt-6.2-sol#low" in cont_res["final_text"]
    assert "--agent plan" in cont_res["final_text"]
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)

    # 2b. Preserve user read/search deny rules (both OPENCODE_CONFIG_CONTENT and disk opencode.jsonc)
    #     in last-match-wins order AND override plural agents.plan.permission / strip agents.plan.permissions
    oc_cfg_dir = tmp_path / "oc_deny_cfg"
    oc_cfg_dir.mkdir()
    (oc_cfg_dir / "opencode.jsonc").write_text(
        """{
          // disk deny rule must never be wiped by read_only=True
          "permission": {
            "read": {".npmrc": "deny", "*.env.example": "deny"},
            "grep": {"secrets/**": "deny"},
          },
        }""",
        encoding="utf-8",
    )
    mgr_deny = OpencodeJobManager(
        state_dir=tmp_path / "state_oc_deny",
        opencode_bin=str(fake),
        config_dir=oc_cfg_dir,
    )
    monkeypatch.setenv(
        "OPENCODE_CONFIG_CONTENT",
        """{
          "permission": {
            "read": {"*": "allow", "private-config.json": "deny"},
            "glob": "deny",
          },
          "permissions": [
            {"action": "read", "resource": "vault.yaml", "effect": "deny"},
            {"action": "bash", "resource": "*", "effect": "allow"},
          ],
          "agents": {
            "plan": {
              "temperature": 0.1,
              "permission": {"*": "allow", "bash": "allow", "read": {".netrc": "deny"}},
              "permissions": [{"action": "edit", "resource": "*", "effect": "allow"}],
            },
          },
        }""",
    )
    try:
        j_den = await mgr_deny.start(prompt="preserve denies", cwd=str(repo), read_only=True)
        r_den = await mgr_deny.wait(j_den["job_id"])
        assert r_den["state"] == "done"
        den_cfg = json.loads(r_den["final_text"].split("|CFG:", 1)[1])
        read_rules = den_cfg["permission"]["read"]
        read_keys = list(read_rules.keys())
        assert read_keys[0] == "*" and read_rules["*"] == "allow"
        for secret_pat in (".npmrc", "*.env.example", "private-config.json", "vault.yaml", ".netrc"):
            assert read_rules[secret_pat] == "deny"
            assert read_keys.index(secret_pat) > read_keys.index("*")
        assert den_cfg["permission"]["grep"] == {"*": "allow", "secrets/**": "deny"}
        assert den_cfg["permission"]["glob"] == "deny"
        assert den_cfg["permission"]["*"] == "deny"
        assert "permissions" not in den_cfg
        assert den_cfg["agent"]["plan"]["permission"] == den_cfg["permission"]
        assert den_cfg["agents"]["plan"]["temperature"] == 0.1
        assert "permissions" not in den_cfg["agents"]["plan"]
        assert den_cfg["agents"]["plan"]["permission"] == den_cfg["permission"]
    finally:
        monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)
        await mgr_deny.shutdown()

    # 3. Resume fork releases parent lock once new forked session_id binds so parent can run concurrently
    forked = await mgr.resume(job_id=started["job_id"], prompt="MODE=SLOW_FORK", mode="fork")
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if mgr.status(forked["job_id"]).get("session_id") == "ses_new_001-forked":
            break
        await asyncio.sleep(0.02)
    assert mgr.status(forked["job_id"]).get("session_id") == "ses_new_001-forked"
    # Parent session is immediately free for continue while forked branch is still running!
    concurrent_parent = await mgr.resume(job_id=started["job_id"], prompt="parent concurrent", mode="continue")
    cp_res, fork_res = await asyncio.gather(
        mgr.wait(concurrent_parent["job_id"]),
        mgr.wait(forked["job_id"]),
    )
    assert cp_res["state"] == "done"
    assert fork_res["state"] == "done"
    assert fork_res["session_id"] == "ses_new_001-forked"

    # 4. Writable start defaults auto_approve=True (--auto present); auto_approve=False omits --auto
    writable = await mgr.start(prompt="writable run", cwd=str(repo))
    writable_res = await mgr.wait(writable["job_id"])
    assert "--auto" in writable_res["final_text"]
    assert '"*": "deny"' not in writable_res["final_text"]

    no_auto = await mgr.start(prompt="no auto", cwd=str(repo), auto_approve=False)
    no_auto_res = await mgr.wait(no_auto["job_id"])
    assert "--auto" not in no_auto_res["final_text"]

    # 5. Validation guards
    with pytest.raises(ValueError, match="variant requires model"):
        await mgr.start(prompt="x", cwd=str(repo), variant="high")
    with pytest.raises(ValueError, match="not both"):
        await mgr.start(prompt="x", cwd=str(repo), model="openai/gpt-6.2-sol#high", variant="low")
    with pytest.raises(ValueError, match="provider/model"):
        await mgr.start(prompt="x", cwd=str(repo), model="gpt-6.2-sol")
    with pytest.raises(ValueError, match="read_only=True"):
        await mgr.start(prompt="x", cwd=str(repo), read_only=True, agent="build")
    with pytest.raises(ValueError, match="Invalid worktree"):
        await mgr.start(prompt="x", cwd=str(repo), worktree="-evil")
    with pytest.raises(ValueError, match="does not exist"):
        await mgr.start(prompt="x", cwd=str(repo), files=["missing.txt"])

    # 6. Error event with exit code 0 marks job failed
    err0 = await mgr.start(prompt="MODE=FAIL_ERROR_EXIT0", cwd=str(repo))
    err0_res = await mgr.wait(err0["job_id"])
    assert err0_res["state"] == "failed"
    assert "upstream 500 on exit 0" in (err0_res.get("error") or "")

    # 7. Idle stall watchdog & leaking child cleanup & cancel()
    stall = await mgr.start(prompt="MODE=STALL", cwd=str(repo), idle_timeout_sec=1)
    stall_res = await mgr.wait(stall["job_id"])
    assert stall_res["state"] == "stalled"
    assert not has_live_group_members(stall["pid"])

    leak = await mgr.start(prompt="MODE=LEAK_CHILD", cwd=str(repo))
    leak_res = await mgr.wait(leak["job_id"])
    assert leak_res["state"] == "done"
    assert leak_res["final_text"] == "OPENCODE_LEAK_CLEANED"
    assert not has_live_group_members(leak["pid"])

    # Simultaneous active session resume rejected while job is running
    running = await mgr.start(prompt="MODE=STALL", cwd=str(repo), idle_timeout_sec=60)
    for _ in range(50):
        if mgr.status(running["job_id"]).get("session_id"):
            break
        await asyncio.sleep(0.02)
    with pytest.raises(ValueError, match="wait or cancel"):
        await mgr.resume(job_id=running["job_id"], prompt="conflict")
    canc = await mgr.cancel(running["job_id"])
    assert canc["state"] == "cancelled"
    assert canc["terminated"] is True

    # 8. Hard recursion guard blocks opencode->opencode and propagates CALL_CHAIN + MAX_DEPTH
    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "opencode")
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        await mgr.start(prompt="blocked", cwd=str(repo))
    # list_models must still work even inside a nested session
    assert (await mgr.list_models())["total_matched"] == 4

    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "omp")
    monkeypatch.setenv(MAX_DEPTH_ENV_VAR, "3")
    j_chain = await mgr.start(prompt="MODE=ECHO_CALL_CHAIN", cwd=str(repo))
    chain_res = await mgr.wait(j_chain["job_id"])
    assert chain_res["final_text"] == "OC_CHAIN=omp,opencode|MAX_DEPTH=3"
    monkeypatch.delenv(CALL_CHAIN_ENV_VAR, raising=False)
    monkeypatch.delenv(MAX_DEPTH_ENV_VAR, raising=False)

    await mgr.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr.start(prompt="after shutdown", cwd=str(repo))
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr.list_models()


@pytest.mark.asyncio
async def test_opencode_config_dir_env_and_sqlite_session_existence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_opencode(tmp_path)
    repo = tmp_path / "repo_db"
    repo.mkdir()
    env_cfg = tmp_path / "env_cfg"
    env_cfg.mkdir()
    (env_cfg / "opencode.json").write_text(json.dumps({"model": "openai/env-model"}), encoding="utf-8")
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(env_cfg))

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db = data_dir / "opencode.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE session (id TEXT PRIMARY KEY)")
    con.execute("CREATE TABLE session_v2 (id TEXT PRIMARY KEY)")
    con.execute("INSERT INTO session (id) VALUES (?)", ("ses_new_001",))
    con.execute("INSERT INTO session_v2 (id) VALUES (?)", ("ses_new_001",))
    con.commit()
    con.close()

    mgr = OpencodeJobManager(state_dir=tmp_path / "state_db", opencode_bin=str(fake), data_dir=data_dir)
    try:
        models = await mgr.list_models()
        assert models["configured"] == {"model": "openai/env-model"}

        h1 = await mgr.start(prompt="initial", cwd=str(repo))
        r1 = await mgr.wait(h1["job_id"])
        assert r1["session_id"] == "ses_new_001"

        # Existing session in session_v2 resumes cleanly
        h2 = await mgr.resume(job_id=h1["job_id"], prompt="still there")
        assert (await mgr.wait(h2["job_id"]))["state"] == "done"

        # Delete session from session_v2 (even with stale legacy session row) -> rejected before spawning
        con = sqlite3.connect(db)
        con.execute("DELETE FROM session_v2 WHERE id = ?", ("ses_new_001",))
        con.commit()
        con.close()
        with pytest.raises(ValueError, match="no longer exists in local storage"):
            await mgr.resume(job_id=h1["job_id"], prompt="gone")

        # OPENCODE_DB overrides default opencode.db (honored even without explicit data_dir)
        alt_db = tmp_path / "custom_oc.db"
        con = sqlite3.connect(alt_db)
        con.execute("CREATE TABLE session_v2 (id TEXT PRIMARY KEY)")
        con.execute("INSERT INTO session_v2 (id) VALUES (?)", ("ses_new_001",))
        con.commit()
        con.close()
        monkeypatch.setenv("OPENCODE_DB", str(alt_db))
        mgr_env_db = OpencodeJobManager(state_dir=tmp_path / "state_db", opencode_bin=str(fake))
        try:
            h3 = await mgr_env_db.resume(job_id=h1["job_id"], prompt="via OPENCODE_DB")
            assert (await mgr_env_db.wait(h3["job_id"]))["state"] == "done"

            con = sqlite3.connect(alt_db)
            con.execute("DELETE FROM session_v2 WHERE id = ?", ("ses_new_001",))
            con.commit()
            con.close()
            with pytest.raises(ValueError, match="no longer exists in local storage"):
                await mgr_env_db.resume(job_id=h1["job_id"], prompt="gone from alt db")

            # Legacy DB with only `session` table (no session_v2) still falls back cleanly
            legacy_db = tmp_path / "legacy_oc.db"
            con = sqlite3.connect(legacy_db)
            con.execute("CREATE TABLE session (id TEXT PRIMARY KEY)")
            con.execute("INSERT INTO session (id) VALUES (?)", ("ses_new_001",))
            con.commit()
            con.close()
            monkeypatch.setenv("OPENCODE_DB", str(legacy_db))
            h4 = await mgr_env_db.resume(job_id=h1["job_id"], prompt="legacy table ok")
            assert (await mgr_env_db.wait(h4["job_id"]))["state"] == "done"

            # OPENCODE_DB=:memory: fails open
            monkeypatch.setenv("OPENCODE_DB", ":memory:")
            h5 = await mgr_env_db.resume(job_id=h1["job_id"], prompt="memory db ok")
            assert (await mgr_env_db.wait(h5["job_id"]))["state"] == "done"
        finally:
            await mgr_env_db.shutdown()
    finally:
        await mgr.shutdown()


@pytest.mark.asyncio
async def test_opencode_replay_oversized_readonly_recovery_truncation_orphans_and_ident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_opencode(tmp_path)
    repo = tmp_path / "repo_rep"
    repo.mkdir()
    state = tmp_path / "state_rep"
    mgr = OpencodeJobManager(state_dir=state, opencode_bin=str(fake), cancel_grace_sec=0.3)

    monkeypatch.setattr(opencode_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(opencode_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    orig_of = opencode_manager_mod._recover_text_from_opencode_events_open_file

    # 1. Oversized text <= replay cap recovers cleanly; oversized tool_use quoting {"type":"text"} ignored
    j_rec = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    rec_res = await mgr.wait(j_rec["job_id"])
    assert rec_res["state"] == "done"
    assert rec_res["final_text"].startswith("OPENCODE_RECOVERED_BIG:")

    j_tool = await mgr.start(prompt="MODE=OVERSIZED_TOOL_AFTER_ANSWER", cwd=str(repo))
    tool_res = await mgr.wait(j_tool["job_id"])
    assert tool_res["state"] == "done"
    assert tool_res["final_text"] == "REAL_OPENCODE_ANSWER"

    # 2. Oversized text > replay cap fails explicitly, sets answer_unrecoverable=True, fresh manager won't restore EARLY_PROGRESS
    j_big = await mgr.start(prompt="MODE=OVERSIZED_FINAL_EXCEEDS_REPLAY", cwd=str(repo))
    big_res = await mgr.wait(j_big["job_id"])
    assert big_res["state"] == "failed"
    assert big_res["final_text"] == ""
    assert json.loads((state / j_big["job_id"] / "meta.json").read_text())["answer_unrecoverable"] is True

    fresh = OpencodeJobManager(state_dir=state, opencode_bin=str(fake))
    fresh_big = await fresh.wait(j_big["job_id"])
    assert fresh_big["state"] == "failed"
    assert fresh_big["final_text"] == ""

    # 3. Transient EIO + read-only immutable-state recovery across cached, evicted, and fresh wait(),
    #    plus partial in-place truncation rejected via events_size, plus replaced dir never written to!
    monkeypatch.setattr(opencode_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)

    def transient_eio_of(fobj):
        with fobj:
            pass
        return "", False, True

    monkeypatch.setattr(opencode_manager_mod, "_recover_text_from_opencode_events_open_file", transient_eio_of)
    j1 = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    r1 = await mgr.wait(j1["job_id"])
    assert r1["state"] == "failed"
    await asyncio.sleep(0.05)
    assert mgr._jobs[j1["job_id"]].replay_read_failed is True
    assert mgr._jobs[j1["job_id"]].job_dir_fd is None
    meta1_before = (state / j1["job_id"] / "meta.json").read_text(encoding="utf-8")
    meta1_obj = json.loads(meta1_before)
    assert meta1_obj["replay_read_failed"] is True
    assert meta1_obj["events_size"] == (state / j1["job_id"] / "events.jsonl").stat().st_size

    monkeypatch.setattr(opencode_manager_mod, "_recover_text_from_opencode_events_open_file", orig_of)
    r1_cached = await mgr.wait(j1["job_id"])
    assert r1_cached["state"] == "failed"
    assert r1_cached["state"] == mgr.status(j1["job_id"])["state"]
    assert r1_cached["final_text"].startswith("OPENCODE_RECOVERED_BIG:")

    for i in range(2):
        jn = await mgr.start(prompt=f"evict {i}", cwd=str(repo))
        await mgr.wait(jn["job_id"])
    assert j1["job_id"] not in mgr._jobs

    r1_evicted = await mgr.wait(j1["job_id"])
    r1_fresh = await fresh.wait(j1["job_id"])
    assert r1_evicted["state"] == r1_fresh["state"] == "failed"
    assert r1_evicted["final_text"] == r1_fresh["final_text"] == r1_cached["final_text"]
    assert not (state / j1["job_id"] / "final.txt").exists()
    assert (state / j1["job_id"] / "meta.json").read_text(encoding="utf-8") == meta1_before

    # Partial in-place truncation keeping EARLY_PROGRESS on same inode rejected via events_size!
    monkeypatch.setattr(opencode_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 16)
    monkeypatch.setattr(opencode_manager_mod, "_recover_text_from_opencode_events_open_file", transient_eio_of)
    j_tr = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    assert (await mgr.wait(j_tr["job_id"]))["state"] == "failed"
    ev_tr = state / j_tr["job_id"] / "events.jsonl"
    raw_ev = ev_tr.read_bytes()
    cut_end = raw_ev.index(b"\n", raw_ev.index(b"EARLY_PROGRESS")) + 1
    with open(ev_tr, "r+b") as tf:
        tf.truncate(cut_end)
    monkeypatch.setattr(opencode_manager_mod, "_recover_text_from_opencode_events_open_file", orig_of)
    for res_tr in (await mgr.wait(j_tr["job_id"]), await fresh.wait(j_tr["job_id"])):
        assert res_tr["state"] == "failed"
        assert res_tr["final_text"] == ""

    # Replaced job dir never written to during wait() retry
    monkeypatch.setattr(opencode_manager_mod, "_recover_text_from_opencode_events_open_file", transient_eio_of)
    j_rep = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    assert (await mgr.wait(j_rep["job_id"]))["state"] == "failed"
    await asyncio.sleep(0.05)
    orig_dir = state / j_rep["job_id"]
    orig_dir.rename(tmp_path / "moved_oc_rep")
    orig_dir.mkdir()
    (orig_dir / "events.jsonl").write_text(
        json.dumps({"type": "text", "part": {"id": "p", "messageID": "m", "type": "text", "text": "DECOY"}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(opencode_manager_mod, "_recover_text_from_opencode_events_open_file", orig_of)
    r_rep = await mgr.wait(j_rep["job_id"])
    assert r_rep["state"] == "failed"
    assert r_rep["final_text"] == ""
    assert sorted(p.name for p in orig_dir.iterdir()) == ["events.jsonl"]

    # Transient EMFILE open error keeps answer_unrecoverable=False and recovers read-only once cleared
    real_open = opencode_manager_mod.os.open
    fail_emfile = [True]

    def flaky_open(path, flags, *args, **kwargs):
        if fail_emfile[0] and path == "events.jsonl" and (flags & os.O_ACCMODE) == os.O_RDONLY:
            raise OSError(errno.EMFILE, "Too many open files")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(opencode_manager_mod.os, "open", flaky_open)
    j_em = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    assert (await mgr.wait(j_em["job_id"]))["state"] == "failed"
    assert mgr._jobs[j_em["job_id"]].replay_read_failed is True
    assert mgr._jobs[j_em["job_id"]].answer_unrecoverable is False
    fail_emfile[0] = False
    r_em_ok = await mgr.wait(j_em["job_id"])
    assert r_em_ok["state"] == "failed"
    assert r_em_ok["final_text"].startswith("OPENCODE_RECOVERED_BIG:")
    monkeypatch.undo()

    # 4. Cancelled disk job preserves state="cancelled" on replay rejection; malformed events_ident fails closed
    canc_id = "opencode-deadbeef11112222"
    (state / canc_id).mkdir(parents=True)
    (state / canc_id / "meta.json").write_text(
        json.dumps(
            {
                "job_id": canc_id,
                "session_id": "ses_canc",
                "kind": "run",
                "state": "cancelled",
                "terminated": True,
                "error": "Cancelled by caller.",
                "events_ident": [999, 999],
                "events_size": 50,
                "cwd": str(repo),
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    r_canc = await fresh.wait(canc_id)
    assert r_canc["state"] == "cancelled"
    assert r_canc["final_text"] == ""

    bad_id = "opencode-deadbeef33334444"
    (state / bad_id).mkdir(parents=True)
    (state / bad_id / "events.jsonl").write_text(
        json.dumps({"type": "text", "sessionID": "ses_bad", "part": {"type": "text", "text": "BYPASS"}}) + "\n",
        encoding="utf-8",
    )
    (state / bad_id / "meta.json").write_text(
        json.dumps(
            {
                "job_id": bad_id,
                "session_id": None,
                "kind": "run",
                "state": "done",
                "terminated": True,
                "events_ident": [True, 123],
                "cwd": str(repo),
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    r_bad = await fresh.wait(bad_id)
    assert r_bad["state"] == "failed"
    assert "BYPASS" not in r_bad["final_text"]
    with pytest.raises(ValueError, match="no valid recorded OpenCode session_id"):
        await fresh.resume(job_id=bad_id, prompt="must not bypass")

    # 5. Verified orphan detection & pidfd-verified cancel
    orph_id = "opencode-deadbeef55556666"
    orph_env = dict(os.environ)
    orph_env[JOB_ENV_VAR] = orph_id
    orph_env[STATE_ENV_VAR] = state_id_from_fd(mgr._state_root_fd) or ""
    orph_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=orph_env,
        start_new_session=True,
    )
    try:
        (state / orph_id).mkdir(parents=True)
        (state / orph_id / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": orph_id,
                    "session_id": "ses_orph",
                    "kind": "run",
                    "state": "running",
                    "terminated": False,
                    "pid": orph_proc.pid,
                    "proc_start_time": get_proc_start_time(orph_proc.pid),
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(repo),
                    "telemetry": {},
                }
            ),
            encoding="utf-8",
        )
        assert fresh.status(orph_id)["state"] == "orphaned"
        c_orph = await fresh.cancel(orph_id)
        assert c_orph["state"] == "cancelled"
        assert c_orph["terminated"] is True
        orph_proc.wait(timeout=3.0)
    finally:
        if orph_proc.poll() is None:
            orph_proc.kill()
            orph_proc.wait()

    await fresh.shutdown()
    await mgr.shutdown()
