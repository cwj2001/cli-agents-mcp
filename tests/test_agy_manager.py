"""Async tests for AgyJobManager using a deterministic fake agy binary."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from cli_agents_mcp.agy import manager as agy_manager_mod
from cli_agents_mcp.agy.manager import AgyJobManager
from cli_agents_mcp.runtime import (
    CALL_CHAIN_ENV_VAR,
    JOB_ENV_VAR,
    MAX_DEPTH_ENV_VAR,
    STATE_ENV_VAR,
    get_proc_start_time,
    has_live_group_members,
    state_id_from_fd,
)


def _make_fake_agy(tmp_path: Path) -> Path:
    script = tmp_path / "fake_agy.py"
    script.write_text(
        f"""#!{sys.executable}
import json, os, subprocess, sys, time

args = sys.argv[1:]

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

if args and args[0] == "models":
    sys.stderr.write("Fetching available models...\\n")
    sys.stderr.flush()
    sys.stdout.write("gemini-4-neon-high\\tGemini 4 Neon (High)\\n")
    sys.stdout.write("gemini-4-neon-xhigh\\tGemini 4 Neon (XHigh)\\n")
    sys.stdout.write("claude-opus-5-5-high\\tClaude Opus 5.5 (High)\\n")
    sys.stdout.flush()
    sys.exit(0)

raw_in = sys.stdin.read().strip()
msg_obj = json.loads(raw_in) if raw_in else {{}}
assert msg_obj.get("event") == "user", f"unexpected event: {{msg_obj}}"
prompt = msg_obj.get("message", {{}}).get("content", "")

conv_id = "conv-new-001"
if "--resume" in args:
    i = args.index("--resume")
    if i + 1 < len(args):
        conv_id = args[i + 1]

emit({{"event": "init", "conversation_id": conv_id, "init": {{"cwd": os.getcwd(), "permission_mode": "request-review", "tools": ["read_file", "edit_file"]}}}})

if "MODE=STALL" in prompt:
    time.sleep(30)
    sys.exit(0)

if "MODE=LEAK_CHILD" in prompt:
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    final = "AGY_LEAK_CLEANED"
elif "MODE=ERROR_STATUS_EXIT0" in prompt:
    emit({{"event": "result", "result": {{"conversation_id": conv_id, "status": "ERROR", "response": "", "error": "upstream quota failed on exit 0", "num_turns": 1, "usage": {{"input_tokens": 10, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0, "total_tokens": 10}}, "finished_reason": "error"}}}})
    sys.exit(0)
elif "MODE=DENIED_PLAN" in prompt:
    emit({{"event": "step_update", "step_update": {{"conversation_id": conv_id, "step_index": 1, "state": "ERROR", "step_type": "tool", "tool_name": "run_command", "duration_seconds": 0.1, "tool_info": {{"name": "run_command", "parameters": {{"CommandLine": "touch x"}}}}}}}})
    emit({{"event": "result", "result": {{"conversation_id": conv_id, "status": "SUCCESS", "response": "Cannot edit in read-only mode.", "num_turns": 1, "usage": {{"input_tokens": 20, "output_tokens": 5, "thinking_tokens": 0, "cache_read_tokens": 0, "total_tokens": 25}}, "denied_actions": [{{"action": "command", "display_name": "touch x", "reason": "headless auto-deny"}}]}}}})
    sys.exit(0)
elif "MODE=OVERSIZED_FINAL_RECOVERABLE" in prompt:
    emit({{"event": "step_update", "step_update": {{"conversation_id": conv_id, "step_index": 1, "state": "DONE", "step_type": "agent_response", "text_delta": "EARLY_PROGRESS"}}}})
    final = "AGY_RECOVERED_BIG:" + ("R" * 3500)
    emit({{"event": "result", "result": {{"conversation_id": conv_id, "status": "SUCCESS", "response": final, "num_turns": 1, "usage": {{"input_tokens": 100, "output_tokens": 20, "thinking_tokens": 5, "cache_read_tokens": 0, "total_tokens": 120}}}}}})
    sys.exit(0)
elif "MODE=OVERSIZED_FINAL_EXCEEDS_REPLAY" in prompt:
    emit({{"event": "step_update", "step_update": {{"conversation_id": conv_id, "step_index": 1, "state": "DONE", "step_type": "agent_response", "text_delta": "EARLY_PROGRESS"}}}})
    final = "AGY_TOO_BIG:" + ("U" * 10000)
    emit({{"event": "result", "result": {{"conversation_id": conv_id, "status": "SUCCESS", "response": final, "num_turns": 1, "usage": {{"input_tokens": 100, "output_tokens": 20, "thinking_tokens": 5, "cache_read_tokens": 0, "total_tokens": 120}}}}}})
    sys.exit(0)
elif "MODE=OVERSIZED_TOOL_AFTER_ANSWER" in prompt:
    emit({{"event": "step_update", "step_update": {{"conversation_id": conv_id, "step_index": 1, "state": "DONE", "step_type": "agent_response", "text_delta": "REAL_AGY_ANSWER"}}}})
    emit({{"event": "step_update", "step_update": {{"conversation_id": conv_id, "step_index": 2, "state": "DONE", "step_type": "tool", "tool_name": "read_file", "tool_info": {{"name": "read_file", "parameters": {{"Path": "big.log"}}, "output": json.dumps({{"event": "result", "result": {{"response": "FAKE_TOOL_RESULT"}}}}) + ("T" * 12000)}}}}}})
    emit({{"event": "result", "result": {{"conversation_id": conv_id, "status": "SUCCESS", "response": "REAL_AGY_ANSWER", "num_turns": 2, "usage": {{"input_tokens": 100, "output_tokens": 20, "thinking_tokens": 0, "cache_read_tokens": 0, "total_tokens": 120}}}}}})
    sys.exit(0)
elif "MODE=ECHO_CALL_CHAIN" in prompt:
    final = (
        "AGY_CHAIN="
        + os.environ.get("CLI_AGENTS_MCP_CALL_CHAIN", "")
        + "|MAX_DEPTH="
        + os.environ.get("CLI_AGENTS_MCP_MAX_DEPTH", "")
    )
elif "MODE=ECHO_HERDR_ENV" in prompt:
    leaked = sorted(k for k in os.environ if k.upper().startswith("HERDR_"))
    final = "HERDR_KEYS=" + ",".join(leaked) + "|KEEP=" + os.environ.get("AGY_KEEP_TEST", "")
else:
    emit({{"event": "step_update", "step_update": {{"conversation_id": conv_id, "step_index": 1, "state": "DONE", "step_type": "tool", "tool_name": "write_to_file", "duration_seconds": 0.2, "tool_info": {{"name": "write_to_file", "parameters": {{"Path": "out.py"}}}}}}}})
    final = "AGY_OK:" + prompt + "|ARGV:" + " ".join(args)

emit({{"event": "step_update", "step_update": {{"conversation_id": conv_id, "step_index": 2, "state": "DONE", "step_type": "agent_response", "text_delta": final}}}})
emit({{"event": "result", "result": {{"conversation_id": conv_id, "status": "SUCCESS", "response": final, "num_turns": 1, "usage": {{"input_tokens": 200, "output_tokens": 30, "thinking_tokens": 10, "cache_read_tokens": 50, "total_tokens": 230}}, "finished_reason": "stop"}}}})
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


@pytest.mark.asyncio
async def test_agy_models_tsv_filtering_and_safe_settings(tmp_path: Path) -> None:
    fake = _make_fake_agy(tmp_path)
    cfg_dir = tmp_path / "agy_cfg"
    cfg_dir.mkdir()
    (cfg_dir / "settings.json").write_text(
        json.dumps(
            {
                "model": "Gemini 4 Neon (XHigh)",
                "effort": "high",
                "sandbox": True,
                "secretToken": "<test-token>",
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "antigravity-oauth-token").write_text("<test-oauth-token>", encoding="utf-8")

    mgr = AgyJobManager(state_dir=tmp_path / "state", agy_bin=str(fake), config_dir=cfg_dir)
    res = await mgr.list_models(query="neon")
    dumped = json.dumps(res)
    assert "<test-token>" not in dumped
    assert "<test-oauth-token>" not in dumped
    assert res["configured"] == {"model": "Gemini 4 Neon (XHigh)", "effort": "high", "sandbox": True}
    assert res["total_matched"] == 2
    assert res["models"][0] == {"id": "gemini-4-neon-high", "name": "Gemini 4 Neon (High)"}
    assert "xhigh" in res["valid_effort_levels"]
    assert "plan" in res["valid_modes"]

    await mgr.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr.list_models()


@pytest.mark.asyncio
async def test_agy_start_resume_restore_flags_validation_and_recursion_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_agy(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    state = tmp_path / "state"

    mgr = AgyJobManager(
        state_dir=state,
        agy_bin=str(fake),
        config_dir=tmp_path / "empty_agy_cfg",
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.4,
        reader_eof_grace_sec=0.25,
    )

    # 1. Start with read_only=True -> strict session-only --settings deny rules + --sandbox (NO --mode, NO --disable-slash-commands!)
    started = await mgr.start(
        prompt="audit module",
        cwd=str(repo),
        model="gemini-4-neon-high",
        effort="low",
        read_only=True,
        sandbox=False,
        add_dirs=[str(extra_dir)],
    )
    assert started["mode"] == "default"
    assert started["sandbox"] is True
    job_dir = state / started["job_id"]
    assert stat.S_IMODE(job_dir.stat().st_mode) == 0o700
    res = await mgr.wait(started["job_id"])
    assert res["state"] == "done"
    assert res["conversation_id"] == "conv-new-001"
    assert res["touched_files"] == ["out.py"]
    assert "--input-format stream-json --output-format stream-json --print-timeout 0s" in res["final_text"]
    assert f"--settings {agy_manager_mod.READ_ONLY_SETTINGS_JSON}" in res["final_text"]
    assert "--mode " not in res["final_text"]
    assert "--disable-slash-commands" not in res["final_text"]
    assert "--dangerously-skip-permissions" not in res["final_text"]
    assert "--model gemini-4-neon-high" in res["final_text"]
    assert "--effort low" in res["final_text"]
    assert "--sandbox" in res["final_text"]
    assert f"--add-dir {extra_dir.resolve()}" in res["final_text"]

    ro_cfg = json.loads(agy_manager_mod.READ_ONLY_SETTINGS_JSON)
    assert ro_cfg == {
        "agentMode": "",
        "toolPermission": "request-review",
        "artifactReviewPolicy": "asks-for-review",
        "allowNonWorkspaceAccess": False,
        "enableTerminalSandbox": True,
        "permissions": {
            "allow": [],
            "deny": [
                "write_file(*)",
                "command(*)",
                "mcp(*)",
                "execute_url(*)",
                "download_url(*)",
            ],
        },
    }

    # wait() must NOT mutate idle_timeout_sec after job has already finished
    orig_idle = mgr._jobs[started["job_id"]].idle_timeout_sec
    await mgr.wait(started["job_id"], idle_timeout_sec=12)
    assert mgr._jobs[started["job_id"]].idle_timeout_sec == orig_idle

    # 2. Resume continue & restore preserve strict read_only --settings + --sandbox
    cont = await mgr.resume(job_id=started["job_id"], prompt="follow up", mode="continue", effort="high")
    assert cont["mode"] == "default"
    assert cont["sandbox"] is True
    cont_res = await mgr.wait(cont["job_id"])
    assert cont_res["state"] == "done"
    assert "--resume conv-new-001" in cont_res["final_text"]
    assert f"--settings {agy_manager_mod.READ_ONLY_SETTINGS_JSON}" in cont_res["final_text"]
    assert "--sandbox" in cont_res["final_text"]
    assert "--mode " not in cont_res["final_text"]
    assert "--effort high" in cont_res["final_text"]

    rest = await mgr.resume(job_id=started["job_id"], mode="restore")
    rest_res = await mgr.wait(rest["job_id"])
    assert rest_res["state"] == "done"
    assert "Continue from where the previous turn was interrupted." in rest_res["final_text"]
    assert f"--settings {agy_manager_mod.READ_ONLY_SETTINGS_JSON}" in rest_res["final_text"]

    # 2b. Preserve existing permissions.deny from settings.json (e.g. read_file denies) while wiping allow
    cfg_deny = tmp_path / "agy_deny_cfg"
    cfg_deny.mkdir()
    (cfg_deny / "settings.json").write_text(
        json.dumps(
            {
                "permissions": {
                    "allow": ["command(*)", "write_file(*)"],
                    "deny": ["read_file(/home/user/.ssh)", "write_file(*)", "  read_file(/etc/shadow)  "],
                }
            }
        ),
        encoding="utf-8",
    )
    mgr_deny = AgyJobManager(state_dir=tmp_path / "state_deny", agy_bin=str(fake), config_dir=cfg_deny)
    try:
        j_ud = await mgr_deny.start(prompt="check user deny merge", cwd=str(repo), read_only=True)
        r_ud = await mgr_deny.wait(j_ud["job_id"])
        assert r_ud["state"] == "done"
        argv_part = r_ud["final_text"].split("|ARGV:", 1)[1]
        settings_str = argv_part.split("--settings ", 1)[1].split(" --sandbox", 1)[0]
        merged_cfg = json.loads(settings_str)
        assert merged_cfg["permissions"]["allow"] == []
        assert merged_cfg["permissions"]["deny"] == [
            "write_file(*)",
            "command(*)",
            "mcp(*)",
            "execute_url(*)",
            "download_url(*)",
            "read_file(/home/user/.ssh)",
            "read_file(/etc/shadow)",
        ]
        # Resume also preserves merged denies
        j_ud2 = await mgr_deny.resume(job_id=j_ud["job_id"], prompt="follow up")
        r_ud2 = await mgr_deny.wait(j_ud2["job_id"])
        assert "read_file(/home/user/.ssh)" in r_ud2["final_text"]
        assert "read_file(/etc/shadow)" in r_ud2["final_text"]
    finally:
        await mgr_deny.shutdown()

    # Malformed settings.json is silently ignored without breaking read_only=True
    cfg_bad = tmp_path / "agy_bad_cfg"
    cfg_bad.mkdir()
    (cfg_bad / "settings.json").write_text("{not valid json", encoding="utf-8")
    mgr_bad = AgyJobManager(state_dir=tmp_path / "state_bad", agy_bin=str(fake), config_dir=cfg_bad)
    try:
        j_bad_cfg = await mgr_bad.start(prompt="bad cfg fallback", cwd=str(repo), read_only=True)
        r_bad_cfg = await mgr_bad.wait(j_bad_cfg["job_id"])
        assert r_bad_cfg["state"] == "done"
        assert f"--settings {agy_manager_mod.READ_ONLY_SETTINGS_JSON}" in r_bad_cfg["final_text"]
    finally:
        await mgr_bad.shutdown()

    # Non-read-only start/resume uses --mode (or default agentMode="") and NEVER injects read-only deny settings
    rw = await mgr.start(prompt="implement fix", cwd=str(repo), read_only=False, mode="accept-edits")
    rw_res = await mgr.wait(rw["job_id"])
    assert rw_res["state"] == "done"
    assert "--mode accept-edits" in rw_res["final_text"]
    assert "--settings" not in rw_res["final_text"]
    assert "--sandbox" not in rw_res["final_text"]

    rw_def = await mgr.start(prompt="default mode run", cwd=str(repo), read_only=False, mode="default")
    rw_def_res = await mgr.wait(rw_def["job_id"])
    assert rw_def_res["state"] == "done"
    assert f"--settings {agy_manager_mod.DEFAULT_MODE_SETTINGS_JSON}" in rw_def_res["final_text"]
    assert "--mode " not in rw_def_res["final_text"]

    # Legacy disk meta.json with read_only=True, mode="plan" resumes cleanly under strict read-only settings
    legacy_ro_id = "agy-aabbccdd11112222"
    (state / legacy_ro_id).mkdir(parents=True)
    (state / legacy_ro_id / "meta.json").write_text(
        json.dumps(
            {
                "job_id": legacy_ro_id,
                "conversation_id": "conv-legacy-ro",
                "kind": "run",
                "state": "done",
                "terminated": True,
                "cwd": str(repo),
                "mode": "plan",
                "read_only": True,
                "sandbox": False,
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    leg_cont = await mgr.resume(job_id=legacy_ro_id, prompt="recheck")
    leg_res = await mgr.wait(leg_cont["job_id"])
    assert leg_res["state"] == "done"
    assert "--resume conv-legacy-ro" in leg_res["final_text"]
    assert f"--settings {agy_manager_mod.READ_ONLY_SETTINGS_JSON}" in leg_res["final_text"]
    assert "--sandbox" in leg_res["final_text"]

    # 3. Denied actions in read-only mode preserve action + display_name + reason cleanly
    den = await mgr.start(prompt="MODE=DENIED_PLAN", cwd=str(repo), read_only=True)
    den_res = await mgr.wait(den["job_id"])
    assert den_res["state"] == "done"
    assert den_res.get("denied_actions") == ["command: touch x (headless auto-deny)"]

    # 4. Result status != SUCCESS on exit 0 marks job failed
    err0 = await mgr.start(prompt="MODE=ERROR_STATUS_EXIT0", cwd=str(repo))
    err0_res = await mgr.wait(err0["job_id"])
    assert err0_res["state"] == "failed"
    assert "upstream quota failed on exit 0" in (err0_res.get("error") or "")

    # 5. Validation guards
    with pytest.raises(ValueError, match="dangerously_skip_permissions"):
        await mgr.start(prompt="x", cwd=str(repo), read_only=True, dangerously_skip_permissions=True)
    with pytest.raises(ValueError, match="mode='auto'"):
        await mgr.start(prompt="x", cwd=str(repo), read_only=True, mode="auto")
    with pytest.raises(ValueError, match="Invalid effort"):
        await mgr.start(prompt="x", cwd=str(repo), effort="turbo")
    with pytest.raises(ValueError, match="Invalid model"):
        await mgr.start(prompt="x", cwd=str(repo), model="-bad")
    with pytest.raises(ValueError, match="add_dirs entry"):
        await mgr.start(prompt="x", cwd=str(repo), add_dirs=["nonexistent_dir"])
    with pytest.raises(ValueError, match="prompt must be non-empty"):
        await mgr.resume(job_id=started["job_id"], mode="continue")

    # 6. Idle stall watchdog, leaking child cleanup, active conflict & cancel()
    stall = await mgr.start(prompt="MODE=STALL", cwd=str(repo), idle_timeout_sec=1)
    stall_res = await mgr.wait(stall["job_id"])
    assert stall_res["state"] == "stalled"
    assert not has_live_group_members(stall["pid"])

    leak = await mgr.start(prompt="MODE=LEAK_CHILD", cwd=str(repo))
    leak_res = await mgr.wait(leak["job_id"])
    assert leak_res["state"] == "done"
    assert leak_res["final_text"] == "AGY_LEAK_CLEANED"
    assert not has_live_group_members(leak["pid"])

    running = await mgr.start(prompt="MODE=STALL", cwd=str(repo), idle_timeout_sec=60)
    for _ in range(50):
        if mgr.status(running["job_id"]).get("conversation_id"):
            break
        await asyncio.sleep(0.02)
    with pytest.raises(ValueError, match="wait or cancel"):
        await mgr.resume(job_id=running["job_id"], prompt="conflict")
    canc = await mgr.cancel(running["job_id"])
    assert canc["state"] == "cancelled"
    assert canc["terminated"] is True

    # 7. Hard recursion guard blocks agy->agy and propagates CALL_CHAIN + MAX_DEPTH
    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "agy")
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        await mgr.start(prompt="blocked", cwd=str(repo))
    assert (await mgr.list_models())["total_matched"] == 3

    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "codex")
    monkeypatch.setenv(MAX_DEPTH_ENV_VAR, "3")
    j_chain = await mgr.start(prompt="MODE=ECHO_CALL_CHAIN", cwd=str(repo))
    chain_res = await mgr.wait(j_chain["job_id"])
    assert chain_res["final_text"] == "AGY_CHAIN=codex,agy|MAX_DEPTH=3"
    monkeypatch.delenv(CALL_CHAIN_ENV_VAR, raising=False)
    monkeypatch.delenv(MAX_DEPTH_ENV_VAR, raising=False)

    await mgr.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr.start(prompt="after shutdown", cwd=str(repo))


@pytest.mark.asyncio
async def test_agy_replay_oversized_readonly_recovery_truncation_orphans_and_ident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_agy(tmp_path)
    repo = tmp_path / "repo_rep"
    repo.mkdir()
    state = tmp_path / "state_rep"
    mgr = AgyJobManager(state_dir=state, agy_bin=str(fake), cancel_grace_sec=0.3)

    monkeypatch.setattr(agy_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(agy_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    orig_of = agy_manager_mod._recover_text_from_agy_events_open_file

    # 1. Oversized result <= replay cap recovers cleanly; oversized tool quoting {"event":"result"} ignored
    j_rec = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    rec_res = await mgr.wait(j_rec["job_id"])
    assert rec_res["state"] == "done"
    assert rec_res["final_text"].startswith("AGY_RECOVERED_BIG:")

    j_tool = await mgr.start(prompt="MODE=OVERSIZED_TOOL_AFTER_ANSWER", cwd=str(repo))
    tool_res = await mgr.wait(j_tool["job_id"])
    assert tool_res["state"] == "done"
    assert tool_res["final_text"] == "REAL_AGY_ANSWER"

    # 2. Oversized result > replay cap fails explicitly & sets answer_unrecoverable=True
    j_big = await mgr.start(prompt="MODE=OVERSIZED_FINAL_EXCEEDS_REPLAY", cwd=str(repo))
    big_res = await mgr.wait(j_big["job_id"])
    assert big_res["state"] == "failed"
    assert big_res["final_text"] == ""
    assert json.loads((state / j_big["job_id"] / "meta.json").read_text())["answer_unrecoverable"] is True

    fresh = AgyJobManager(state_dir=state, agy_bin=str(fake))
    fresh_big = await fresh.wait(j_big["job_id"])
    assert fresh_big["state"] == "failed"
    assert fresh_big["final_text"] == ""

    # 3. Transient EIO + read-only immutable-state recovery across cached, evicted, and fresh wait(),
    #    plus partial in-place truncation rejected via events_size, plus replaced dir never written to!
    monkeypatch.setattr(agy_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)

    def transient_eio_of(fobj):
        with fobj:
            pass
        return "", False, True

    monkeypatch.setattr(agy_manager_mod, "_recover_text_from_agy_events_open_file", transient_eio_of)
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

    monkeypatch.setattr(agy_manager_mod, "_recover_text_from_agy_events_open_file", orig_of)
    r1_cached = await mgr.wait(j1["job_id"])
    assert r1_cached["state"] == "failed"
    assert r1_cached["state"] == mgr.status(j1["job_id"])["state"]
    assert r1_cached["final_text"].startswith("AGY_RECOVERED_BIG:")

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
    monkeypatch.setattr(agy_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 16)
    monkeypatch.setattr(agy_manager_mod, "_recover_text_from_agy_events_open_file", transient_eio_of)
    j_tr = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    assert (await mgr.wait(j_tr["job_id"]))["state"] == "failed"
    ev_tr = state / j_tr["job_id"] / "events.jsonl"
    raw_ev = ev_tr.read_bytes()
    cut_end = raw_ev.index(b"\n", raw_ev.index(b"EARLY_PROGRESS")) + 1
    with open(ev_tr, "r+b") as tf:
        tf.truncate(cut_end)
    monkeypatch.setattr(agy_manager_mod, "_recover_text_from_agy_events_open_file", orig_of)
    for res_tr in (await mgr.wait(j_tr["job_id"]), await fresh.wait(j_tr["job_id"])):
        assert res_tr["state"] == "failed"
        assert res_tr["final_text"] == ""

    # Replaced job dir never written to during wait() retry
    monkeypatch.setattr(agy_manager_mod, "_recover_text_from_agy_events_open_file", transient_eio_of)
    j_rep = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    assert (await mgr.wait(j_rep["job_id"]))["state"] == "failed"
    await asyncio.sleep(0.05)
    orig_dir = state / j_rep["job_id"]
    orig_dir.rename(tmp_path / "moved_agy_rep")
    orig_dir.mkdir()
    (orig_dir / "events.jsonl").write_text(
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "DECOY"}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(agy_manager_mod, "_recover_text_from_agy_events_open_file", orig_of)
    r_rep = await mgr.wait(j_rep["job_id"])
    assert r_rep["state"] == "failed"
    assert r_rep["final_text"] == ""
    assert sorted(p.name for p in orig_dir.iterdir()) == ["events.jsonl"]

    # Transient EMFILE open error keeps answer_unrecoverable=False and recovers read-only once cleared
    real_open = agy_manager_mod.os.open
    fail_emfile = [True]

    def flaky_open(path, flags, *args, **kwargs):
        if fail_emfile[0] and path == "events.jsonl" and (flags & os.O_ACCMODE) == os.O_RDONLY:
            raise OSError(errno.EMFILE, "Too many open files")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(agy_manager_mod.os, "open", flaky_open)
    j_em = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    assert (await mgr.wait(j_em["job_id"]))["state"] == "failed"
    assert mgr._jobs[j_em["job_id"]].replay_read_failed is True
    assert mgr._jobs[j_em["job_id"]].answer_unrecoverable is False
    fail_emfile[0] = False
    r_em_ok = await mgr.wait(j_em["job_id"])
    assert r_em_ok["state"] == "failed"
    assert r_em_ok["final_text"].startswith("AGY_RECOVERED_BIG:")
    monkeypatch.undo()

    # 4. Cancelled disk job preserves state="cancelled" on replay rejection; malformed events_ident fails closed
    canc_id = "agy-deadbeef11112222"
    (state / canc_id).mkdir(parents=True)
    (state / canc_id / "meta.json").write_text(
        json.dumps(
            {
                "job_id": canc_id,
                "conversation_id": "conv-canc",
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

    bad_id = "agy-deadbeef33334444"
    (state / bad_id).mkdir(parents=True)
    (state / bad_id / "events.jsonl").write_text(
        json.dumps({"event": "result", "result": {"conversation_id": "conv-bad", "status": "SUCCESS", "response": "BYPASS"}}) + "\n",
        encoding="utf-8",
    )
    (state / bad_id / "meta.json").write_text(
        json.dumps(
            {
                "job_id": bad_id,
                "conversation_id": None,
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
    with pytest.raises(ValueError, match="no valid recorded agy conversation_id"):
        await fresh.resume(job_id=bad_id, prompt="must not bypass")

    # 5. Verified orphan detection & pidfd-verified cancel
    orph_id = "agy-deadbeef55556666"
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
                    "conversation_id": "conv-orph",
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


@pytest.mark.asyncio
async def test_agy_child_process_strips_herdr_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_agy(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()

    monkeypatch.setenv("HERDR_ENV", "1")
    monkeypatch.setenv("HERDR_SOCKET_PATH", "/tmp/herdr.sock")
    monkeypatch.setenv("HERDR_PANE_ID", "w1M:p1")
    monkeypatch.setenv("HERDR_TAB_ID", "w1M:t1")
    monkeypatch.setenv("HERDR_WORKSPACE_ID", "w1M")
    monkeypatch.setenv("AGY_KEEP_TEST", "present")

    mgr = AgyJobManager(state_dir=tmp_path / "state", agy_bin=str(fake))
    try:
        started = await mgr.start(prompt="MODE=ECHO_HERDR_ENV", cwd=str(repo))
        done = await mgr.wait(started["job_id"])
        assert done["state"] == "done"
        assert done["final_text"] == "HERDR_KEYS=|KEEP=present"
    finally:
        await mgr.shutdown()
