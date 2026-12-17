"""Async tests for CodexJobManager using a deterministic fake codex binary."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from cli_agents_mcp.codex import manager as codex_manager_mod
from cli_agents_mcp.codex.manager import CodexJobManager
from cli_agents_mcp.runtime import (
    CALL_CHAIN_ENV_VAR,
    JOB_ENV_VAR,
    MAX_DEPTH_ENV_VAR,
    STATE_ENV_VAR,
    get_proc_start_time,
    has_live_group_members,
    sanitize_utf8_text,
    state_id_from_fd,
)


def _make_fake_codex(tmp_path: Path) -> Path:
    script = tmp_path / "fake_codex.py"
    script.write_text(
        f"""#!{sys.executable}
import json, os, subprocess, sys, time

args = sys.argv[1:]

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

prompt = sys.stdin.read() if ("-" in args and not sys.stdin.isatty()) else ""

is_resume = "resume" in args
is_review = "review" in args
tid = args[-2] if (is_resume and len(args) >= 2 and args[-1] == "-") else "tid-new-1"

emit({{"type": "thread.started", "thread_id": tid}})
emit({{"type": "turn.started"}})

if "MODE=STALL" in prompt:
    emit({{"type": "item.started", "item": {{"id": "r1", "type": "reasoning"}}}})
    time.sleep(30)
    sys.exit(0)

if "MODE=LEAK_CHILD" in prompt:
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    final = "CODEX_LEAK_CLEANED"
elif "MODE=SLOW_ALIVE" in prompt:
    for _ in range(5):
        emit({{"type": "item.updated", "item": {{"id": "r1", "type": "reasoning"}}}})
        time.sleep(0.25)
    final = "CODEX_ALIVE_OK"
elif "MODE=HUGE_LINE" in prompt:
    big = "Y" * 200_000
    emit({{"type": "item.completed", "item": {{"id": "c1", "type": "command_execution", "command": "cat big", "aggregated_output": big, "exit_code": 0}}}})
    final = "CODEX_HUGE_OK"
elif "MODE=FAIL" in prompt:
    emit({{"type": "turn.failed", "error": {{"message": "upstream 500"}}}})
    sys.exit(1)
elif "MODE=OVERSIZED_FINAL_RECOVERABLE" in prompt:
    emit({{"type": "item.completed", "item": {{"id": "m0", "type": "agent_message", "text": "EARLY_PROGRESS"}}}})
    final = "CODEX_RECOVERED_BIG:" + ("R" * 3500)
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    sys.exit(0)
elif "MODE=OVERSIZED_FINAL_EXCEEDS_REPLAY" in prompt:
    emit({{"type": "item.completed", "item": {{"id": "m0", "type": "agent_message", "text": "EARLY_PROGRESS"}}}})
    final = "CODEX_UNRECOVERABLE:" + ("U" * 10000)
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    sys.exit(0)
elif "MODE=LONG_TEXT" in prompt:
    final = "CODEX_LONG_" + ("C" * 240)
elif "MODE=TEXT_BEFORE_TYPE_OVERSIZED" in prompt:
    # Large item.completed where item.text precedes item.type="agent_message"!
    payload = "TEXT_FIRST_" + ("A" * 3500)
    line = '{{"type":"item.completed","item":{{"id":"m1","text":"' + payload + '","type":"agent_message"}}}}\\n'
    sys.stdout.write(line)
    sys.stdout.flush()
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    sys.exit(0)
elif "MODE=OVERSIZED_MCP_TOOL_AFTER_ANSWER" in prompt:
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": "REAL_CODEX_ANSWER"}}}})
    # Oversized mcp_tool_call item.completed (> replay cap) whose nested result contains agent_message JSON!
    emit({{"type": "item.completed", "item": {{"id": "t1", "type": "mcp_tool_call", "server": "s", "tool": "t", "result": json.dumps({{"type": "agent_message", "text": "FAKE_NESTED"}}) + ("M" * 12000)}}}})
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    sys.exit(0)
elif "MODE=NONZERO_OVERSIZED_FINAL" in prompt:
    emit({{"type": "item.completed", "item": {{"id": "m0", "type": "agent_message", "text": "EARLY_PROGRESS"}}}})
    final = "NONZERO_RECOVERED:" + ("Z" * 3500)
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
    sys.exit(1)
elif "MODE=NONZERO_OVERSIZED_UNRECOVERABLE" in prompt:
    emit({{"type": "item.completed", "item": {{"id": "m0", "type": "agent_message", "text": "EARLY_PROGRESS"}}}})
    final = "NONZERO_TOO_BIG:" + ("U" * 10000)
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
    sys.exit(1)
elif "MODE=RESULT_FIRST_OVERSIZED_MCP_TOOL" in prompt:
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": "REAL_CODEX_AFTER_RESULT_FIRST"}}}})
    # Oversized result-first mcp_tool_call (> replay cap) with >1000B trailing arguments after type!
    res_blob = json.dumps({{"type": "agent_message", "text": "FAKE_IN_RESULT"}}) + ("M" * 12000)
    args_blob = "A" * 1500
    line = '{{"type":"item.completed","item":{{"id":"t1","result":' + json.dumps(res_blob) + ',"type":"mcp_tool_call","arguments":' + json.dumps(args_blob) + '}}}}\\n'
    sys.stdout.write(line)
    sys.stdout.flush()
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    sys.exit(0)
elif "MODE=OVERSIZED_AGENT_QUOTING_MCP_TOOL" in prompt:
    emit({{"type": "item.completed", "item": {{"id": "m0", "type": "agent_message", "text": "EARLY_PROGRESS"}}}})
    body = json.dumps({{"type": "mcp_tool_call", "note": "quoted inside real agent answer"}}) + ("Q" * 12000)
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": body}}}})
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    sys.exit(0)
elif "MODE=ECHO_CALL_CHAIN" in prompt:
    final = (
        "CODEX_CHAIN="
        + os.environ.get("CLI_AGENTS_MCP_CALL_CHAIN", "")
        + "|MAX_DEPTH="
        + os.environ.get("CLI_AGENTS_MCP_MAX_DEPTH", "")
    )
elif "MODE=EXIT0_TURN_FAILED_OVERSIZED" in prompt:
    final = "FAILED_TURN_BIG:" + ("F" * 3500)
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
    emit({{"type": "turn.failed", "error": {{"message": "upstream turn failed despite exit 0"}}}})
    sys.exit(0)
elif is_review:
    final = "REVIEW_OK|ARGV:" + " ".join(args) + "|PROMPT:" + prompt
elif is_resume:
    final = "RESUME_OK|ARGV:" + " ".join(args) + "|PROMPT:" + prompt
else:
    emit({{"type": "item.completed", "item": {{"id": "f1", "type": "file_change", "changes": [{{"path": "mod.py", "kind": "update"}}], "status": "completed"}}}})
    final = "EXEC_OK:" + prompt + "|ARGV:" + " ".join(args)

emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
emit({{"type": "turn.completed", "usage": {{"input_tokens": 500, "cached_input_tokens": 200, "output_tokens": 40, "reasoning_output_tokens": 10}}}})
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_codex_list_models_from_toml_and_catalog(tmp_path: Path) -> None:
    codex_home = tmp_path / ".codex"
    codex_home.mkdir()
    catalog = codex_home / "models.json"
    catalog.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "gpt-6.2-sol",
                        "display_name": "GPT 6.2 Sol",
                        "default_reasoning_level": "medium",
                        "context_window": 922000,
                        "supported_reasoning_levels": [{"effort": "low"}, {"effort": "xhigh"}],
                    },
                    {
                        "slug": "gpt-6.2-astra",
                        "display_name": "GPT 6.2 Astra",
                        "default_reasoning_level": "high",
                        "context_window": 922000,
                        "supported_reasoning_levels": [{"effort": "high"}, {"effort": "max"}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (codex_home / "config.toml").write_text(
        f'model = "gpt-6.2-sol"\n'
        f'model_reasoning_effort = "xhigh"\n'
        f'sandbox_mode = "workspace-write"\n'
        f'api_key = "<test-api-key>"\n'
        f'model_catalog_json = "{catalog}"\n',
        encoding="utf-8",
    )

    mgr = CodexJobManager(state_dir=tmp_path / "state", codex_home=codex_home)
    res = mgr.list_models(query="sol")
    assert "<test-api-key>" not in json.dumps(res)
    assert res["configured"]["model"] == "gpt-6.2-sol"
    assert res["total_matched"] == 1
    assert res["models"][0]["slug"] == "gpt-6.2-sol"
    assert res["models"][0]["efforts"] == ["low", "xhigh"]


@pytest.mark.parametrize("skip_check", [True, False])
async def test_codex_resume_preserves_launch_options_across_restart(tmp_path: Path, skip_check: bool) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    extra = tmp_path / "extra"
    extra.mkdir()
    state = tmp_path / "state"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake))
    try:
        started = await mgr.start(
            cwd=str(repo), prompt="start", add_dirs=["../extra"], skip_git_repo_check=skip_check,
            worktree=True, idle_timeout_sec=45,
        )
        jid = started["job_id"]
        first = await mgr.wait(jid)
        assert "--worktree" in first["final_text"]
        assert f"--add-dir {extra}" in first["final_text"]
        await mgr.wait(jid, idle_timeout_sec=0)
        assert mgr.status(jid)["idle_timeout_sec"] == 45
    finally:
        await mgr.shutdown()

    restarted = CodexJobManager(state_dir=state, codex_bin=str(fake))
    try:
        resumed = await restarted.resume(job_id=jid, prompt="follow-up")
        result = await restarted.wait(resumed["job_id"])
        assert result["state"] == "done"
        assert f"--add-dir {extra} resume" in result["final_text"]
        assert ("--skip-git-repo-check" in result["final_text"]) is skip_check
        assert "--worktree" not in result["final_text"]
        assert restarted.status(resumed["job_id"])["idle_timeout_sec"] == 45
    finally:
        await restarted.shutdown()


@pytest.mark.asyncio
async def test_codex_start_review_resume_profile_schema_and_security(tmp_path: Path) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    schema = repo / "schema.json"
    schema.write_text('{"type": "object"}', encoding="utf-8")

    mgr = CodexJobManager(
        state_dir=tmp_path / "state",
        codex_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.5,
        reader_eof_grace_sec=0.3,
    )

    # 1. Start with relative output_schema (resolved against cwd!) and named profile
    started = await mgr.start(
        prompt="implement feature",
        cwd=str(repo),
        model="gpt-6.2-sol",
        reasoning_effort="xhigh",
        sandbox="workspace-write",
        profile="ci-prof",
        output_schema="schema.json",
    )
    job_dir = tmp_path / "state" / started["job_id"]
    assert stat.S_IMODE(job_dir.stat().st_mode) == 0o700

    res = await mgr.wait(started["job_id"])
    assert res["state"] == "done"
    assert res["thread_id"] == "tid-new-1"
    assert res["touched_files"] == ["mod.py"]
    assert f"--output-schema {schema.resolve()}" in res["final_text"]
    assert "-p ci-prof" in res["final_text"]
    assert " -o " not in res["final_text"]
    assert "out_tmp_dir" not in json.loads((job_dir / "meta.json").read_text())

    # 2. Resume preserves profile and places -p BEFORE resume (and passes no -o flag)
    resumed = await mgr.resume(job_id=started["job_id"], prompt="fix test", reasoning_effort="high")
    resumed_res = await mgr.wait(resumed["job_id"])
    assert resumed_res["state"] == "done"
    assert "exec -p ci-prof resume" in resumed_res["final_text"]
    assert "tid-new-1" in resumed_res["final_text"]
    assert " -o " not in resumed_res["final_text"]

    # 3. Simultaneous concurrent resumes (same manager AND cross-manager sharing state_dir)
    r1, r2 = await asyncio.gather(
        mgr.resume(job_id=started["job_id"], prompt="MODE=STALL", idle_timeout_sec=60),
        mgr.resume(job_id=started["job_id"], prompt="second follow"),
        return_exceptions=True,
    )
    successes = [r for r in (r1, r2) if isinstance(r, dict)]
    errors = [r for r in (r1, r2) if isinstance(r, ValueError)]
    assert len(successes) == 1
    assert len(errors) == 1

    mgr2 = CodexJobManager(state_dir=tmp_path / "state", codex_bin=str(fake))
    with pytest.raises(ValueError, match="already has an active job"):
        await mgr2.resume(job_id=started["job_id"], prompt="cross-server")
    await mgr.cancel(successes[0]["job_id"])
    await mgr2.shutdown()

    # 3b. Slow progress callback does not lose final output
    slow = await mgr.start(prompt="slow check", cwd=str(repo))

    async def slow_cb(seq: int, msg: str) -> None:
        await asyncio.sleep(5.0)

    slow_res = await asyncio.wait_for(mgr.wait(slow["job_id"], progress_cb=slow_cb), timeout=5.0)
    assert slow_res["state"] == "done"
    assert "EXEC_OK:slow check" in slow_res["final_text"]

    # 4. Review rejects prompt combined with explicit target
    rev = await mgr.review(cwd=str(repo), uncommitted=True, model="gpt-6.2-astra", reasoning_effort="high")
    rev_res = await mgr.wait(rev["job_id"])
    assert rev_res["state"] == "done"
    assert "review --uncommitted" in rev_res["final_text"]
    assert " -o " not in rev_res["final_text"]

    with pytest.raises(ValueError, match="at most one"):
        await mgr.review(cwd=str(repo), uncommitted=True, prompt="focus on auth")
    with pytest.raises(ValueError, match="at most one"):
        await mgr.review(cwd=str(repo), base="main", prompt="focus on auth")

    # 5. Path traversal rejected; crash recovery reads thread_id from events.jsonl and text from last_message.txt
    with pytest.raises(ValueError, match="Invalid job_id"):
        mgr.status("../bad")

    crash_id = "codex-deadbeef01"
    crash_dir = tmp_path / "state" / crash_id
    crash_dir.mkdir(parents=True)
    (crash_dir / "events.jsonl").write_text(
        json.dumps({"type": "thread.started", "thread_id": "tid-from-log"}) + "\n",
        encoding="utf-8",
    )
    (crash_dir / "last_message.txt").write_text("RECOVERED_LAST_MSG", encoding="utf-8")
    (crash_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": crash_id,
                "thread_id": None,
                "kind": "exec",
                "state": "running",
                "pid": 99999999,
                "owner_pid": 99999999,
                "cwd": str(repo),
                "sandbox": "read-only",
                "telemetry": {},
                "events_path": str(crash_dir / "events.jsonl"),
                "final_text_path": str(crash_dir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    crash_wait = await mgr.wait(crash_id)
    assert crash_wait["state"] == "failed"
    assert crash_wait["final_text"] == "RECOVERED_LAST_MSG"

    # Resume recovers tid-from-log from events.jsonl!
    rec_resume = await mgr.resume(job_id=crash_id, prompt="continue")
    rec_res = await mgr.wait(rec_resume["job_id"])
    assert "tid-from-log" in rec_res["final_text"]

    # 6. Surviving descendant holding stdout does not hang wait()
    leak = await mgr.start(prompt="MODE=LEAK_CHILD", cwd=str(repo))
    leak_res = await asyncio.wait_for(mgr.wait(leak["job_id"]), timeout=5.0)
    assert leak_res["state"] == "done"
    assert leak_res["final_text"] == "CODEX_LEAK_CLEANED"

    # 7. Idle timeout vs active streaming + oversized line + failure
    stalled = await mgr.start(prompt="MODE=STALL", cwd=str(repo), idle_timeout_sec=1)
    assert (await mgr.wait(stalled["job_id"]))["state"] == "stalled"
    # Verify thread_id was force-persisted immediately on thread.started!
    stalled_meta = json.loads((tmp_path / "state" / stalled["job_id"] / "meta.json").read_text())
    assert stalled_meta["thread_id"] == "tid-new-1"

    alive = await mgr.start(prompt="MODE=SLOW_ALIVE", cwd=str(repo), idle_timeout_sec=1)
    assert (await mgr.wait(alive["job_id"]))["final_text"] == "CODEX_ALIVE_OK"

    huge = await mgr.start(prompt="MODE=HUGE_LINE", cwd=str(repo))
    assert (await mgr.wait(huge["job_id"]))["final_text"] == "CODEX_HUGE_OK"

    fail = await mgr.start(prompt="MODE=FAIL", cwd=str(repo))
    fail_res = await mgr.wait(fail["job_id"])
    assert fail_res["state"] == "failed"
    assert "upstream 500" in (fail_res.get("error") or "")

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_codex_round4_private_output_partial_prefix_events_fallback_and_orphan_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    state = tmp_path / "state"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. Normal exec captures authoritative stdout agent_message -> events.jsonl -> final.txt without -o
    normal = await mgr.start(prompt="stdout only check", cwd=str(repo))
    n_res = await mgr.wait(normal["job_id"])
    assert n_res["state"] == "done"
    assert " -o " not in n_res["final_text"]
    assert not (state / normal["job_id"] / "last_message.txt").exists()
    assert (state / normal["job_id"] / "final.txt").read_text(encoding="utf-8") == n_res["final_text"]

    # 2. Disk wait() recovers agent_message from events.jsonl and ignores corrupt legacy last_message.txt
    ev_id = "codex-deadbeef99"
    ev_dir = state / ev_id
    ev_dir.mkdir(parents=True)
    (ev_dir / "events.jsonl").write_text(
        json.dumps({"type": "thread.started", "thread_id": "tid-ev-only"}) + "\n"
        + json.dumps({"type": "item.completed", "item": {"id": "c1", "type": "command_execution", "aggregated_output": "Z" * 100_000}}) + "\n"
        + json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "RECOVERED_CODEX_EVENTS"}}) + "\n",
        encoding="utf-8",
    )
    # Truncated UTF-8 in legacy last_message.txt must be ignored whenever events.jsonl has agent_message
    (ev_dir / "last_message.txt").write_bytes(b"answer \xe4\xb8")
    (ev_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": ev_id,
                "thread_id": "tid-ev-only",
                "kind": "exec",
                "state": "running",
                "terminated": False,
                "pid": 99999999,
                "proc_start_time": 1,
                "launch_provenance": "env",
                "owner_pid": 99999999,
                "owner_start_time": 1,
                "cwd": str(repo),
                "sandbox": "read-only",
                "telemetry": {},
                "events_path": str(ev_dir / "events.jsonl"),
                "final_text_path": str(ev_dir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    ev_wait = await mgr.wait(ev_id)
    assert ev_wait["state"] == "failed"
    assert ev_wait["final_text"] == "RECOVERED_CODEX_EVENTS"

    # 3. Orphaned follow-up on same thread_id blocks resuming completed parent
    orph_id = "codex-feedface02"
    o_env = dict(os.environ)
    o_env[JOB_ENV_VAR] = orph_id
    o_env[STATE_ENV_VAR] = state_id_from_fd(mgr._state_root_fd) or ""
    o_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=o_env,
        start_new_session=True,
    )
    try:
        o_dir = state / orph_id
        o_dir.mkdir(parents=True)
        (o_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": orph_id,
                    "parent_job_id": normal["job_id"],
                    "thread_id": n_res["thread_id"],
                    "kind": "resume",
                    "state": "running",
                    "terminated": False,
                    "pid": o_proc.pid,
                    "proc_start_time": get_proc_start_time(o_proc.pid),
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(repo),
                    "sandbox": "workspace-write",
                    "telemetry": {},
                    "events_path": str(o_dir / "events.jsonl"),
                    "final_text_path": str(o_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="active or orphaned job"):
            await mgr.resume(job_id=normal["job_id"], prompt="overlapping thread!")

        cancel_res = await mgr.cancel(orph_id)
        assert cancel_res["state"] == "cancelled"
        assert cancel_res["terminated"] is True
        o_proc.wait(timeout=3.0)
    finally:
        if o_proc.poll() is None:
            o_proc.kill()
            o_proc.wait()

    # 4. Symlinked .locks must NOT chmod target outside state_dir
    victim = tmp_path / "codex_victim"
    victim.mkdir(mode=0o755)
    os.chmod(victim, 0o755)
    bad_state = tmp_path / "codex_bad_state"
    bad_state.mkdir()
    (bad_state / ".locks").symlink_to(victim)
    with pytest.raises(OSError, match="symlink|non-directory"):
        CodexJobManager(state_dir=bad_state, codex_bin=str(fake))
    assert stat.S_IMODE(victim.stat().st_mode) == 0o755

    # 5. Cache eviction retains job when final.txt failed to persist
    monkeypatch.setattr(codex_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)
    real_write_text = codex_manager_mod.atomic_write_artifact_text

    def fail_final_txt(dir_fd, filename, content):
        if filename == "final.txt":
            raise OSError("Disk quota exceeded")
        return real_write_text(dir_fd, filename, content)

    monkeypatch.setattr(codex_manager_mod, "atomic_write_artifact_text", fail_final_txt)
    unsaved = await mgr.start(prompt="keep codex answer", cwd=str(repo))
    await mgr.wait(unsaved["job_id"])
    monkeypatch.setattr(codex_manager_mod, "atomic_write_artifact_text", real_write_text)
    for i in range(3):
        j = await mgr.start(prompt=f"rollover {i}", cwd=str(repo))
        await mgr.wait(j["job_id"])
    assert unsaved["job_id"] in mgr._jobs
    assert "EXEC_OK:keep codex answer" in (await mgr.wait(unsaved["job_id"]))["final_text"]

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_codex_round5_replay_cancellation_truncation_and_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    state = tmp_path / "r5_codex_state"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [Finding #1] Cancelling Codex replay mid-thread does NOT double-close ev_fd
    c_ev_id = "codex-deadbeef36"
    c_ev_dir = state / c_ev_id
    c_ev_dir.mkdir(parents=True)
    (c_ev_dir / "events.jsonl").write_text(
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "CODEX_EV_OK"}}) + "\n",
        encoding="utf-8",
    )
    w_started = threading.Event()
    w_release = threading.Event()
    w_info: dict[str, object] = {}
    orig_codex_replay = codex_manager_mod._recover_text_from_codex_events_open_file

    def blocking_codex_replay(fobj):
        fd_num = fobj.fileno()
        w_started.set()
        w_release.wait(timeout=5.0)
        w_info["ino"] = os.fstat(fd_num).st_ino
        out = orig_codex_replay(fobj)
        w_info["closed"] = fobj.closed
        return out

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", blocking_codex_replay)
    c_task = asyncio.create_task(
        codex_manager_mod._recover_text_from_codex_events_async(mgr._root_ref(), c_ev_id)
    )
    while not w_started.is_set():
        await asyncio.sleep(0.01)
    c_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await c_task
    w_release.set()
    for _ in range(100):
        if "closed" in w_info:
            break
        await asyncio.sleep(0.02)
    assert w_info.get("ino") == (c_ev_dir / "events.jsonl").stat().st_ino
    assert w_info.get("closed") is True
    monkeypatch.undo()

    # 5. [Finding #5] Oversized matching replay recovers > live limit (<= replay cap) and fails explicitly if > replay cap
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    c_rec = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    c_rec_res = await mgr.wait(c_rec["job_id"])
    assert c_rec_res["state"] == "done"
    assert c_rec_res["final_text"].startswith("CODEX_RECOVERED_BIG:")

    c_big = await mgr.start(prompt="MODE=OVERSIZED_FINAL_EXCEEDS_REPLAY", cwd=str(repo))
    c_big_res = await mgr.wait(c_big["job_id"])
    assert c_big_res["state"] == "failed"
    assert c_big_res["final_text"] != "EARLY_PROGRESS"
    assert "events.jsonl" in (c_big_res.get("error") or "")
    monkeypatch.undo()

    # 6. [Finding #3b] Live job with surviving descendant sets terminated=False and is NOT evicted
    monkeypatch.setattr(codex_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)
    real_drain = codex_manager_mod.drain_readers_after_exit

    async def fake_drain_false(*args, **kwargs) -> bool:
        await real_drain(*args, **kwargs)
        return False

    monkeypatch.setattr(codex_manager_mod, "drain_readers_after_exit", fake_drain_false)
    surv = await mgr.start(prompt="surviving descendant", cwd=str(repo))
    await mgr.wait(surv["job_id"])
    assert mgr._jobs[surv["job_id"]].terminated is False
    assert json.loads((state / surv["job_id"] / "meta.json").read_text())["terminated"] is False
    monkeypatch.setattr(codex_manager_mod, "drain_readers_after_exit", real_drain)
    for i in range(3):
        j = await mgr.start(prompt=f"c_roll {i}", cwd=str(repo))
        await mgr.wait(j["job_id"])
    assert surv["job_id"] in mgr._jobs
    monkeypatch.undo()

    # 7. [Finding #9] Legacy cancelled/stalled without finished_at -> orphaned_unverified
    leg_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        for suffix, st_name in (("37", "cancelled"), ("38", "stalled")):
            lid = f"codex-deadbeef{suffix}"
            ldir = state / lid
            ldir.mkdir(parents=True)
            (ldir / "meta.json").write_text(
                json.dumps(
                    {
                        "job_id": lid,
                        "thread_id": f"tid-leg-{suffix}",
                        "kind": "exec",
                        "state": st_name,
                        "pid": leg_proc.pid,
                        "owner_pid": 99999999,
                        "cwd": str(repo),
                        "sandbox": "read-only",
                        "telemetry": {},
                        "events_path": str(ldir / "events.jsonl"),
                        "final_text_path": str(ldir / "final.txt"),
                    }
                ),
                encoding="utf-8",
            )
            assert mgr.status(lid)["state"] == "orphaned_unverified"
            with pytest.raises(RuntimeError, match="legacy/unverified"):
                await mgr.wait(lid)
            c_res = await mgr.cancel(lid)
            assert c_res["state"] == "orphaned_unverified"
            assert c_res["terminated"] is False
            assert leg_proc.poll() is None
    finally:
        leg_proc.kill()
        leg_proc.wait()

    await mgr.shutdown()

    # 8. [Finding #8] Replaced state_dir returns FULL untruncated final_text inline (in-memory & disk wait)
    monkeypatch.setattr(codex_manager_mod, "FINAL_TEXT_INLINE_LIMIT", 64)
    pin_state = tmp_path / "codex_pin_state"
    pin_mgr = CodexJobManager(state_dir=pin_state, codex_bin=str(fake), cancel_grace_sec=0.3)
    long_job = await pin_mgr.start(prompt="MODE=LONG_TEXT", cwd=str(repo))
    long_res = await pin_mgr.wait(long_job["job_id"])
    assert long_res["state"] == "done"
    assert long_res.get("final_text_truncated") is True
    assert long_res.get("final_text_path") == str(pin_state / long_job["job_id"] / "final.txt")

    moved = tmp_path / "codex_pin_moved"
    decoy = tmp_path / "codex_pin_decoy"
    (decoy / long_job["job_id"]).mkdir(parents=True)
    (decoy / long_job["job_id"] / "final.txt").write_text("DECOY_CODEX", encoding="utf-8")
    pin_state.rename(moved)
    pin_state.symlink_to(decoy)

    mem_res = await pin_mgr.wait(long_job["job_id"])
    assert mem_res["final_text"].startswith("CODEX_LONG_")
    assert len(mem_res["final_text"]) == len("CODEX_LONG_") + 240
    assert "final_text_truncated" not in mem_res
    assert "final_text_path" not in mem_res

    pin_mgr._jobs.pop(long_job["job_id"], None)
    disk_res = await pin_mgr.wait(long_job["job_id"])
    assert disk_res["final_text"].startswith("CODEX_LONG_")
    assert len(disk_res["final_text"]) == len("CODEX_LONG_") + 240
    assert "final_text_truncated" not in disk_res
    assert "final_text_path" not in disk_res
    await pin_mgr.shutdown()


@pytest.mark.asyncio
async def test_codex_round5_consolidation_text_before_type_and_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_c5"
    repo.mkdir()
    state = tmp_path / "state_c5"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [Item #18] Codex replay recovers oversized item.completed even when item.text precedes item.type
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    tbt = await mgr.start(prompt="MODE=TEXT_BEFORE_TYPE_OVERSIZED", cwd=str(repo))
    tbt_res = await mgr.wait(tbt["job_id"])
    assert tbt_res["state"] == "done"
    assert tbt_res["final_text"].startswith("TEXT_FIRST_")
    assert len(tbt_res["final_text"]) > 3500
    monkeypatch.undo()

    # 2. [Item #19] Lone UTF-16 surrogate in streamed text is sanitized cleanly without UnicodeEncodeError
    assert sanitize_utf8_text("bad \ud800 end") == "bad \ufffd end"

    # 3. [Item #5] Cancelling Codex supervisor kills child before setting done_event
    j_sup = await mgr.start(prompt="MODE=STALL", cwd=str(repo), idle_timeout_sec=60)
    sup_job = mgr._jobs[j_sup["job_id"]]
    assert sup_job.supervisor_task is not None and sup_job.pid is not None
    await asyncio.sleep(0.05)  # Let _supervise_job enter wait_for_leader_exit + readers
    sup_job.supervisor_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sup_job.supervisor_task
    assert sup_job.done_event.is_set()
    assert sup_job.terminated is True
    assert not has_live_group_members(sup_job.pid)

    # 4. [Item #6] Shutdown drains cleanly and rejects new starts
    await mgr.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr.start(prompt="after shutdown", cwd=str(repo))


@pytest.mark.asyncio
async def test_round7_codex_simplification_and_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_r7"
    repo.mkdir()
    state = tmp_path / "state_r7"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [R7 #2.4a] Oversized mcp_tool_call item.completed (> replay cap) containing {"kind":"agent_message"}
    #    must NOT fail job as a lost agent_message!
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_mcp = await mgr.start(prompt="MODE=OVERSIZED_MCP_TOOL_AFTER_ANSWER", cwd=str(repo))
    mcp_res = await mgr.wait(j_mcp["job_id"])
    assert mcp_res["state"] == "done"
    assert mcp_res["final_text"] == "REAL_CODEX_ANSWER"
    monkeypatch.undo()

    # 2. [R7 #1] Legacy read-only job_dir/last_message.txt fallback when final.txt is absent
    #    and events.jsonl has no agent_message (file is NEVER unlinked/modified)
    leg_id = "codex-deadbeef81"
    leg_jdir = state / leg_id
    leg_jdir.mkdir(parents=True)
    (leg_jdir / "last_message.txt").write_text("LEGACY_READONLY_LAST_MSG", encoding="utf-8")
    (leg_jdir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": leg_id,
                "thread_id": "tid-leg-compat",
                "kind": "exec",
                "state": "done",
                "terminated": True,
                "finished_at": 1700000000.0,
                "pid": 99999999,
                "proc_start_time": 1,
                "launch_provenance": "env",
                "owner_pid": 99999999,
                "owner_start_time": 1,
                "cwd": str(repo),
                "sandbox": "workspace-write",
                "telemetry": {},
                "events_path": str(leg_jdir / "events.jsonl"),
                "final_text_path": str(leg_jdir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    leg_res = await mgr.wait(leg_id)
    assert leg_res["state"] == "done"
    assert leg_res["final_text"] == "LEGACY_READONLY_LAST_MSG"
    assert (leg_jdir / "last_message.txt").is_file()

    # 3. [R7 #2.5c] Peer cancel() on finished owner's surviving verified helper preserves original disk error (None)
    peer_id = "codex-deadbeef98765432"
    peer_env = dict(os.environ)
    peer_env[JOB_ENV_VAR] = peer_id
    peer_env[STATE_ENV_VAR] = state_id_from_fd(mgr._state_root_fd) or ""
    peer_helper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=peer_env,
        start_new_session=True,
    )
    try:
        peer_dir = state / peer_id
        peer_dir.mkdir(parents=True)
        (peer_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": peer_id,
                    "thread_id": "tid-peer",
                    "kind": "exec",
                    "state": "done",
                    "error": None,
                    "terminated": False,
                    "finished_at": 1700000000.0,
                    "pid": peer_helper.pid,
                    "proc_start_time": get_proc_start_time(peer_helper.pid),
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(repo),
                    "sandbox": "workspace-write",
                    "telemetry": {},
                }
            ),
            encoding="utf-8",
        )
        p_cancel = await mgr.cancel(peer_id)
        peer_helper.wait(timeout=3.0)
        assert p_cancel["state"] == "done"
        assert p_cancel["terminated"] is True
        disk_meta = json.loads((peer_dir / "meta.json").read_text())
        assert disk_meta["state"] == "done"
        assert disk_meta["terminated"] is True
        assert disk_meta.get("error") is None
    finally:
        if peer_helper.poll() is None:
            peer_helper.kill()
            peer_helper.wait()

    # 4. [R7 #2.5a] Unsaved final.txt is retried during shutdown() BEFORE closing job_dir_fd
    real_write_text = codex_manager_mod.atomic_write_artifact_text
    fail_final = [True]

    def flaky_final(dir_fd, filename, content):
        if filename == "final.txt" and fail_final[0]:
            raise OSError("ENOSPC final")
        return real_write_text(dir_fd, filename, content)

    monkeypatch.setattr(codex_manager_mod, "atomic_write_artifact_text", flaky_final)
    j_unsaved = await mgr.start(prompt="MODE=LONG_TEXT", cwd=str(repo))
    res1 = await mgr.wait(j_unsaved["job_id"])
    assert res1["state"] == "done"
    assert mgr._jobs[j_unsaved["job_id"]].final_text_saved is False
    assert not (state / j_unsaved["job_id"] / "final.txt").exists()
    fail_final[0] = False
    monkeypatch.undo()

    # 5. [R7 #2.3] Interrupted shutdown() #1 + second shutdown() #2 waits for running replay thread
    #    before closing _state_root_fd!
    rep_started = threading.Event()
    rep_release = threading.Event()
    fd_valid_at_exit: list[bool] = []
    orig_open_file = codex_manager_mod._recover_text_from_codex_events_open_file

    def blocking_worker(fobj):
        rep_started.set()
        rep_release.wait(timeout=5.0)
        try:
            fd_valid_at_exit.append(mgr._state_root_fd is not None and os.fstat(mgr._state_root_fd).st_ino > 0)
        except OSError:
            fd_valid_at_exit.append(False)
        return orig_open_file(fobj)

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", blocking_worker)
    replay_task = asyncio.create_task(mgr._recover_events_async(j_mcp["job_id"]))
    while not rep_started.is_set():
        await asyncio.sleep(0.01)

    sd1 = asyncio.create_task(mgr.shutdown())
    await asyncio.sleep(0.05)
    assert not sd1.done()
    sd1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sd1
    assert mgr._state_root_fd is not None

    sd2 = asyncio.create_task(mgr.shutdown())
    await asyncio.sleep(0.05)
    assert not sd2.done()
    rep_release.set()
    await asyncio.wait_for(sd2, timeout=5.0)
    await asyncio.gather(replay_task, return_exceptions=True)
    assert fd_valid_at_exit == [True]
    assert mgr._state_root_fd is None
    # Verify [R7 #2.5a]: shutdown() retried unsaved final.txt BEFORE closing job_dir_fd!
    assert (state / j_unsaved["job_id"] / "final.txt").read_text(encoding="utf-8").startswith("CODEX_LONG_")
    monkeypatch.undo()

    # 6. shutdown() gates new disk replays
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr._recover_events_async(j_mcp["job_id"])


@pytest.mark.asyncio
async def test_round8_codex_header_filter_ident_replay_and_nonzero_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_r8"
    repo.mkdir()
    state = tmp_path / "state_r8"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [R8 #5] _codex_replay_header_matches excludes all non-agent item types (before payload keys)
    #    even when nested result contains {"type":"agent_message"}, while preserving agent_message discussing mcp_tool_call
    for non_agent in ("command_execution", "mcp_tool_call", "file_change", "web_search", "reasoning"):
        hdr = (
            f'{{"type":"item.completed","item":{{"id":"x","type":"{non_agent}",'
            f'"result":"{{\\"type\\":\\"agent_message\\"}}"}}}}'
        ).encode()
        assert codex_manager_mod._codex_replay_header_matches(hdr) is False
    agent_discussing_tool = (
        b'{"type":"item.completed","item":{"id":"m1","type":"agent_message",'
        b'"text":"example \\"type\\":\\"mcp_tool_call\\""}}'
    )
    assert codex_manager_mod._codex_replay_header_matches(agent_discussing_tool) is True

    # 2. [R8 #7] Codex nonzero exit STILL replays oversized recoverable final message after earlier progress!
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_nz = await mgr.start(prompt="MODE=NONZERO_OVERSIZED_FINAL", cwd=str(repo))
    nz_res = await mgr.wait(j_nz["job_id"])
    assert nz_res["state"] == "failed"
    assert nz_res["final_text"].startswith("NONZERO_RECOVERED:")
    monkeypatch.undo()

    # 3. [R8 #3] Live replay verifies expected_ident=job.events_ident and refuses rotated decoy events.jsonl!
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    real_open_append = codex_manager_mod.open_artifact_append
    rot_jid: list[str] = []

    class _RotateDecoyOnClose:
        def __init__(self, inner, path: Path):
            self._inner = inner
            self._path = path

        def write(self, data: bytes) -> int:
            return self._inner.write(data)

        def flush(self) -> None:
            self._inner.flush()

        def fileno(self) -> int:
            return self._inner.fileno()

        def close(self) -> None:
            self._inner.close()
            self._path.rename(self._path.with_name("events.jsonl.orig"))
            self._path.write_text(
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {"id": "m1", "type": "agent_message", "text": "DECOY_ROTATED_CODEX"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

    orig_create = mgr._create_job_dir

    def spy_create(job_id: str):
        rot_jid.clear()
        rot_jid.append(job_id)
        return orig_create(job_id)

    def open_append_rot(dir_fd, filename):
        f = real_open_append(dir_fd, filename)
        if filename == "events.jsonl" and f is not None and rot_jid:
            return _RotateDecoyOnClose(f, state / rot_jid[0] / "events.jsonl")
        return f

    monkeypatch.setattr(mgr, "_create_job_dir", spy_create)
    monkeypatch.setattr(codex_manager_mod, "open_artifact_append", open_append_rot)
    j_dec = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    dec_res = await mgr.wait(j_dec["job_id"])
    assert dec_res["state"] == "failed"
    assert "DECOY_ROTATED_CODEX" not in dec_res["final_text"]
    assert not (state / j_dec["job_id"] / "final.txt").exists()
    monkeypatch.undo()

    # 4. [R8 #4] job.active_replays blocks cache eviction while replay worker is active
    monkeypatch.setattr(codex_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)
    j_act = await mgr.start(prompt="codex active replay", cwd=str(repo))
    await mgr.wait(j_act["job_id"])
    act_job = mgr._jobs[j_act["job_id"]]
    act_job.job_dir_fd = os.open(state / j_act["job_id"], os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    rep_started = threading.Event()
    rep_release = threading.Event()
    orig_of = codex_manager_mod._recover_text_from_codex_events_open_file

    def hold_replay(fobj):
        rep_started.set()
        rep_release.wait(timeout=5.0)
        return orig_of(fobj)

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", hold_replay)
    rep_t = asyncio.create_task(mgr._recover_events_async(j_act["job_id"], job=act_job))
    while not rep_started.is_set():
        await asyncio.sleep(0.01)
    assert act_job.active_replays == 1
    for i in range(2):
        jn = await mgr.start(prompt=f"codex evict {i}", cwd=str(repo))
        await mgr.wait(jn["job_id"])
    assert j_act["job_id"] in mgr._jobs
    assert act_job.job_dir_fd is not None
    rep_release.set()
    await asyncio.wait_for(rep_t, timeout=5.0)
    assert act_job.active_replays == 0
    monkeypatch.undo()

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_round9_codex_result_first_tail_eio_nonzero_and_persisted_events_ident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_r9"
    repo.mkdir()
    state = tmp_path / "state_r9"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [R9 #5b] Result-first oversized mcp_tool_call (> replay cap) with nested {"type":"agent_message"}
    #    is excluded by tail_window and does NOT falsely fail the job!
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_rf = await mgr.start(prompt="MODE=RESULT_FIRST_OVERSIZED_MCP_TOOL", cwd=str(repo))
    rf_res = await mgr.wait(j_rf["job_id"])
    assert rf_res["state"] == "done"
    assert rf_res["final_text"] == "REAL_CODEX_AFTER_RESULT_FIRST"

    # 2. [R9 #4] Nonzero-exit with unrecoverable oversized final message clears stale EARLY_PROGRESS
    j_nz_big = await mgr.start(prompt="MODE=NONZERO_OVERSIZED_UNRECOVERABLE", cwd=str(repo))
    nz_big_res = await mgr.wait(j_nz_big["job_id"])
    assert nz_big_res["state"] == "failed"
    assert nz_big_res["final_text"] == ""
    assert not (state / j_nz_big["job_id"] / "final.txt").exists()
    monkeypatch.undo()

    # 3. [R9 #3] Replay EIO discards partial earlier progress and flags read_error=True
    class _EioFile:
        def __init__(self) -> None:
            self._calls = 0

        def read(self, _n: int = -1) -> bytes:
            self._calls += 1
            if self._calls == 1:
                return (
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {"id": "m0", "type": "agent_message", "text": "PARTIAL_CODEX_EIO"},
                        }
                    ).encode()
                    + b"\n"
                )
            raise OSError(errno.EIO, "Input/output error")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    eio_text, _, eio_err = codex_manager_mod._recover_text_from_codex_events_open_file(_EioFile())  # type: ignore[arg-type]
    assert eio_text == ""
    assert eio_err is True

    # 4. [R9 #2] Persisted events_ident in meta.json rejects rotated events.jsonl on a FRESH manager's disk wait()!
    meta_rf = json.loads((state / j_rf["job_id"] / "meta.json").read_text())
    assert isinstance(meta_rf.get("events_ident"), list) and len(meta_rf["events_ident"]) == 2
    (state / j_rf["job_id"] / "final.txt").unlink()
    ev_path = state / j_rf["job_id"] / "events.jsonl"
    ev_path.rename(ev_path.with_name("events.jsonl.orig"))
    ev_path.write_text(
        json.dumps(
            {
                "type": "item.completed",
                "item": {"id": "m1", "type": "agent_message", "text": "DECOY_FRESH_CODEX"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    fresh_mgr = CodexJobManager(state_dir=state, codex_bin=str(fake))
    fresh_res = await fresh_mgr.wait(j_rf["job_id"])
    assert fresh_res["state"] == "failed"
    assert "DECOY_FRESH_CODEX" not in fresh_res["final_text"]
    await fresh_mgr.shutdown()
    await mgr.shutdown()


@pytest.mark.asyncio
async def test_round10_codex_recursion_guard_unrecoverable_and_oversized_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_r10"
    repo.mkdir()
    state = tmp_path / "state_r10"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [R10 A] Codex recursion guard: propagates chain, blocks direct/indirect cycle & depth on start/review/resume, allows list_models
    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "omp")
    j_cc = await mgr.start(prompt="MODE=ECHO_CALL_CHAIN", cwd=str(repo))
    cc_res = await mgr.wait(j_cc["job_id"])
    assert cc_res["state"] == "done"
    assert cc_res["final_text"] == "CODEX_CHAIN=omp,codex|MAX_DEPTH="

    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "codex")
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        await mgr.start(prompt="loop", cwd=str(repo))
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        await mgr.review(cwd=str(repo), uncommitted=True)
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        await mgr.resume(job_id=j_cc["job_id"], prompt="loop")
    assert "valid_sandbox_modes" in mgr.list_models()

    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "omp,pi")
    monkeypatch.setenv(MAX_DEPTH_ENV_VAR, "2")
    with pytest.raises(ValueError, match="Nested CLI call depth limit exceeded"):
        await mgr.start(prompt="too deep", cwd=str(repo))
    monkeypatch.delenv(CALL_CHAIN_ENV_VAR, raising=False)
    monkeypatch.delenv(MAX_DEPTH_ENV_VAR, raising=False)

    # 2. [R10 B.3 & B.1c] events_ident persisted immediately while running; cancel() reports "terminated"
    j_live = await mgr.start(prompt="MODE=STALL", cwd=str(repo), idle_timeout_sec=60)
    live_meta = None
    for _ in range(50):
        live_meta = json.loads((state / j_live["job_id"] / "meta.json").read_text())
        if live_meta.get("events_ident") is not None:
            break
        await asyncio.sleep(0.02)
    assert live_meta is not None and isinstance(live_meta.get("events_ident"), list)
    c_live = await mgr.cancel(j_live["job_id"])
    assert "terminated" in c_live and c_live["terminated"] is True

    # 3. [R10 B.6 & B.5] Real oversized agent_message quoting {"type":"mcp_tool_call"} is NOT excluded ->
    #    fails explicitly, sets answer_unrecoverable=True, and fresh manager disk wait() does NOT restore EARLY_PROGRESS!
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_q = await mgr.start(prompt="MODE=OVERSIZED_AGENT_QUOTING_MCP_TOOL", cwd=str(repo))
    q_res = await mgr.wait(j_q["job_id"])
    assert q_res["state"] == "failed"
    assert q_res["final_text"] == ""
    assert json.loads((state / j_q["job_id"] / "meta.json").read_text()).get("answer_unrecoverable") is True

    fresh = CodexJobManager(state_dir=state, codex_bin=str(fake))
    fresh_res = await fresh.wait(j_q["job_id"])
    assert fresh_res["state"] == "failed"
    assert fresh_res["final_text"] == ""
    await fresh.shutdown()
    monkeypatch.undo()

    # 4. [R10 B.7] Replay completion immediately closes job.job_dir_fd when active_replays hits 0
    j_cl = await mgr.start(prompt="close on codex replay done", cwd=str(repo))
    await mgr.wait(j_cl["job_id"])
    cl_job = mgr._jobs[j_cl["job_id"]]
    cl_job.job_dir_fd = os.open(state / j_cl["job_id"], os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    await mgr._recover_events_async(j_cl["job_id"], job=cl_job)
    assert cl_job.active_replays == 0
    assert cl_job.job_dir_fd is None

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_round11_codex_transient_eio_thread_id_ident_and_disk_cancel_terminated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_r11"
    repo.mkdir()
    state = tmp_path / "state_r11"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [R11 #1] MAX_DEPTH propagates into Codex child env alongside CALL_CHAIN
    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "omp")
    monkeypatch.setenv(MAX_DEPTH_ENV_VAR, "4")
    j_prop = await mgr.start(prompt="MODE=ECHO_CALL_CHAIN", cwd=str(repo))
    prop_res = await mgr.wait(j_prop["job_id"])
    assert prop_res["final_text"] == "CODEX_CHAIN=omp,codex|MAX_DEPTH=4"
    monkeypatch.delenv(CALL_CHAIN_ENV_VAR, raising=False)
    monkeypatch.delenv(MAX_DEPTH_ENV_VAR, raising=False)

    # 2. [R11 #2] Transient EIO during live replay does NOT persist answer_unrecoverable=True
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    orig_of = codex_manager_mod._recover_text_from_codex_events_open_file

    def transient_eio_of(fobj):
        with fobj:
            pass
        return "", False, True

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", transient_eio_of)
    j_eio = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    eio_res = await mgr.wait(j_eio["job_id"])
    assert eio_res["state"] == "failed"
    assert eio_res["final_text"] == ""
    assert json.loads((state / j_eio["job_id"] / "meta.json").read_text()).get("answer_unrecoverable") is False

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", orig_of)
    fresh = CodexJobManager(state_dir=state, codex_bin=str(fake))
    rec_res = await fresh.wait(j_eio["job_id"])
    assert rec_res["final_text"].startswith("CODEX_RECOVERED_BIG:")

    # 3. [R11 #3] _recover_thread_id_from_events_fd verifies events_ident and rejects rotated decoy events.jsonl
    rot_tid_id = "codex-deadbeef77889900"
    rot_dir = state / rot_tid_id
    rot_dir.mkdir(parents=True)
    orig_ev = rot_dir / "events.jsonl"
    orig_ev.write_text("", encoding="utf-8")
    orig_st = orig_ev.stat()
    orig_ev.rename(rot_dir / "events.jsonl.orig")
    (rot_dir / "events.jsonl").write_text(
        json.dumps({"type": "thread.started", "thread_id": "tid-decoy-hijack"}) + "\n",
        encoding="utf-8",
    )
    (rot_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": rot_tid_id,
                "thread_id": None,
                "kind": "exec",
                "state": "failed",
                "terminated": True,
                "events_ident": [orig_st.st_dev, orig_st.st_ino],
                "cwd": str(repo),
                "sandbox": "read-only",
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no recorded Codex thread_id"):
        await fresh.resume(job_id=rot_tid_id, prompt="do not hijack")
    assert fresh._find_active_job_for_thread("tid-decoy-hijack") is None

    # 4. [R11 #4] Disk-backed cancel() includes "terminated" for finished and peer-running jobs
    c_done = await fresh.cancel(j_prop["job_id"])
    assert c_done["state"] == "done"
    assert c_done["terminated"] is True

    peer_run_id = "codex-deadbeef55556666"
    (state / peer_run_id).mkdir(parents=True)
    (state / peer_run_id / "meta.json").write_text(
        json.dumps(
            {
                "job_id": peer_run_id,
                "thread_id": "tid-peer-run",
                "kind": "exec",
                "state": "running",
                "terminated": False,
                "owner_pid": os.getpid(),
                "owner_start_time": get_proc_start_time(os.getpid()),
                "cwd": str(repo),
                "sandbox": "read-only",
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    c_run = await fresh.cancel(peer_run_id)
    assert c_run["state"] == "running"
    assert c_run["terminated"] is False

    await fresh.shutdown()
    await mgr.shutdown()


@pytest.mark.asyncio
async def test_round12_codex_terminated_reconcile_same_server_eio_retry_and_malformed_ident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_r12"
    repo.mkdir()
    state = tmp_path / "state_r12"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [R12 #3] Transient EIO (even with skipped_oversized=True before EIO) keeps answer_unrecoverable=False
    #    and retries cleanly on the SAME owning server's wait()!
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    orig_of = codex_manager_mod._recover_text_from_codex_events_open_file

    def eio_after_skip_of(fobj):
        with fobj:
            pass
        return "", True, True  # skipped_oversized=True AND read_error=True!

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", eio_after_skip_of)
    j_eio = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    r_fail = await mgr.wait(j_eio["job_id"])
    assert r_fail["state"] == "failed"
    assert r_fail["final_text"] == ""
    assert mgr._jobs[j_eio["job_id"]].answer_unrecoverable is False
    assert mgr._jobs[j_eio["job_id"]].replay_read_failed is True

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", orig_of)
    meta_before = (state / j_eio["job_id"] / "meta.json").read_text(encoding="utf-8")
    r_ok = await mgr.wait(j_eio["job_id"])
    assert r_ok["state"] == "failed"
    assert r_ok["state"] == mgr.status(j_eio["job_id"])["state"]
    assert r_ok["final_text"].startswith("CODEX_RECOVERED_BIG:")
    assert not (state / j_eio["job_id"] / "final.txt").exists()
    assert (state / j_eio["job_id"] / "meta.json").read_text(encoding="utf-8") == meta_before
    meta_before_obj = json.loads(meta_before)
    assert meta_before_obj["replay_read_failed"] is True
    assert isinstance(meta_before_obj["events_size"], int) and meta_before_obj["events_size"] > 0
    monkeypatch.undo()

    # 2. [R12 #2] Dead owner + dead child group with terminated=False reconciles terminated=True on disk cancel()
    gone_id = "codex-deadbeef99990001"
    (state / gone_id).mkdir(parents=True)
    (state / gone_id / "meta.json").write_text(
        json.dumps(
            {
                "job_id": gone_id,
                "thread_id": "tid-gone",
                "kind": "exec",
                "state": "running",
                "terminated": False,
                "pid": 99999999,
                "proc_start_time": 1,
                "launch_provenance": "env",
                "owner_pid": 99999999,
                "owner_start_time": 1,
                "cwd": str(repo),
                "sandbox": "read-only",
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    c_gone = await mgr.cancel(gone_id)
    assert c_gone["state"] == "failed"
    assert c_gone["terminated"] is True

    # 3. [R12 #4] Malformed events_ident fails closed on both disk wait() and resume() thread recovery
    bad_id = "codex-deadbeef99990002"
    bad_dir = state / bad_id
    bad_dir.mkdir(parents=True)
    (bad_dir / "events.jsonl").write_text(
        json.dumps({"type": "thread.started", "thread_id": "tid-bypass"}) + "\n"
        + json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "BYPASS_TEXT"}}) + "\n",
        encoding="utf-8",
    )
    (bad_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": bad_id,
                "thread_id": None,
                "kind": "exec",
                "state": "done",
                "terminated": True,
                "events_ident": [True, 123],
                "cwd": str(repo),
                "sandbox": "read-only",
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    bad_wait = await mgr.wait(bad_id)
    assert bad_wait["state"] == "failed"
    assert "BYPASS_TEXT" not in bad_wait["final_text"]
    with pytest.raises(ValueError, match="no recorded Codex thread_id"):
        await mgr.resume(job_id=bad_id, prompt="must not bypass")

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_round13_codex_readonly_replay_recovery_phase_eviction_replace_truncate_and_emfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_r13"
    repo.mkdir()
    state = tmp_path / "state_r13"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    monkeypatch.setattr(codex_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)
    orig_of = codex_manager_mod._recover_text_from_codex_events_open_file

    def transient_eio_of(fobj):
        with fobj:
            pass
        return "", False, True

    # 1. Evicted & restarted disk wait() agrees with cached wait() & status() (immutable state="failed"),
    #    recovers final_text read-only with zero retained FDs and zero disk writes!
    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", transient_eio_of)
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

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", orig_of)
    r1_cached = await mgr.wait(j1["job_id"])
    assert r1_cached["state"] == "failed"
    assert r1_cached["state"] == mgr.status(j1["job_id"])["state"]
    assert r1_cached["error"] == r1["error"]
    assert r1_cached["final_text"].startswith("CODEX_RECOVERED_BIG:")

    for i in range(2):
        jn = await mgr.start(prompt=f"normal job to evict j1 {i}", cwd=str(repo))
        await mgr.wait(jn["job_id"])
    assert j1["job_id"] not in mgr._jobs

    r1_evicted = await mgr.wait(j1["job_id"])
    assert r1_evicted["state"] == "failed"
    assert r1_evicted["error"] == r1["error"]
    assert r1_evicted["final_text"] == r1_cached["final_text"]

    fresh = CodexJobManager(state_dir=state, codex_bin=str(fake))
    r1_fresh = await fresh.wait(j1["job_id"])
    assert r1_fresh["state"] == "failed"
    assert r1_fresh["error"] == r1["error"]
    assert r1_fresh["final_text"] == r1_cached["final_text"]
    assert not (state / j1["job_id"] / "final.txt").exists()
    assert (state / j1["job_id"] / "meta.json").read_text(encoding="utf-8") == meta1_before

    # 1b. Cancelled disk job does NOT flip state="cancelled" to "failed" on replay rejection!
    canc_id = "codex-deadbeef13131313"
    canc_dir = state / canc_id
    canc_dir.mkdir(parents=True)
    (canc_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": canc_id,
                "thread_id": "tid-canc",
                "kind": "exec",
                "state": "cancelled",
                "terminated": True,
                "error": "Cancelled by caller.",
                "events_ident": [999, 999],
                "events_size": 100,
                "cwd": str(repo),
                "sandbox": "read-only",
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    r_canc = await fresh.wait(canc_id)
    assert r_canc["state"] == "cancelled"
    assert r_canc["error"] == "Cancelled by caller."
    assert r_canc["final_text"] == ""

    # 2. Codex exit_code==0 with turn.failed (telemetry.phase=="failed") + transient EIO:
    #    both cached & fresh/disk wait() return recovered text while keeping state="failed" & turn.failed error!
    monkeypatch.setattr(codex_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 16)
    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", transient_eio_of)
    j_pf = await mgr.start(prompt="MODE=EXIT0_TURN_FAILED_OVERSIZED", cwd=str(repo))
    r_pf_eio = await mgr.wait(j_pf["job_id"])
    assert r_pf_eio["state"] == "failed"
    assert r_pf_eio["final_text"] == ""
    assert "codex exited with code 0: upstream turn failed despite exit 0" in (r_pf_eio.get("error") or "")
    assert mgr._jobs[j_pf["job_id"]].telemetry.phase == "failed"
    assert mgr._jobs[j_pf["job_id"]].replay_read_failed is True
    pf_meta_before = (state / j_pf["job_id"] / "meta.json").read_text(encoding="utf-8")

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", orig_of)
    for label_res in (await mgr.wait(j_pf["job_id"]), await fresh.wait(j_pf["job_id"])):
        assert label_res["state"] == "failed"
        assert "codex exited with code 0: upstream turn failed despite exit 0" in (label_res.get("error") or "")
        assert label_res["final_text"].startswith("FAILED_TURN_BIG:")
    assert not (state / j_pf["job_id"] / "final.txt").exists()
    assert (state / j_pf["job_id"] / "meta.json").read_text(encoding="utf-8") == pf_meta_before

    # 3. Replaced job dir is NEVER written to during wait() retry (zero decoy mutation, decoy rejected)!
    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", transient_eio_of)
    j_rep = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    assert (await mgr.wait(j_rep["job_id"]))["state"] == "failed"
    await asyncio.sleep(0.05)
    assert mgr._jobs[j_rep["job_id"]].job_dir_fd is None

    orig_rep_dir = state / j_rep["job_id"]
    moved_rep_dir = tmp_path / "moved_rep_codex"
    orig_rep_dir.rename(moved_rep_dir)
    orig_rep_dir.mkdir()
    (orig_rep_dir / "events.jsonl").write_text(
        json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "DECOY_TEXT"}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", orig_of)
    r_rep = await mgr.wait(j_rep["job_id"])
    assert r_rep["state"] == "failed"
    assert r_rep["final_text"] == ""
    assert sorted(p.name for p in orig_rep_dir.iterdir()) == ["events.jsonl"]

    # 4. Partial in-place spool truncation (keeping EARLY_PROGRESS on same inode!) is rejected via events_size!
    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", transient_eio_of)
    j_trunc = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    r_trunc_init = await mgr.wait(j_trunc["job_id"])
    assert r_trunc_init["state"] == "failed"
    trunc_meta_before = (state / j_trunc["job_id"] / "meta.json").read_text(encoding="utf-8")
    ev_trunc_path = state / j_trunc["job_id"] / "events.jsonl"
    raw_ev = ev_trunc_path.read_bytes()
    cut_at = raw_ev.index(b"EARLY_PROGRESS")
    cut_end = raw_ev.index(b"\n", cut_at) + 1
    assert cut_end < len(raw_ev)
    with open(ev_trunc_path, "r+b") as tf:
        tf.truncate(cut_end)

    monkeypatch.setattr(codex_manager_mod, "_recover_text_from_codex_events_open_file", orig_of)
    for label_res in (await mgr.wait(j_trunc["job_id"]), await fresh.wait(j_trunc["job_id"])):
        assert label_res["state"] == "failed"
        assert label_res["final_text"] == ""
        assert label_res.get("error") == r_trunc_init.get("error")
    assert not (state / j_trunc["job_id"] / "final.txt").exists()
    assert (state / j_trunc["job_id"] / "meta.json").read_text(encoding="utf-8") == trunc_meta_before

    # 5. Transient EMFILE when opening events.jsonl keeps replay_read_failed=True,
    #    never sets answer_unrecoverable=True, and recovers final_text read-only once EMFILE clears!
    real_os_open = codex_manager_mod.os.open
    fail_emfile = [True]

    def flaky_open(path, flags, *args, **kwargs):
        if fail_emfile[0] and path == "events.jsonl" and (flags & os.O_ACCMODE) == os.O_RDONLY:
            raise OSError(errno.EMFILE, "Too many open files")
        return real_os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(codex_manager_mod.os, "open", flaky_open)
    j_em = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(repo))
    r_em1 = await mgr.wait(j_em["job_id"])
    assert r_em1["state"] == "failed"
    assert mgr._jobs[j_em["job_id"]].replay_read_failed is True
    assert mgr._jobs[j_em["job_id"]].answer_unrecoverable is False
    r_em2 = await mgr.wait(j_em["job_id"])
    assert r_em2["state"] == "failed"
    assert mgr._jobs[j_em["job_id"]].replay_read_failed is True
    assert mgr._jobs[j_em["job_id"]].answer_unrecoverable is False
    assert json.loads((state / j_em["job_id"] / "meta.json").read_text())["answer_unrecoverable"] is False

    fail_emfile[0] = False
    r_em_ok = await mgr.wait(j_em["job_id"])
    assert r_em_ok["state"] == "failed"
    assert r_em_ok["final_text"].startswith("CODEX_RECOVERED_BIG:")
    assert not (state / j_em["job_id"] / "final.txt").exists()

    monkeypatch.undo()
    await fresh.shutdown()
    await mgr.shutdown()
