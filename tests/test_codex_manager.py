"""Async tests for CodexJobManager using a deterministic fake codex binary."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from cli_agents_mcp.codex import manager as codex_manager_mod
from cli_agents_mcp.codex.manager import CodexJobManager, _choose_codex_final_text
from cli_agents_mcp.runtime import (
    JOB_ENV_VAR,
    STATE_ENV_VAR,
    cleanup_private_temp_dir,
    create_private_temp_dir,
    get_proc_start_time,
    has_live_group_members,
    is_safe_temp_parent_dir,
    state_id_from_fd,
    state_tag_from_id,
)


def _make_fake_codex(tmp_path: Path) -> Path:
    script = tmp_path / "fake_codex.py"
    script.write_text(
        f"""#!{sys.executable}
import json, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

def get_opt(flag):
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args):
            return args[i + 1]
    return None

out_file = get_opt("-o")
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
elif "MODE=PARTIAL_LAST_MSG" in prompt:
    final = "COMPLETE_STREAMED_ANSWER_1234567890"
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    if out_file:
        Path(out_file).write_text("COMPLETE_STREAMED", encoding="utf-8")
    sys.exit(0)
elif "MODE=PARTIAL_UTF8_LAST_MSG" in prompt:
    final = "answer 世界"
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    if out_file:
        # Cut mid-UTF-8 multibyte sequence ("世" = e4 b8 96 -> truncated to e4 b8)
        Path(out_file).write_bytes(b"answer \\xe4\\xb8")
    sys.exit(0)
elif "MODE=OVERSIZED_FINAL_RECOVERABLE" in prompt:
    emit({{"type": "item.completed", "item": {{"id": "m0", "type": "agent_message", "text": "EARLY_PROGRESS"}}}})
    final = "CODEX_RECOVERED_BIG:" + ("R" * 3500)
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    # Intentionally skip -o write so recovery MUST come from events.jsonl replay
    sys.exit(0)
elif "MODE=OVERSIZED_FINAL_EXCEEDS_REPLAY" in prompt:
    emit({{"type": "item.completed", "item": {{"id": "m0", "type": "agent_message", "text": "EARLY_PROGRESS"}}}})
    final = "CODEX_UNRECOVERABLE:" + ("U" * 10000)
    emit({{"type": "item.completed", "item": {{"id": "m1", "type": "agent_message", "text": final}}}})
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    sys.exit(0)
elif "MODE=LONG_TEXT" in prompt:
    final = "CODEX_LONG_" + ("C" * 240)
elif "MODE=OUT_FILE_ONLY_LONG" in prompt:
    # Answer written ONLY to -o last_message.txt (not emitted in stdout agent_message events!)
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
    if out_file:
        Path(out_file).write_text("OUT_ONLY_" + ("O" * 240), encoding="utf-8")
    sys.exit(0)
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
    # Oversized mcp_tool_call item.completed (> replay cap) — must NOT be mistaken for a lost agent_message!
    emit({{"type": "item.completed", "item": {{"id": "t1", "type": "mcp_tool_call", "server": "s", "tool": "t", "result": "M" * 12000}}}})
    emit({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}})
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

if out_file:
    Path(out_file).write_text(final, encoding="utf-8")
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
        f'api_key = "SHOULD_NOT_APPEAR"\n'
        f'model_catalog_json = "{catalog}"\n',
        encoding="utf-8",
    )

    mgr = CodexJobManager(state_dir=tmp_path / "state", codex_home=codex_home)
    res = mgr.list_models(query="sol")
    assert "SHOULD_NOT_APPEAR" not in json.dumps(res)
    assert res["configured"]["model"] == "gpt-6.2-sol"
    assert res["total_matched"] == 1
    assert res["models"][0]["slug"] == "gpt-6.2-sol"
    assert res["models"][0]["efforts"] == ["low", "xhigh"]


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

    # 2. Resume preserves profile and places -p BEFORE resume
    resumed = await mgr.resume(job_id=started["job_id"], prompt="fix test", reasoning_effort="high")
    resumed_res = await mgr.wait(resumed["job_id"])
    assert resumed_res["state"] == "done"
    assert "exec -p ci-prof resume" in resumed_res["final_text"]
    assert "tid-new-1" in resumed_res["final_text"]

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

    # 1. Partial last_message.txt prefix must NOT overwrite complete streamed answer,
    #    and -o destination must live outside state_dir (private temp dir, cleaned up afterward).
    partial = await mgr.start(prompt="MODE=PARTIAL_LAST_MSG", cwd=str(repo))
    p_res = await mgr.wait(partial["job_id"])
    assert p_res["state"] == "done"
    assert p_res["final_text"] == "COMPLETE_STREAMED_ANSWER_1234567890"
    assert not (state / partial["job_id"] / "last_message.txt").exists()

    # Check normal exec also uses private temp dir outside state_dir and cleans up
    normal = await mgr.start(prompt="check private -o", cwd=str(repo))
    n_res = await mgr.wait(normal["job_id"])
    assert n_res["state"] == "done"
    assert str(state / normal["job_id"] / "last_message.txt") not in n_res["final_text"]

    # 2. Disk wait() recovers agent_message from events.jsonl when final.txt and last_message.txt are absent
    ev_id = "codex-deadbeef99"
    ev_dir = state / ev_id
    ev_dir.mkdir(parents=True)
    (ev_dir / "events.jsonl").write_text(
        json.dumps({"type": "thread.started", "thread_id": "tid-ev-only"}) + "\n"
        + json.dumps({"type": "item.completed", "item": {"id": "c1", "type": "command_execution", "aggregated_output": "Z" * 100_000}}) + "\n"
        + json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "RECOVERED_CODEX_EVENTS"}}) + "\n",
        encoding="utf-8",
    )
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
async def test_codex_round5_utf8_temp_parent_stranded_recovery_replay_truncation_and_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    state = tmp_path / "r5_codex_state"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [Finding #6] Partial UTF-8 multibyte write in last_message.txt must NOT override complete streamed answer
    assert _choose_codex_final_text(b"answer \xe4\xb8", "answer 世界") == ("answer 世界", False)
    assert _choose_codex_final_text(b"answer \xe4\xb8", "") == ("answer \ufffd", True)

    utf8_job = await mgr.start(prompt="MODE=PARTIAL_UTF8_LAST_MSG", cwd=str(repo))
    utf8_res = await mgr.wait(utf8_job["job_id"])
    assert utf8_res["state"] == "done"
    assert utf8_res["final_text"] == "answer 世界"

    # 2. [Finding #7a] Unsafe group-writable non-sticky TMPDIR and symlink TMPDIR are rejected
    unsafe_group = tmp_path / "unsafe_group_tmp"
    unsafe_group.mkdir()
    os.chmod(unsafe_group, 0o770)
    assert is_safe_temp_parent_dir(unsafe_group) is False

    symlink_tmp = tmp_path / "symlink_tmp"
    safe_target = tmp_path / "safe_target"
    safe_target.mkdir()
    os.chmod(safe_target, 0o700)
    symlink_tmp.symlink_to(safe_target)
    assert is_safe_temp_parent_dir(symlink_tmp) is False
    assert is_safe_temp_parent_dir(safe_target) is True

    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(unsafe_group))
    created_path, created_fd = create_private_temp_dir("cli-agents-test-")
    try:
        assert created_path.parent != unsafe_group
        assert stat.S_IMODE(created_path.stat().st_mode) == 0o700
    finally:
        cleanup_private_temp_dir(created_path, created_fd)
    monkeypatch.undo()

    # 3. [Finding #7b] Crash recovery reads stranded out_tmp_dir/last_message.txt and cleans it up;
    #    rejects forged/unsafe out_tmp_dir paths!
    # Also verify normal job records out_tmp_dir while running and clears it once done
    stall_job = await mgr.start(prompt="MODE=STALL", cwd=str(repo), idle_timeout_sec=60)
    running_meta = json.loads((state / stall_job["job_id"] / "meta.json").read_text())
    assert isinstance(running_meta.get("out_tmp_dir"), str)
    assert Path(running_meta["out_tmp_dir"]).name.startswith(f"cli-agents-{stall_job['job_id']}-")
    await mgr.cancel(stall_job["job_id"])
    done_meta = json.loads((state / stall_job["job_id"] / "meta.json").read_text())
    assert done_meta.get("out_tmp_dir") is None

    # Genuine stranded temp dir inside safe owner-only parent with matching state_tag
    state_tag = state_tag_from_id(state_id_from_fd(mgr._state_root_fd))
    stranded_id = "codex-deadbeef31"
    stranded_tmp = safe_target / f"cli-agents-{stranded_id}-{state_tag}-abc123"
    stranded_tmp.mkdir(mode=0o700)
    os.chmod(stranded_tmp, 0o700)
    (stranded_tmp / "last_message.txt").write_text("RECOVERED_FROM_STRANDED_TMP", encoding="utf-8")
    stranded_job_dir = state / stranded_id
    stranded_job_dir.mkdir(parents=True)
    (stranded_job_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": stranded_id,
                "thread_id": "tid-stranded",
                "kind": "exec",
                "state": "running",
                "terminated": False,
                "pid": 99999999,
                "proc_start_time": 1,
                "launch_provenance": "env",
                "owner_pid": 99999999,
                "owner_start_time": 1,
                "cwd": str(repo),
                "sandbox": "workspace-write",
                "out_tmp_dir": str(stranded_tmp),
                "telemetry": {},
                "events_path": str(stranded_job_dir / "events.jsonl"),
                "final_text_path": str(stranded_job_dir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    # [Item #1] If final.txt write fails during crash recovery, stranded out_tmp_dir MUST be preserved!
    real_write_text = codex_manager_mod.atomic_write_artifact_text

    def fail_final_write(dir_fd, filename, content):
        if filename == "final.txt":
            raise OSError("ENOSPC")
        return real_write_text(dir_fd, filename, content)

    monkeypatch.setattr(codex_manager_mod, "atomic_write_artifact_text", fail_final_write)
    stranded_res_fail = await mgr.wait(stranded_id)
    assert stranded_res_fail["state"] == "failed"
    assert stranded_res_fail["final_text"] == "RECOVERED_FROM_STRANDED_TMP"
    assert stranded_tmp.exists()  # Preserved because final.txt failed to persist!
    monkeypatch.setattr(codex_manager_mod, "atomic_write_artifact_text", real_write_text)

    # Second wait() once disk recovers persists final.txt and NOW cleans up stranded_tmp!
    stranded_res = await mgr.wait(stranded_id)
    assert stranded_res["state"] == "failed"
    assert stranded_res["final_text"] == "RECOVERED_FROM_STRANDED_TMP"
    assert (stranded_job_dir / "final.txt").read_text(encoding="utf-8") == "RECOVERED_FROM_STRANDED_TMP"
    assert not stranded_tmp.exists()

    # Cross-state-root out_tmp_dir (wrong state_tag) MUST be rejected & untouched
    other_state_tmp = safe_target / "cli-agents-codex-deadbeef39-otherstatetag-xyz"
    other_state_tmp.mkdir(mode=0o700)
    os.chmod(other_state_tmp, 0o700)
    (other_state_tmp / "last_message.txt").write_text("OTHER_STATE_SECRET", encoding="utf-8")
    other_job_dir = state / "codex-deadbeef39"
    other_job_dir.mkdir(parents=True)
    (other_job_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": "codex-deadbeef39",
                "thread_id": "tid-other",
                "kind": "exec",
                "state": "running",
                "terminated": False,
                "pid": 99999999,
                "proc_start_time": 1,
                "launch_provenance": "env",
                "owner_pid": 99999999,
                "owner_start_time": 1,
                "cwd": str(repo),
                "sandbox": "workspace-write",
                "out_tmp_dir": str(other_state_tmp),
                "telemetry": {},
                "events_path": str(other_job_dir / "events.jsonl"),
                "final_text_path": str(other_job_dir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    other_res = await mgr.wait("codex-deadbeef39")
    assert "OTHER_STATE_SECRET" not in other_res["final_text"]
    assert other_state_tmp.exists()

    # Hostile out_tmp_dir (wrong prefix, group-writable parent, 0755 mode, or symlink) MUST be rejected & untouched
    for idx, (hostile_dir, mode_bits, make_sym) in enumerate(
        [
            (safe_target / "wrong-prefix-dir", 0o700, False),
            (unsafe_group / f"cli-agents-codex-deadbeef33-{state_tag}-x", 0o700, False),
            (safe_target / f"cli-agents-codex-deadbeef34-{state_tag}-x", 0o755, False),
            (safe_target / f"cli-agents-codex-deadbeef35-{state_tag}-sym", 0o700, True),
        ],
        start=32,
    ):
        hid = f"codex-deadbeef{idx}"
        if make_sym:
            sym_real = tmp_path / f"real_secret_{idx}"
            sym_real.mkdir(mode=0o700)
            (sym_real / "last_message.txt").write_text("SECRET_DO_NOT_READ", encoding="utf-8")
            hostile_dir.symlink_to(sym_real)
        else:
            hostile_dir.mkdir(mode=mode_bits)
            os.chmod(hostile_dir, mode_bits)
            (hostile_dir / "last_message.txt").write_text("SECRET_DO_NOT_READ", encoding="utf-8")
        h_job_dir = state / hid
        h_job_dir.mkdir(parents=True)
        (h_job_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": hid,
                    "thread_id": f"tid-h-{idx}",
                    "kind": "exec",
                    "state": "running",
                    "terminated": False,
                    "pid": 99999999,
                    "proc_start_time": 1,
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(repo),
                    "sandbox": "workspace-write",
                    "out_tmp_dir": str(hostile_dir),
                    "telemetry": {},
                    "events_path": str(h_job_dir / "events.jsonl"),
                    "final_text_path": str(h_job_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        h_res = await mgr.wait(hid)
        assert "SECRET_DO_NOT_READ" not in h_res["final_text"]
        assert hostile_dir.exists() or hostile_dir.is_symlink()

    # 4. [Finding #1] Cancelling Codex replay mid-thread does NOT double-close ev_fd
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
async def test_codex_round5_consolidation_out_only_text_before_type_cleanup_and_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_c5"
    repo.mkdir()
    state = tmp_path / "state_c5"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [Item #2] Codex -o-only answer > inline limit with failed final.txt write MUST NOT truncate to events.jsonl
    monkeypatch.setattr(codex_manager_mod, "FINAL_TEXT_INLINE_LIMIT", 64)
    real_write_text = codex_manager_mod.atomic_write_artifact_text

    def fail_final(dir_fd, filename, content):
        if filename == "final.txt":
            raise OSError("ENOSPC")
        return real_write_text(dir_fd, filename, content)

    monkeypatch.setattr(codex_manager_mod, "atomic_write_artifact_text", fail_final)
    out_only = await mgr.start(prompt="MODE=OUT_FILE_ONLY_LONG", cwd=str(repo))
    out_res = await mgr.wait(out_only["job_id"])
    assert out_res["state"] == "done"
    assert out_res["final_text"].startswith("OUT_ONLY_")
    assert len(out_res["final_text"]) == len("OUT_ONLY_") + 240
    assert "final_text_truncated" not in out_res
    assert "final_text_path" not in out_res
    monkeypatch.undo()

    # 2. [Item #18] Codex replay recovers oversized item.completed even when item.text precedes item.type
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    tbt = await mgr.start(prompt="MODE=TEXT_BEFORE_TYPE_OVERSIZED", cwd=str(repo))
    tbt_res = await mgr.wait(tbt["job_id"])
    assert tbt_res["state"] == "done"
    assert tbt_res["final_text"].startswith("TEXT_FIRST_")
    assert len(tbt_res["final_text"]) > 3500
    monkeypatch.undo()

    # 3. [Item #19] Lone UTF-16 surrogate in streamed text is sanitized cleanly without UnicodeEncodeError
    assert _choose_codex_final_text(b"", "bad \ud800 end") == ("bad \ufffd end", False)
    assert _choose_codex_final_text(b"bad", "bad \ud800 end") == ("bad \ufffd end", False)

    # 4. [Item #16] cleanup_private_temp_dir NEVER rmdirs a replaced directory with a different inode
    orig_dir, orig_fd = create_private_temp_dir("cli-agents-inode-test-")
    moved_dir = orig_dir.with_name(orig_dir.name + "-moved")
    orig_dir.rename(moved_dir)
    orig_dir.mkdir(mode=0o700)
    try:
        cleanup_private_temp_dir(orig_dir, orig_fd)
        assert orig_dir.exists()  # Replaced directory was NOT removed!
    finally:
        if orig_dir.exists():
            orig_dir.rmdir()
        if moved_dir.exists():
            moved_dir.rmdir()

    # 5. [Item #5] Cancelling Codex supervisor kills child before setting done_event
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

    # 6. [Item #6] Shutdown drains cleanly and rejects new starts
    await mgr.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr.start(prompt="after shutdown", cwd=str(repo))


@pytest.mark.asyncio
async def test_round6_final_tail_codex_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_codex(tmp_path)
    repo = tmp_path / "repo_r6"
    repo.mkdir()
    state = tmp_path / "state_r6"
    mgr = CodexJobManager(state_dir=state, codex_bin=str(fake), cancel_grace_sec=0.3)

    # 1. [Item #3] Codex prefers kernel-isolated stdout `streamed` over tampered `/tmp/last_message.txt`
    assert _choose_codex_final_text(b"TAMPERED_TMP_TEXT", "TRUSTED_STDOUT_ANSWER") == (
        "TRUSTED_STDOUT_ANSWER",
        False,
    )
    assert _choose_codex_final_text(b"FALLBACK_WHEN_EMPTY", "") == ("FALLBACK_WHEN_EMPTY", True)

    # 2. [Item #1 & #5] Live finalization preserves out_tmp_dir when final.txt write fails on -o-only job,
    #    persists out_tmp_dir in meta.json, and lazy retry writes final.txt + cleans up out_tmp_dir!
    real_write_text = codex_manager_mod.atomic_write_artifact_text
    fail_final = [True]

    def flaky_final(dir_fd, filename, content):
        if filename == "final.txt" and fail_final[0]:
            raise OSError("ENOSPC final")
        return real_write_text(dir_fd, filename, content)

    monkeypatch.setattr(codex_manager_mod, "atomic_write_artifact_text", flaky_final)
    j_out = await mgr.start(prompt="MODE=OUT_FILE_ONLY_LONG", cwd=str(repo))
    res1 = await mgr.wait(j_out["job_id"])
    assert res1["state"] == "done"
    assert res1["final_text"].startswith("OUT_ONLY_")
    job_obj = mgr._jobs[j_out["job_id"]]
    assert job_obj.final_text_saved is False
    assert job_obj.out_tmp_dir is not None and job_obj.out_tmp_dir.exists()
    persisted_meta = json.loads((state / j_out["job_id"] / "meta.json").read_text())
    assert persisted_meta["out_tmp_dir"] == str(job_obj.out_tmp_dir)
    preserved_path = job_obj.out_tmp_dir

    # Once disk recovers, status() lazily writes final.txt, cleans up out_tmp_dir, clears meta["out_tmp_dir"], closes job_dir_fd!
    fail_final[0] = False
    assert mgr.status(j_out["job_id"])["state"] == "done"
    assert job_obj.final_text_saved is True
    assert job_obj.out_tmp_dir is None
    assert not preserved_path.exists()
    assert json.loads((state / j_out["job_id"] / "meta.json").read_text())["out_tmp_dir"] is None
    assert (state / j_out["job_id"] / "final.txt").read_text(encoding="utf-8").startswith("OUT_ONLY_")
    monkeypatch.undo()

    # 3. [Item #7] Upgrade compatibility: legacy untagged ed80833 out_tmp_dir (`cli-agents-<job_id>-<rand>`)
    #    with NO `-` in suffix is recovered cleanly, while tagged other-state-root dir is still rejected!
    safe_parent = tmp_path / "safe_legacy_parent"
    safe_parent.mkdir()
    os.chmod(safe_parent, 0o700)
    leg_id = "codex-deadbeef81"
    leg_tmp = safe_parent / f"cli-agents-{leg_id}-legacyrand88"
    leg_tmp.mkdir(mode=0o700)
    os.chmod(leg_tmp, 0o700)
    (leg_tmp / "last_message.txt").write_text("UPGRADE_COMPAT_RECOVERED", encoding="utf-8")
    leg_jdir = state / leg_id
    leg_jdir.mkdir(parents=True)
    (leg_jdir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": leg_id,
                "thread_id": "tid-leg-compat",
                "kind": "exec",
                "state": "running",
                "terminated": False,
                "pid": 99999999,
                "proc_start_time": 1,
                "launch_provenance": "env",
                "owner_pid": 99999999,
                "owner_start_time": 1,
                "cwd": str(repo),
                "sandbox": "workspace-write",
                "out_tmp_dir": str(leg_tmp),
                "telemetry": {},
                "events_path": str(leg_jdir / "events.jsonl"),
                "final_text_path": str(leg_jdir / "final.txt"),
            }
        ),
        encoding="utf-8",
    )
    leg_res = await mgr.wait(leg_id)
    assert leg_res["final_text"] == "UPGRADE_COMPAT_RECOVERED"
    assert not leg_tmp.exists()
    assert (leg_jdir / "final.txt").read_text(encoding="utf-8") == "UPGRADE_COMPAT_RECOVERED"

    # 4. [Item #10] Oversized mcp_tool_call item.completed (> replay cap) must NOT fail job as lost agent_message!
    monkeypatch.setattr(codex_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(codex_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_mcp = await mgr.start(prompt="MODE=OVERSIZED_MCP_TOOL_AFTER_ANSWER", cwd=str(repo))
    mcp_res = await mgr.wait(j_mcp["job_id"])
    assert mcp_res["state"] == "done"
    assert mcp_res["final_text"] == "REAL_CODEX_ANSWER"
    monkeypatch.undo()

    # 5. [Item #4] shutdown() gates new disk replays
    await mgr.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr._recover_events_async(j_mcp["job_id"])
