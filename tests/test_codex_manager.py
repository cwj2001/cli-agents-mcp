"""Async tests for CodexJobManager using a deterministic fake codex binary."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from cli_agents_mcp.codex import manager as codex_manager_mod
from cli_agents_mcp.codex.manager import CodexJobManager
from cli_agents_mcp.runtime import JOB_ENV_VAR, STATE_ENV_VAR, get_proc_start_time, state_id_from_fd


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
