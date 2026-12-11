"""Async tests for CodexJobManager using a deterministic fake codex binary."""

from __future__ import annotations

import asyncio
import json
import stat
import sys
from pathlib import Path

import pytest

from cli_agents_mcp.codex.manager import CodexJobManager


def _make_fake_codex(tmp_path: Path) -> Path:
    script = tmp_path / "fake_codex.py"
    script.write_text(
        f"""#!{sys.executable}
import json, sys, time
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

is_resume = len(args) >= 2 and args[0] == "exec" and args[1] == "resume"
is_review = "review" in args
tid = "tid-resumed-1" if is_resume else "tid-new-1"

emit({{"type": "thread.started", "thread_id": tid}})
emit({{"type": "turn.started"}})

if "MODE=STALL" in prompt:
    emit({{"type": "item.started", "item": {{"id": "r1", "type": "reasoning"}}}})
    time.sleep(30)
    sys.exit(0)

if "MODE=SLOW_ALIVE" in prompt:
    for i in range(5):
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
async def test_codex_start_review_resume_idle_cancel_and_errors(tmp_path: Path) -> None:
    fake = _make_fake_codex(tmp_path)
    mgr = CodexJobManager(
        state_dir=tmp_path / "state",
        codex_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=1.0,
    )

    # 1. Start + wait
    started = await mgr.start(
        prompt="implement feature",
        cwd=str(tmp_path),
        model="gpt-6.2-sol",
        reasoning_effort="xhigh",
        sandbox="workspace-write",
    )
    res = await mgr.wait(started["job_id"])
    assert res["state"] == "done"
    assert res["thread_id"] == "tid-new-1"
    assert res["touched_files"] == ["mod.py"]
    assert "EXEC_OK:implement feature" in res["final_text"]
    assert 'model_reasoning_effort="xhigh"' in res["final_text"]

    # 2. Resume thread
    resumed = await mgr.resume(job_id=started["job_id"], prompt="fix test", reasoning_effort="high")
    resumed_res = await mgr.wait(resumed["job_id"])
    assert resumed_res["state"] == "done"
    assert "tid-new-1" in resumed_res["final_text"]
    assert "PROMPT:fix test" in resumed_res["final_text"]

    # 3. Review
    rev = await mgr.review(cwd=str(tmp_path), uncommitted=True, model="gpt-6.2-astra", reasoning_effort="high")
    rev_res = await mgr.wait(rev["job_id"])
    assert rev_res["state"] == "done"
    assert "review --uncommitted" in rev_res["final_text"]
    assert "-s read-only" in rev_res["final_text"]

    # 4. Idle timeout vs active streaming
    stalled = await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=1)
    stalled_res = await mgr.wait(stalled["job_id"])
    assert stalled_res["state"] == "stalled"
    assert "codex_resume" in (stalled_res.get("error") or "")

    alive = await mgr.start(prompt="MODE=SLOW_ALIVE", cwd=str(tmp_path), idle_timeout_sec=1)
    assert (await mgr.wait(alive["job_id"]))["final_text"] == "CODEX_ALIVE_OK"

    # 5. Oversized line, cancel, failure
    huge = await mgr.start(prompt="MODE=HUGE_LINE", cwd=str(tmp_path))
    assert (await mgr.wait(huge["job_id"]))["final_text"] == "CODEX_HUGE_OK"

    running = await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=60)
    await asyncio.sleep(0.15)
    assert (await mgr.cancel(running["job_id"]))["state"] == "cancelled"

    fail = await mgr.start(prompt="MODE=FAIL", cwd=str(tmp_path))
    fail_res = await mgr.wait(fail["job_id"])
    assert fail_res["state"] == "failed"
    assert "upstream 500" in (fail_res.get("error") or "")

    # 6. Validation errors
    with pytest.raises(ValueError, match="Invalid reasoning_effort"):
        await mgr.start(prompt="x", cwd=str(tmp_path), reasoning_effort="bogus")
    with pytest.raises(ValueError, match="at most one"):
        await mgr.review(cwd=str(tmp_path), uncommitted=True, base="main")

    await mgr.shutdown()
