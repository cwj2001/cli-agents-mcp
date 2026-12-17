"""Async tests for OmpJobManager using a deterministic fake omp binary."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from cli_agents_mcp.omp import manager as omp_manager_mod
from cli_agents_mcp.omp.manager import OmpJobManager
from cli_agents_mcp.runtime import (
    CALL_CHAIN_ENV_VAR,
    JOB_ENV_VAR,
    MAX_DEPTH_ENV_VAR,
    STATE_ENV_VAR,
    binary_bin_dirs,
    build_child_env,
    create_private_subdir_at,
    get_proc_start_time,
    guard_and_extend_call_chain,
    has_live_group_members,
    open_state_root_fd,
    resolve_binary,
    sanitize_utf8_text,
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
            {{"provider": "example-provider", "id": "claude-opus-5", "selector": "example-provider/claude-opus-5", "name": "Claude Opus 5", "thinking": ["low", "high"], "contextWindow": 1000000, "maxTokens": 8192}},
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
elif "MODE=OVERSIZED_FINAL_RECOVERABLE" in prompt:
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "EARLY_PROGRESS"}}]}},
    }})
    final = "RECOVERED_BIG:" + ("R" * 3500)
elif "MODE=OVERSIZED_FINAL_EXCEEDS_REPLAY" in prompt:
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "EARLY_PROGRESS"}}]}},
    }})
    final = "UNRECOVERABLE_HUGE:" + ("U" * 10000)
elif "MODE=LONG_TEXT" in prompt:
    final = "LONG_BODY_" + ("L" * 240)
elif "MODE=TOOL_RESULT_AND_BULKY_AGENT_END" in prompt:
    # Oversized toolResult message_end + normal assistant message_end + oversized agent_end!
    emit({{
        "type": "message_end",
        "message": {{"role": "toolResult", "content": [{{"type": "text", "text": "T" * 12000}}]}},
    }})
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "LIVE_ASSISTANT_SURVIVES_BULKY_AGENT_END"}}]}},
    }})
    emit({{
        "type": "agent_end",
        "isTerminal": True,
        "messages": [
            {{"role": "toolResult", "content": [{{"type": "text", "text": "Z" * 12000}}]}},
            {{"role": "assistant", "content": [{{"type": "text", "text": "LIVE_ASSISTANT_SURVIVES_BULKY_AGENT_END"}}]}},
        ],
    }})
    sys.exit(0)
elif "MODE=DEEP_JSON_AND_LONE_SURROGATE" in prompt:
    # Deeply nested JSON (triggers RecursionError) + giant integer (triggers ValueError int-digit limit)
    sys.stdout.write("[" * 2000 + "]" * 2000 + "\\n")
    sys.stdout.write("1" * 5000 + "\\n")
    sys.stdout.flush()
    # Emit JSON-escaped lone surrogate \\ud800
    sys.stdout.write('{{"type":"message_end","message":{{"role":"assistant","content":[{{"type":"text","text":"SURROGATE_OK:\\\\ud800:END"}}]}}}}\\n')
    sys.stdout.write('{{"type":"agent_end","isTerminal":true,"messages":[{{"role":"assistant","content":[{{"type":"text","text":"SURROGATE_OK:\\\\ud800:END"}}]}}]}}\\n')
    sys.stdout.flush()
    sys.exit(0)
elif "MODE=MODELS_LEAK_HELPER" in prompt:
    final = "OK"
elif "MODE=OVERSIZED_ONLY_ASSISTANT_MSG" in prompt:
    # No prior live assistant text, only an oversized assistant message_end (> 2048)
    big = "M" * 4000
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": big}}]}},
    }})
    emit({{"type": "turn_end"}})
    sys.exit(0)
elif "MODE=AGENT_END_WITH_USER_PREFIX" in prompt:
    # Oversized agent_end (> 64 KiB prefilter) starting with role=user & role=toolResult before assistant!
    emit({{
        "type": "agent_end",
        "isTerminal": True,
        "messages": [
            {{"role": "user", "content": "user prompt " + ("U" * 70000)}},
            {{"role": "toolResult", "content": [{{"type": "text", "text": "tool out"}}]}},
            {{"role": "assistant", "content": [{{"type": "text", "text": "AGENT_END_AFTER_USER_RECOVERED"}}]}},
        ],
    }})
    sys.exit(0)
elif "MODE=ASSISTANT_MSG_WITH_NESTED_USER_ROLE" in prompt:
    # Oversized assistant message_end (> live limit, <= replay cap) containing nested "role": "user" in tool arguments!
    emit({{
        "type": "message_end",
        "message": {{
            "role": "assistant",
            "content": [
                {{"type": "toolCall", "name": "chat", "arguments": {{"messages": [{{"role": "user", "content": "nested"}}]}}}},
                {{"type": "text", "text": "ASSISTANT_NESTED_ROLE_OK:" + ("N" * 3500)}},
            ],
        }},
    }})
    emit({{"type": "turn_end"}})
    sys.exit(0)
elif "MODE=CONTENT_BEFORE_ROLE_OVERSIZED" in prompt:
    # Oversized assistant message_end (> live limit, <= replay cap) where "content" precedes "role":"assistant"!
    payload = "CONTENT_FIRST_OMP_" + ("K" * 3500)
    line = '{{"type":"message_end","message":{{"content":[{{"type":"text","text":"' + payload + '"}}],"role":"assistant"}}}}\\n'
    sys.stdout.write(line)
    sys.stdout.flush()
    emit({{"type": "turn_end"}})
    sys.exit(0)
elif "MODE=CONTENT_BEFORE_ROLE_AFTER_EARLY" in prompt:
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "EARLY_PROGRESS"}}]}},
    }})
    payload = "CONTENT_FIRST_LATER_" + ("K" * 3500)
    line = '{{"type":"message_end","message":{{"content":[{{"type":"text","text":"' + payload + '"}}],"role":"assistant"}}}}\\n'
    sys.stdout.write(line)
    sys.stdout.flush()
    emit({{"type": "turn_end"}})
    sys.exit(0)
elif "MODE=EXEC_ENV_STRIPPED" in prompt:
    # Direct child replaces itself via exec with sanitized environment (strips CLI_AGENTS_MCP_JOB_ID!)
    os.execvpe(
        sys.executable,
        [sys.executable, "-c", "import time; time.sleep(30)"],
        {{"PATH": os.environ.get("PATH", "/usr/bin:/bin")}},
    )
elif "MODE=NONZERO_OVERSIZED_RECOVERABLE" in prompt:
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "EARLY_PROGRESS"}}]}},
    }})
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "OMP_NZ_REC:" + ("R" * 3500)}}]}},
    }})
    sys.exit(2)
elif "MODE=NONZERO_OVERSIZED_UNRECOVERABLE" in prompt:
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "EARLY_PROGRESS"}}]}},
    }})
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "OMP_NZ_TOO_BIG:" + ("U" * 10000)}}]}},
    }})
    sys.exit(2)
elif "MODE=CONTENT_FIRST_EXCEEDS_REPLAY" in prompt:
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "EARLY_PROGRESS"}}]}},
    }})
    payload = "CF_TOO_BIG_" + ("C" * 10000)
    line = '{{"type":"message_end","message":{{"content":[{{"type":"text","text":"' + payload + '"}}],"role":"assistant"}}}}\\n'
    sys.stdout.write(line)
    sys.stdout.flush()
    emit({{"type": "turn_end"}})
    sys.exit(0)
elif "MODE=CONTENT_FIRST_TOOLRESULT_EXCEEDS_REPLAY" in prompt:
    emit({{
        "type": "message_end",
        "message": {{"role": "assistant", "content": [{{"type": "text", "text": "KEEP_VALID_ANSWER"}}]}},
    }})
    payload = "TOOL_BIG_" + ("T" * 10000)
    line = '{{"type":"message_end","message":{{"content":[{{"type":"text","text":"' + payload + '"}}],"role":"toolResult"}}}}\\n'
    sys.stdout.write(line)
    sys.stdout.flush()
    emit({{"type": "turn_end"}})
    sys.exit(0)
elif "MODE=ECHO_CALL_CHAIN" in prompt:
    final = (
        "CALL_CHAIN="
        + os.environ.get("CLI_AGENTS_MCP_CALL_CHAIN", "")
        + "|MAX_DEPTH="
        + os.environ.get("CLI_AGENTS_MCP_MAX_DEPTH", "")
    )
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


def test_build_child_env_strips_herdr_pane_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERDR_ENV", "1")
    monkeypatch.setenv("HERDR_SOCKET_PATH", "/tmp/herdr.sock")
    monkeypatch.setenv("HERDR_PANE_ID", "w1:p1")
    monkeypatch.setenv("HERDR_TAB_ID", "w1:t1")
    monkeypatch.setenv("HERDR_WORKSPACE_ID", "w1")
    monkeypatch.setenv("herdr_custom", "lower")
    monkeypatch.setenv("CLI_AGENTS_MCP_KEEP_TEST", "keep")

    env = build_child_env()
    for key in env:
        assert not key.upper().startswith("HERDR_"), f"unexpected leaked env var: {key}"
    assert env["CLI_AGENTS_MCP_KEEP_TEST"] == "keep"

    explicit = build_child_env(extra_env={"HERDR_EXPLICIT": "ok"})
    assert explicit["HERDR_EXPLICIT"] == "ok"
    assert "HERDR_PANE_ID" not in explicit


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
        add_dirs=[extra_dir.name],
        idle_timeout_sec=45,
    )
    job_id = started["job_id"]
    job_dir = existing_root / job_id
    assert stat.S_IMODE(job_dir.stat().st_mode) == 0o700

    res = await mgr.wait(job_id)
    assert res["state"] == "done"
    assert "--no-tools --tools read,grep,glob" in res["final_text"]
    assert f"--add-dir {extra_dir}" in res["final_text"]
    assert "--profile workprof" in res["final_text"]

    await mgr.wait(job_id, idle_timeout_sec=0)
    assert mgr.status(job_id)["idle_timeout_sec"] == 45

    # mode="restore" uses non-interactive --resume with default prompt, preserving profile & add_dirs
    restored = await mgr.resume(job_id=job_id, mode="restore")
    assert restored["idle_timeout_sec"] == 45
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
        assert mgr.status(forged_id)["state"] == "orphaned_unverified"
        forged_cancel = await mgr.cancel(forged_id)
        assert forged_cancel["state"] == "orphaned_unverified"
        assert forged_cancel["terminated"] is False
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
    assert not has_live_group_members(bg["pid"])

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

        def fileno(self) -> int:
            return self._inner.fileno()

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
        assert mgr3.status(reused_id)["state"] == "orphaned_unverified"
        reused_cancel = await mgr3.cancel(reused_id)
        assert reused_cancel["state"] == "orphaned_unverified"
        assert reused_cancel["terminated"] is False
        # Unrelated descendant in reused PGID MUST still be alive!
        os.kill(child_pid, 0)
    finally:
        try:
            os.kill(child_pid, 9)
        except OSError:
            pass

    await mgr3.shutdown()


@pytest.mark.asyncio
async def test_round5_fd_cancel_pidfd_sanitized_helper_pinned_session_replay_and_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r5_state"
    mgr = OmpJobManager(state_dir=state, omp_bin=str(fake), cancel_grace_sec=0.4)

    # 1. [Finding #1] Cancelling replay mid-thread must NEVER double-close ev_fd
    ev_id = "omp-deadbeef21"
    ev_dir = state / ev_id
    ev_dir.mkdir(parents=True)
    (ev_dir / "events.jsonl").write_text(
        json.dumps({"type": "agent_end", "messages": [{"role": "assistant", "content": [{"type": "text", "text": "OK"}]}]}) + "\n",
        encoding="utf-8",
    )
    worker_started = threading.Event()
    worker_release = threading.Event()
    worker_result: dict[str, object] = {}

    def blocking_replay(fobj):
        fd_num = fobj.fileno()
        worker_started.set()
        worker_release.wait(timeout=5.0)
        # If coroutine double-closed fd_num on cancellation, fstat would fail or hit a different inode
        st_still_open = os.fstat(fd_num)
        worker_result["ino"] = st_still_open.st_ino
        res = omp_manager_mod._recover_text_from_omp_events_open_file_orig(fobj)
        worker_result["closed_after"] = fobj.closed
        return res

    monkeypatch.setattr(
        omp_manager_mod,
        "_recover_text_from_omp_events_open_file_orig",
        omp_manager_mod._recover_text_from_omp_events_open_file,
        raising=False,
    )
    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", blocking_replay)

    cancel_task = asyncio.create_task(
        omp_manager_mod._recover_text_from_omp_events_async(mgr._root_ref(), ev_id)
    )
    while not worker_started.is_set():
        await asyncio.sleep(0.01)
    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task

    # Open an unrelated file right after cancel to ensure the worker's FD was NOT recycled!
    sentinel_file = tmp_path / "sentinel.txt"
    sentinel_file.write_text("unrelated", encoding="utf-8")
    sentinel_fd = os.open(sentinel_file, os.O_RDONLY)
    try:
        worker_release.set()
        for _ in range(100):
            if "closed_after" in worker_result:
                break
            await asyncio.sleep(0.02)
        assert worker_result.get("ino") == (ev_dir / "events.jsonl").stat().st_ino
        assert worker_result.get("closed_after") is True
        # Sentinel FD must still be intact and point to sentinel.txt
        assert os.fstat(sentinel_fd).st_ino == sentinel_file.stat().st_ino
    finally:
        os.close(sentinel_fd)
    monkeypatch.undo()

    # 2. [Finding #2] Orphan cancellation uses pidfd_send_signal (never os.kill) and withholds signals if pidfd unavailable
    pidfd_id = "omp-deadbeef22"
    p_env = dict(os.environ)
    p_env[JOB_ENV_VAR] = pidfd_id
    p_env[STATE_ENV_VAR] = state_id_from_fd(mgr._state_root_fd) or ""
    p_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=p_env,
        start_new_session=True,
    )
    try:
        p_start = get_proc_start_time(p_proc.pid)
        p_dir = state / pidfd_id
        p_dir.mkdir(parents=True)
        (p_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": pidfd_id,
                    "session_id": "pidfd-sid",
                    "session_dir": str(p_dir / "session"),
                    "state": "running",
                    "terminated": False,
                    "pid": p_proc.pid,
                    "proc_start_time": p_start,
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                    "events_path": str(p_dir / "events.jsonl"),
                    "final_text_path": str(p_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )

        # (2a) When pidfd_open raises ENOSYS, withhold signals completely (never fall back to os.kill)
        def fake_enosys(*args, **kwargs):
            raise OSError(errno.ENOSYS, "Function not implemented")

        monkeypatch.setattr(os, "pidfd_open", fake_enosys)
        unavail_res = await mgr.cancel(pidfd_id)
        assert unavail_res["state"] == "orphaned_unverified"
        assert unavail_res["terminated"] is False
        assert p_proc.poll() is None  # Still alive — zero signals sent!
        monkeypatch.undo()

        # (2b) When pidfd is available, signalling goes strictly through signal.pidfd_send_signal (never os.kill)
        sent_signals: list[int] = []
        real_pidfd_send = signal.pidfd_send_signal

        def spy_pidfd_send(pidfd: int, sig: int) -> None:
            sent_signals.append(sig)
            return real_pidfd_send(pidfd, sig)

        def forbid_os_kill(pid: int, sig: int) -> None:
            if sig != 0:
                raise AssertionError(f"racy os.kill({pid}, {sig}) must not be called")

        monkeypatch.setattr(signal, "pidfd_send_signal", spy_pidfd_send)
        monkeypatch.setattr(os, "kill", forbid_os_kill)
        ok_cancel = await mgr.cancel(pidfd_id)
        assert ok_cancel["state"] == "cancelled"
        assert ok_cancel["terminated"] is True
        assert signal.SIGTERM in sent_signals
        p_proc.wait(timeout=3.0)
        monkeypatch.undo()
    finally:
        if p_proc.poll() is None:
            p_proc.kill()
            p_proc.wait()

    # 3. [Finding #3a] Verified parent + sanitized-env helper in same pgid:
    #    cancel() kills verified parent via pidfd, sees helper remaining -> orphaned_unverified (NOT cancelled/terminated=True)
    san_id = "omp-deadbeef23"
    san_env = dict(os.environ)
    san_env[JOB_ENV_VAR] = san_id
    san_env[STATE_ENV_VAR] = state_id_from_fd(mgr._state_root_fd) or ""
    san_parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import os, subprocess, sys, time; "
                "clean = {k: v for k, v in os.environ.items() if not k.startswith('CLI_AGENTS_MCP_')}; "
                "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], env=clean); "
                "print(c.pid, flush=True); "
                "time.sleep(30)"
            ),
        ],
        stdout=subprocess.PIPE,
        env=san_env,
        start_new_session=True,
    )
    helper_pid = int(san_parent.stdout.readline().decode().strip())
    try:
        san_start = get_proc_start_time(san_parent.pid)
        san_dir = state / san_id
        (san_dir / "session").mkdir(parents=True)
        (san_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": san_id,
                    "session_id": "san-sid",
                    "session_dir": str(san_dir / "session"),
                    "state": "running",
                    "terminated": False,
                    "pid": san_parent.pid,
                    "proc_start_time": san_start,
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                    "events_path": str(san_dir / "events.jsonl"),
                    "final_text_path": str(san_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        assert mgr.status(san_id)["state"] == "orphaned"
        san_cancel = await mgr.cancel(san_id)
        san_parent.wait(timeout=3.0)
        assert san_cancel["state"] == "orphaned_unverified"
        assert san_cancel["terminated"] is False
        assert helper_pid in san_cancel["remaining_pids"]
        # meta.json MUST remain terminated=False (not overwritten to cancelled!)
        assert json.loads((san_dir / "meta.json").read_text())["terminated"] is False
        # Helper process MUST still be alive (never signalled!)
        os.kill(helper_pid, 0)
        # Subsequent status/wait/resume all stay blocked as orphaned_unverified
        assert mgr.status(san_id)["state"] == "orphaned_unverified"
        with pytest.raises(RuntimeError, match="legacy/unverified"):
            await mgr.wait(san_id)
        with pytest.raises(ValueError, match="orphaned_unverified"):
            await mgr.resume(job_id=san_id, mode="restore")
    finally:
        if san_parent.poll() is None:
            san_parent.kill()
            san_parent.wait()
        try:
            os.kill(helper_pid, signal.SIGKILL)
        except OSError:
            pass

    # 4. [Finding #3b] Live job with surviving descendant sets terminated=False and is NOT evicted
    monkeypatch.setattr(omp_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)
    real_drain = omp_manager_mod.drain_readers_after_exit

    async def fake_drain_surviving(*args, **kwargs) -> bool:
        await real_drain(*args, **kwargs)
        return False

    monkeypatch.setattr(omp_manager_mod, "drain_readers_after_exit", fake_drain_surviving)
    dstate_job = await mgr.start(prompt="surviving child sim", cwd=str(tmp_path))
    dstate_result = await mgr.wait(dstate_job["job_id"])
    assert dstate_result["terminated"] is False
    assert mgr.status(dstate_job["job_id"])["terminated"] is False
    assert json.loads((state / dstate_job["job_id"] / "meta.json").read_text())["terminated"] is False
    monkeypatch.setattr(omp_manager_mod, "drain_readers_after_exit", real_drain)
    for i in range(3):
        j = await mgr.start(prompt=f"normal {i}", cwd=str(tmp_path))
        await mgr.wait(j["job_id"])
    assert dstate_job["job_id"] in mgr._jobs
    monkeypatch.undo()

    # 5. [Finding #5] Replay recovers matching final record > live limit (<= replay cap),
    #    and explicitly fails (never returning earlier progress as done) if > replay cap
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    rec = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(tmp_path))
    rec_res = await mgr.wait(rec["job_id"])
    assert rec_res["state"] == "done"
    assert rec_res["final_text"].startswith("RECOVERED_BIG:")
    assert len(rec_res["final_text"]) > 3500

    too_big = await mgr.start(prompt="MODE=OVERSIZED_FINAL_EXCEEDS_REPLAY", cwd=str(tmp_path))
    big_res = await mgr.wait(too_big["job_id"])
    assert big_res["state"] == "failed"
    assert big_res["final_text"] != "EARLY_PROGRESS"
    assert "events.jsonl" in (big_res.get("error") or "")
    monkeypatch.undo()

    # 6. [Finding #9] Legacy cancelled/stalled without finished_at caught as orphaned_unverified
    leg_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        for suffix, st_name in (("24", "cancelled"), ("25", "stalled")):
            lid = f"omp-deadbeef{suffix}"
            ldir = state / lid
            (ldir / "session").mkdir(parents=True)
            (ldir / "meta.json").write_text(
                json.dumps(
                    {
                        "job_id": lid,
                        "session_id": f"leg-{suffix}",
                        "session_dir": str(ldir / "session"),
                        "state": st_name,
                        "pid": leg_proc.pid,
                        "owner_pid": 99999999,
                        "cwd": str(tmp_path),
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

        # Completed legacy cancelled WITH finished_at stays cancelled
        done_leg_id = "omp-deadbeef26"
        done_leg_dir = state / done_leg_id
        done_leg_dir.mkdir(parents=True)
        (done_leg_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": done_leg_id,
                    "session_id": "leg-done",
                    "session_dir": str(done_leg_dir / "session"),
                    "state": "cancelled",
                    "finished_at": 1700000000.0,
                    "pid": leg_proc.pid,
                    "owner_pid": 99999999,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                }
            ),
            encoding="utf-8",
        )
        assert mgr.status(done_leg_id)["state"] == "cancelled"
    finally:
        leg_proc.kill()
        leg_proc.wait()

    await mgr.shutdown()

    # 7. [Findings #4 & #8] Pinned --session-dir via /proc/self/fd works across state_dir replacement
    #    AND replaced state_dir returns full untruncated final_text inline when path mismatches
    monkeypatch.setattr(omp_manager_mod, "FINAL_TEXT_INLINE_LIMIT", 64)
    pin_root = tmp_path / "pin_state"
    pin_mgr = OmpJobManager(state_dir=pin_root, omp_bin=str(fake), cancel_grace_sec=0.3)
    fds_before = len(os.listdir("/proc/self/fd"))
    first = await pin_mgr.start(prompt="MODE=LONG_TEXT", cwd=str(tmp_path))
    first_res = await pin_mgr.wait(first["job_id"])
    assert first_res["state"] == "done"
    assert first_res.get("final_text_truncated") is True
    assert first_res.get("final_text_path") == str(pin_root / first["job_id"] / "final.txt")
    # Meta stores logical session_dir (not /proc/self/fd/...)
    first_meta = json.loads((pin_root / first["job_id"] / "meta.json").read_text())
    assert first_meta["session_dir"] == str(pin_root / first["job_id"] / "session")
    # Session file written into pinned session dir
    orig_sess_files = list((pin_root / first["job_id"] / "session").glob("*.jsonl"))
    assert len(orig_sess_files) == 1
    assert "/proc/self/fd/" in orig_sess_files[0].read_text()

    # Swap state_dir -> decoy symlink
    moved_root = tmp_path / "pin_moved"
    decoy_root = tmp_path / "pin_decoy"
    (decoy_root / first["job_id"] / "session").mkdir(parents=True)
    (decoy_root / first["job_id"] / "final.txt").write_text("DECOY_FINAL", encoding="utf-8")
    pin_root.rename(moved_root)
    pin_root.symlink_to(decoy_root)

    # Finding #8: In-memory wait() AND disk wait() detect path mismatch and return FULL untruncated text inline!
    mem_res = await pin_mgr.wait(first["job_id"])
    assert mem_res["final_text"].startswith("LONG_BODY_")
    assert len(mem_res["final_text"]) == len("LONG_BODY_") + 240
    assert "final_text_truncated" not in mem_res
    assert "final_text_path" not in mem_res

    pin_mgr._jobs.pop(first["job_id"], None)
    disk_res = await pin_mgr.wait(first["job_id"])
    assert disk_res["final_text"].startswith("LONG_BODY_")
    assert len(disk_res["final_text"]) == len("LONG_BODY_") + 240
    assert "final_text_truncated" not in disk_res
    assert "final_text_path" not in disk_res

    # Finding #4: resume() and start() after state_dir swap still write session files into moved_root, NEVER decoy!
    resumed = await pin_mgr.resume(job_id=first["job_id"], mode="continue", prompt="after swap")
    resumed_res = await pin_mgr.wait(resumed["job_id"])
    assert resumed_res["state"] == "done"
    assert list((decoy_root / first["job_id"] / "session").iterdir()) == []
    assert "after swap" in list((moved_root / first["job_id"] / "session").glob("*.jsonl"))[0].read_text()

    started2 = await pin_mgr.start(prompt="new after swap", cwd=str(tmp_path))
    s2_res = await pin_mgr.wait(started2["job_id"])
    assert s2_res["state"] == "done"
    assert not (decoy_root / started2["job_id"]).exists()
    assert len(list((moved_root / started2["job_id"] / "session").glob("*.jsonl"))) == 1

    # No session_fd leaked in parent
    fds_after = len(os.listdir("/proc/self/fd"))
    assert fds_after - fds_before <= 2
    await pin_mgr.shutdown()


@pytest.mark.asyncio
async def test_round5_consolidation_lifecycle_replay_watchdog_and_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r5_cons_state"
    mgr = OmpJobManager(
        state_dir=state,
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.4,
        reader_eof_grace_sec=0.3,
    )

    # 1. [Item #14] 16-hex job_id + create_private_subdir_at(exist_ok=False) rejects collisions
    root_fd = open_state_root_fd(state)
    try:
        d1 = create_private_subdir_at(root_fd, "omp-0123456789abcdef", exist_ok=False)
        os.close(d1)
        with pytest.raises(FileExistsError):
            create_private_subdir_at(root_fd, "omp-0123456789abcdef", exist_ok=False)
    finally:
        os.close(root_fd)

    # 2. [Items #10, #17, #19] Deep JSON/int-digit-limit survives, lone surrogate sanitized,
    #    oversized toolResult & bulky agent_end preserve live assistant message_end text!
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_bulky = await mgr.start(prompt="MODE=TOOL_RESULT_AND_BULKY_AGENT_END", cwd=str(tmp_path))
    assert len(j_bulky["job_id"]) == len("omp-") + 16
    bulky_res = await mgr.wait(j_bulky["job_id"])
    assert bulky_res["state"] == "done"
    assert bulky_res["final_text"] == "LIVE_ASSISTANT_SURVIVES_BULKY_AGENT_END"
    monkeypatch.undo()

    j_surr = await mgr.start(prompt="MODE=DEEP_JSON_AND_LONE_SURROGATE", cwd=str(tmp_path))
    surr_res = await mgr.wait(j_surr["job_id"])
    assert surr_res["state"] == "done"
    assert "SURROGATE_OK:\ufffd:END" in surr_res["final_text"]
    assert sanitize_utf8_text("ok \ud800 🚀") == "ok \ufffd 🚀"

    # 3. [Item #9] Cancelled queued replay opens ZERO FDs
    opened_in_worker = False
    orig_open_replay = omp_manager_mod._open_events_for_replay

    def spy_open_replay(*args, **kwargs):
        nonlocal opened_in_worker
        opened_in_worker = True
        return orig_open_replay(*args, **kwargs)

    monkeypatch.setattr(omp_manager_mod, "_open_events_for_replay", spy_open_replay)
    res_cancelled = omp_manager_mod._recover_text_from_omp_events_worker(
        mgr._root_ref(), j_surr["job_id"], [True]
    )
    assert not res_cancelled.text and res_cancelled.ident is None
    assert opened_in_worker is False
    monkeypatch.undo()

    # 4. [Item #11] Wall-clock jump must NOT trigger monotonic idle watchdog
    real_time = omp_manager_mod.time.time
    jump = [0.0]
    monkeypatch.setattr(omp_manager_mod.time, "time", lambda: real_time() + jump[0])
    j_mono = await mgr.start(prompt="MODE=SLOW_ALIVE", cwd=str(tmp_path), idle_timeout_sec=2)
    await asyncio.sleep(0.1)
    jump[0] = 3600.0  # Simulate +1h NTP wall-clock jump forward!
    mono_res = await mgr.wait(j_mono["job_id"])
    assert mono_res["state"] == "done"
    assert mono_res["final_text"] == "ALIVE_COMPLETED"
    monkeypatch.undo()

    # 5. [Item #12] Failed terminal meta.json write is lazily retried on next status()
    real_write_json = omp_manager_mod.atomic_write_artifact_json
    fail_terminal = [False]

    def flaky_meta_write(dir_fd, filename, data):
        if filename == "meta.json" and fail_terminal[0] and data.get("state") == "done":
            raise OSError("ENOSPC transient")
        return real_write_json(dir_fd, filename, data)

    monkeypatch.setattr(omp_manager_mod, "atomic_write_artifact_json", flaky_meta_write)
    fail_terminal[0] = True
    j_retry = await mgr.start(prompt="retry meta", cwd=str(tmp_path))
    await mgr.wait(j_retry["job_id"])
    assert mgr._jobs[j_retry["job_id"]].persisted_terminal is False
    assert json.loads((state / j_retry["job_id"] / "meta.json").read_text())["state"] == "running"
    fail_terminal[0] = False
    assert mgr.status(j_retry["job_id"])["state"] == "done"
    assert mgr._jobs[j_retry["job_id"]].persisted_terminal is True
    assert json.loads((state / j_retry["job_id"] / "meta.json").read_text())["state"] == "done"
    monkeypatch.undo()

    # 6. [Item #4] Cancel during post-exit replay does NOT clobber exit_code==0 to "cancelled" or signal retired PGID
    replay_entered = asyncio.Event()
    replay_release = asyncio.Event()
    orig_recover = mgr._recover_events_async

    async def slow_replay(job_id: str, *, pinned_dir_fd: int | None = None, **kwargs):
        replay_entered.set()
        await replay_release.wait()
        return await orig_recover(job_id, pinned_dir_fd=pinned_dir_fd, **kwargs)

    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(mgr, "_recover_events_async", slow_replay)
    j_post = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(tmp_path))
    await asyncio.wait_for(replay_entered.wait(), timeout=5.0)
    assert mgr._jobs[j_post["job_id"]].terminated is True
    cancel_task = asyncio.create_task(mgr.cancel(j_post["job_id"]))
    await asyncio.sleep(0.05)
    replay_release.set()
    c_post_res = await asyncio.wait_for(cancel_task, timeout=5.0)
    assert c_post_res["state"] == "done"
    monkeypatch.undo()

    # 7. [Item #5] Cancelling supervisor task kills child & tears down readers BEFORE releasing reservation
    j_sup = await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=60)
    sup_job = mgr._jobs[j_sup["job_id"]]
    assert sup_job.supervisor_task is not None and sup_job.pid is not None
    await asyncio.sleep(0.05)  # Let _supervise_job enter wait_for_leader_exit + readers
    sup_job.supervisor_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sup_job.supervisor_task
    assert sup_job.done_event.is_set()
    assert sup_job.terminated is True
    assert not has_live_group_members(sup_job.pid)

    # 8. [Item #13] Surviving descendant (terminated=False): cancel() retries cleanup & peer doesn't flip to "running"
    surv_env = dict(os.environ)
    surv_id = "omp-deadbeef01234567"
    surv_env[JOB_ENV_VAR] = surv_id
    surv_env[STATE_ENV_VAR] = state_id_from_fd(mgr._state_root_fd) or ""
    surv_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], env=surv_env, start_new_session=True)
    try:
        surv_dir = state / surv_id
        (surv_dir / "session").mkdir(parents=True)
        (surv_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": surv_id,
                    "session_id": "surv-sid",
                    "session_dir": str(surv_dir / "session"),
                    "state": "done",
                    "terminated": False,
                    "finished_at": 1700000000.0,
                    "pid": surv_proc.pid,
                    "proc_start_time": get_proc_start_time(surv_proc.pid),
                    "launch_provenance": "env",
                    "owner_pid": os.getpid(),  # owner is ALIVE!
                    "owner_start_time": get_proc_start_time(os.getpid()),
                    "cwd": str(tmp_path),
                    "telemetry": {},
                    "events_path": str(surv_dir / "events.jsonl"),
                    "final_text_path": str(surv_dir / "final.txt"),
                }
            ),
            encoding="utf-8",
        )
        # Peer sees orphaned while verified descendant is alive (NOT blindly "running"), and done once exited!
        assert mgr.status(surv_id)["state"] == "orphaned"
        surv_proc.kill()
        surv_proc.wait()
        assert mgr.status(surv_id)["state"] == "done"
    finally:
        if surv_proc.poll() is None:
            surv_proc.kill()
            surv_proc.wait()

    # Owner-side cancel() on in-memory job with terminated=False retries verified cleanup and marks terminated=True
    real_drain = omp_manager_mod.drain_readers_after_exit

    async def fake_drain_false(*args, **kwargs) -> bool:
        await real_drain(*args, **kwargs)
        return False

    monkeypatch.setattr(omp_manager_mod, "drain_readers_after_exit", fake_drain_false)
    j_unterm = await mgr.start(prompt="surviving cleanup", cwd=str(tmp_path))
    await mgr.wait(j_unterm["job_id"])
    assert mgr._jobs[j_unterm["job_id"]].terminated is False
    retry_cancel = await mgr.cancel(j_unterm["job_id"])
    assert retry_cancel["terminated"] is True
    assert mgr._jobs[j_unterm["job_id"]].terminated is True
    monkeypatch.undo()

    # 9. [Item #15] Pinned job_dir_fd keeps artifacts in original dir if job dir is renamed mid-run
    j_pin = await mgr.start(prompt="MODE=SLOW_ALIVE", cwd=str(tmp_path), idle_timeout_sec=10)
    orig_jdir = state / j_pin["job_id"]
    moved_jdir = state / "moved_away_job"
    orig_jdir.rename(moved_jdir)
    decoy_jdir = state / j_pin["job_id"]
    decoy_jdir.mkdir()
    pin_res = await mgr.wait(j_pin["job_id"])
    assert pin_res["state"] == "done"
    assert (moved_jdir / "final.txt").read_text(encoding="utf-8") == "ALIVE_COMPLETED"
    assert not (decoy_jdir / "final.txt").exists()

    # 10. [Item #8] list_models cleans up leaking helper without hanging
    leak_models = tmp_path / "leak_models_omp.py"
    leak_models.write_text(
        f"#!{sys.executable}\n"
        "import json, subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "if sys.argv[1] == 'models':\n"
        "    print(json.dumps({'models': [{'provider': 'p', 'id': 'm1', 'selector': 'p/m1', 'name': 'M1', 'thinking': []}]}), flush=True)\n"
        "else:\n"
        "    print(json.dumps({}), flush=True)\n",
        encoding="utf-8",
    )
    leak_models.chmod(leak_models.stat().st_mode | stat.S_IXUSR)
    mgr_m = OmpJobManager(state_dir=tmp_path / "m_state", omp_bin=str(leak_models), reader_eof_grace_sec=0.2)
    m_res = await asyncio.wait_for(mgr_m.list_models(), timeout=5.0)
    assert m_res["total_matched"] == 1
    await mgr_m.shutdown()

    # 11. [Items #3, #6, #7] Failed _launch_job terminates child BEFORE releasing reservation,
    #     stray child cleanup works when proc is None, and shutdown rejects new starts
    order: list[str] = []
    real_term_pgid = omp_manager_mod.terminate_pgid
    real_release = mgr._reservations.release

    async def spy_term_pgid(pgid, *, proc=None, grace_sec=5.0, **kwargs):
        order.append("terminate")
        return await real_term_pgid(pgid, proc=proc, grace_sec=grace_sec, **kwargs)

    def spy_release(key: str) -> None:
        order.append(f"release:{key}")
        return real_release(key)

    def fail_persist_once(dir_fd, filename, data):
        if filename == "meta.json":
            raise OSError("persist fail during launch")
        return real_write_json(dir_fd, filename, data)

    monkeypatch.setattr(omp_manager_mod, "terminate_pgid", spy_term_pgid)
    monkeypatch.setattr(mgr._reservations, "release", spy_release)
    monkeypatch.setattr(omp_manager_mod, "atomic_write_artifact_json", fail_persist_once)
    with pytest.raises(OSError, match="persist fail during launch"):
        await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=60)
    assert order[0] == "terminate"
    assert any(x.startswith("release:") for x in order[1:])
    monkeypatch.undo()

    # [Item #7] Stray process carrying exact (job_id, state_id) cleaned up if cancelled while proc is None
    stray_id = "omp-deadbeef77777777"
    stray_env = dict(os.environ)
    stray_env[JOB_ENV_VAR] = stray_id
    stray_env[STATE_ENV_VAR] = state_id_from_fd(mgr._state_root_fd) or ""
    stray_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=stray_env,
        start_new_session=True,
    )
    try:
        cleaned = await omp_manager_mod.terminate_stray_job_processes(
            stray_id, state_id_from_fd(mgr._state_root_fd), grace_sec=0.3
        )
        assert cleaned is True
        stray_proc.wait(timeout=3.0)
    finally:
        if stray_proc.poll() is None:
            stray_proc.kill()
            stray_proc.wait()

    await mgr.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr.start(prompt="after shutdown", cwd=str(tmp_path))


@pytest.mark.asyncio
async def test_round6_final_tail_omp_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r6_omp_state"
    mgr = OmpJobManager(
        state_dir=state,
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.4,
        reader_eof_grace_sec=0.25,
    )

    # 1. [Item #9] OMP replay recovers >64KiB agent_end whose messages start with role="user" / role="toolResult"
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    j_ae = await mgr.start(prompt="MODE=AGENT_END_WITH_USER_PREFIX", cwd=str(tmp_path))
    ae_res = await mgr.wait(j_ae["job_id"])
    assert ae_res["state"] == "done"
    assert ae_res["final_text"] == "AGENT_END_AFTER_USER_RECOVERED"
    monkeypatch.undo()

    # 2. [Item #8] OMP never reports partial-spool replay as "done" after oversized assistant loss (empty live text)
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    real_open_append = omp_manager_mod.open_artifact_append

    class _FailSpoolAfterStart:
        def __init__(self, inner):
            self._inner = inner
            self._written = 0

        def write(self, data: bytes) -> int:
            if self._written + len(data) > 500:
                raise OSError("ENOSPC")
            self._written += len(data)
            return self._inner.write(data)

        def fileno(self) -> int:
            return self._inner.fileno()

        def flush(self) -> None:
            self._inner.flush()

        def close(self) -> None:
            self._inner.close()

    def failing_spool_fn(dir_fd, filename):
        f = real_open_append(dir_fd, filename)
        if filename == "events.jsonl" and f is not None:
            return _FailSpoolAfterStart(f)
        return f

    monkeypatch.setattr(omp_manager_mod, "open_artifact_append", failing_spool_fn)
    j_part = await mgr.start(prompt="MODE=OVERSIZED_ONLY_ASSISTANT_MSG", cwd=str(tmp_path))
    part_res = await mgr.wait(j_part["job_id"])
    assert part_res["state"] == "failed"
    assert "events.jsonl" in (part_res.get("error") or "")
    monkeypatch.undo()

    # 3. [Item #5 & #6] Lazy retry persists final.txt too, AND replacing job_dir after job_dir_fd closed
    #    returns full untruncated text inline via saved final_text_ident!
    monkeypatch.setattr(omp_manager_mod, "FINAL_TEXT_INLINE_LIMIT", 64)
    real_write_text = omp_manager_mod.atomic_write_artifact_text
    fail_final_flag = [True]

    def flaky_final_txt(dir_fd, filename, content):
        if filename == "final.txt" and fail_final_flag[0]:
            raise OSError("ENOSPC final")
        return real_write_text(dir_fd, filename, content)

    monkeypatch.setattr(omp_manager_mod, "atomic_write_artifact_text", flaky_final_txt)
    j_laz = await mgr.start(prompt="MODE=LONG_TEXT", cwd=str(tmp_path))
    laz_res1 = await mgr.wait(j_laz["job_id"])
    assert mgr._jobs[j_laz["job_id"]].final_text_saved is False
    assert laz_res1.get("final_text_path") == str(state / j_laz["job_id"] / "events.jsonl")
    fail_final_flag[0] = False
    # Next status() lazily retries final.txt, saves final_text_ident, and closes job_dir_fd!
    assert mgr.status(j_laz["job_id"])["state"] == "done"
    assert mgr._jobs[j_laz["job_id"]].final_text_saved is True
    assert mgr._jobs[j_laz["job_id"]].job_dir_fd is None
    assert (state / j_laz["job_id"] / "final.txt").is_file()

    # Replace job_dir with a decoy job_dir of the SAME job_id (after job_dir_fd is closed!)
    orig_jd = state / j_laz["job_id"]
    moved_jd = tmp_path / "moved_single_job_dir"
    orig_jd.rename(moved_jd)
    orig_jd.mkdir()
    (orig_jd / "final.txt").write_text("DECOY_REPLACED_JOB_DIR", encoding="utf-8")
    # In-memory wait() compares against saved final_text_ident -> mismatch -> full untruncated inline!
    laz_res2 = await mgr.wait(j_laz["job_id"])
    assert laz_res2["final_text"].startswith("LONG_BODY_")
    assert len(laz_res2["final_text"]) == len("LONG_BODY_") + 240
    assert "final_text_truncated" not in laz_res2
    assert "final_text_path" not in laz_res2
    monkeypatch.undo()

    # 4. [Item #12] cancel() during drain_readers_after_exit after exit_code==0 must NOT overwrite state to "cancelled"
    drain_entered = asyncio.Event()
    drain_release = asyncio.Event()
    real_drain = omp_manager_mod.drain_readers_after_exit

    async def slow_drain(*args, **kwargs) -> bool:
        drain_entered.set()
        await drain_release.wait()
        return await real_drain(*args, **kwargs)

    monkeypatch.setattr(omp_manager_mod, "drain_readers_after_exit", slow_drain)
    j_dr = await mgr.start(prompt="quick exit", cwd=str(tmp_path))
    await asyncio.wait_for(drain_entered.wait(), timeout=5.0)
    assert mgr._jobs[j_dr["job_id"]].exit_code == 0
    c_dr_task = asyncio.create_task(mgr.cancel(j_dr["job_id"]))
    await asyncio.sleep(0.05)
    drain_release.set()
    c_dr_res = await asyncio.wait_for(c_dr_task, timeout=5.0)
    assert c_dr_res["state"] == "done"
    monkeypatch.undo()

    # 5. [Item #13] Peer cancel() on finished owner's surviving verified helper persists terminated=True keeping state="done"
    peer_id = "omp-deadbeef98765432"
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
        (peer_dir / "session").mkdir(parents=True)
        (peer_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": peer_id,
                    "session_id": "peer-sid",
                    "session_dir": str(peer_dir / "session"),
                    "state": "done",
                    "terminated": False,
                    "finished_at": 1700000000.0,
                    "pid": peer_helper.pid,
                    "proc_start_time": get_proc_start_time(peer_helper.pid),
                    "launch_provenance": "env",
                    "owner_pid": os.getpid(),  # owner is STILL ALIVE, but finished_at is set!
                    "owner_start_time": get_proc_start_time(os.getpid()),
                    "cwd": str(tmp_path),
                    "telemetry": {},
                }
            ),
            encoding="utf-8",
        )
        p_cancel = await mgr.cancel(peer_id)
        peer_helper.wait(timeout=3.0)
        assert p_cancel["state"] == "done"
        assert p_cancel["terminated"] is True
        assert p_cancel["persisted"] is True
        persisted_meta = json.loads((peer_dir / "meta.json").read_text())
        assert persisted_meta["state"] == "done"
        assert persisted_meta["terminated"] is True
        assert persisted_meta.get("error") is None
    finally:
        if peer_helper.poll() is None:
            peer_helper.kill()
            peer_helper.wait()

    # 6. [Item #14] Pre-start supervisor cancellation persists "failed" before closing job_dir_fd
    j_pre = await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=60)
    pre_job = mgr._jobs[j_pre["job_id"]]
    assert pre_job.supervisor_task is not None
    # Cancel IMMEDIATELY without yielding (pre-start path!)
    pre_job.supervisor_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pre_job.supervisor_task
    assert pre_job.done_event.is_set()
    assert pre_job.job_dir_fd is None
    assert json.loads((state / j_pre["job_id"] / "meta.json").read_text())["state"] == "failed"

    # 7. [Items #2 & #11] omp_models preserves already-received stdout on pipe-drain timeout & cleans tagged helper
    stuck_models = tmp_path / "stuck_models_omp.py"
    stuck_models.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, subprocess, sys\n"
        "# Spawn SIGTERM-ignoring child holding stdout open, then leader prints JSON and exits!\n"
        "subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])\n"
        "if sys.argv[1] == 'models':\n"
        "    assert os.environ.get('CLI_AGENTS_MCP_JOB_ID', '').startswith('omp-models-')\n"
        "    print(json.dumps({'models': [{'provider': 'p', 'id': 'm1', 'selector': 'p/m1', 'name': 'M1', 'thinking': []}]}), flush=True)\n"
        "else:\n"
        "    print(json.dumps({}), flush=True)\n",
        encoding="utf-8",
    )
    stuck_models.chmod(stuck_models.stat().st_mode | stat.S_IXUSR)
    mgr_sm = OmpJobManager(state_dir=tmp_path / "sm_state", omp_bin=str(stuck_models), reader_eof_grace_sec=0.15)
    sm_res = await asyncio.wait_for(mgr_sm.list_models(), timeout=5.0)
    assert sm_res["total_matched"] == 1
    await mgr_sm.shutdown()

    # 8. [Item #4] shutdown() gates new disk replays
    await mgr.shutdown()
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr._recover_events_async(j_ae["job_id"])


@pytest.mark.asyncio
async def test_round7_omp_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r7_omp_state"
    mgr = OmpJobManager(
        state_dir=state,
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.25,
        reader_eof_grace_sec=0.2,
    )

    # 1. [R7 #2.1] Manual cancel() / SIGKILL uses pidfd_send_signal and NEVER calls raw os.killpg
    killpg_calls: list[tuple[int, int]] = []
    real_killpg = os.killpg

    def spy_killpg(pgid: int, sig: int) -> None:
        if sig != 0:
            killpg_calls.append((pgid, sig))
        return real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", spy_killpg)
    j_ign = await mgr.start(prompt="MODE=IGNORE_SIGTERM", cwd=str(tmp_path), idle_timeout_sec=60)
    await asyncio.sleep(0.05)
    c_res = await mgr.cancel(j_ign["job_id"])
    assert c_res["state"] == "cancelled"
    assert killpg_calls == []
    monkeypatch.undo()

    # 2. [R7 #2.2] drain_readers_after_exit with leader_start_time=None + sanitized-env helper
    #    returns group_gone=False WITHOUT signalling the unverified helper!
    sanitized_proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        (
            "import os, subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
            "env={'PATH': os.environ.get('PATH', '/usr/bin:/bin')}, "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
            "print('leader-done', flush=True)"
        ),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    assert sanitized_proc.stdout is not None and sanitized_proc.stderr is not None
    try:
        r_out = asyncio.create_task(sanitized_proc.stdout.read())
        r_err = asyncio.create_task(sanitized_proc.stderr.read())
        await sanitized_proc.wait()
        gone = await omp_manager_mod.drain_readers_after_exit(
            sanitized_proc.pid,
            sanitized_proc,
            [r_out, r_err],
            leader_start_time=None,
            job_id="omp-fastleader0001",
            state_id=mgr._state_id,
            eof_grace_sec=0.1,
            kill_grace_sec=0.1,
        )
        assert gone is False
        assert has_live_group_members(sanitized_proc.pid) is True
    finally:
        try:
            real_killpg(sanitized_proc.pid, signal.SIGKILL)
        except OSError:
            pass

    # 3. [R7 #2.4b] Assistant message_end with nested "role": "user" in tool arguments is NOT dropped by replay!
    nested_hdr = (
        b'{"type":"message_end","message":{"role":"assistant","content":['
        b'{"type":"toolCall","arguments":{"messages":[{"role": "user","content":"hi"}]}}]}}'
    )
    assert omp_manager_mod._omp_replay_header_matches(nested_hdr) is True
    assert omp_manager_mod._classify_omp_oversized_prefix(nested_hdr) == "message_end"
    assert omp_manager_mod._omp_replay_header_matches(
        b'{"type":"message_end","message":{"role":"toolResult","content":[]}}'
    ) is False

    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_nest = await mgr.start(prompt="MODE=ASSISTANT_MSG_WITH_NESTED_USER_ROLE", cwd=str(tmp_path))
    nest_res = await mgr.wait(j_nest["job_id"])
    assert nest_res["state"] == "done"
    assert nest_res["final_text"].startswith("ASSISTANT_NESTED_ROLE_OK:")
    monkeypatch.undo()

    # 4. [R7 #2.4c] Pinning events_ident from raw_f.fileno() catches events.jsonl rotation before close!
    monkeypatch.setattr(omp_manager_mod, "FINAL_TEXT_INLINE_LIMIT", 64)
    real_write_text = omp_manager_mod.atomic_write_artifact_text
    real_open_append = omp_manager_mod.open_artifact_append

    def fail_final_only(dir_fd, filename, content):
        if filename == "final.txt":
            raise OSError("ENOSPC final")
        return real_write_text(dir_fd, filename, content)

    class _RotateBeforeClose:
        def __init__(self, inner, path: Path):
            self._inner = inner
            self._path = path

        def write(self, data: bytes) -> int:
            return self._inner.write(data)

        def flush(self) -> None:
            self._inner.flush()

        def fileno(self) -> int:
            # Simulate log rotation right before raw_f is closed: replace path with empty new inode!
            if self._path.exists():
                self._path.rename(self._path.with_name("events.jsonl.rotated"))
                self._path.write_text("", encoding="utf-8")
            return self._inner.fileno()

        def close(self) -> None:
            self._inner.close()

    rot_job_id_holder: list[str] = []

    def open_append_rotate(dir_fd, filename):
        f = real_open_append(dir_fd, filename)
        if filename == "events.jsonl" and f is not None and rot_job_id_holder:
            return _RotateBeforeClose(f, state / rot_job_id_holder[0] / "events.jsonl")
        return f

    # Grab job_id via wrapper on _create_job_dirs so _RotateBeforeClose knows exact path
    orig_create = mgr._create_job_dirs

    def spy_create(job_id: str, *, create_session: bool):
        rot_job_id_holder.clear()
        rot_job_id_holder.append(job_id)
        return orig_create(job_id, create_session=create_session)

    monkeypatch.setattr(mgr, "_create_job_dirs", spy_create)
    monkeypatch.setattr(omp_manager_mod, "open_artifact_append", open_append_rotate)
    monkeypatch.setattr(omp_manager_mod, "atomic_write_artifact_text", fail_final_only)
    j_rot = await mgr.start(prompt="MODE=LONG_TEXT", cwd=str(tmp_path))
    rot_res = await mgr.wait(j_rot["job_id"])
    assert rot_res["state"] == "done"
    assert rot_res["final_text"].startswith("LONG_BODY_")
    assert len(rot_res["final_text"]) == len("LONG_BODY_") + 240
    assert "final_text_truncated" not in rot_res
    assert "final_text_path" not in rot_res
    monkeypatch.undo()

    # 5. [R7 #2.5a] shutdown() retries unsaved final.txt before closing job_dir_fd!
    #    j_rot above failed final.txt during wait(); verify final.txt is NOT on disk yet, then shutdown() writes it!
    assert mgr._jobs[j_rot["job_id"]].final_text_saved is False
    assert not (state / j_rot["job_id"] / "final.txt").exists()

    # 6. [R7 #2.5c] Peer cancel() on finished owner's surviving helper preserves original disk error (even non-None)
    err_id = "omp-deadbeef11223344"
    err_env = dict(os.environ)
    err_env[JOB_ENV_VAR] = err_id
    err_env[STATE_ENV_VAR] = state_id_from_fd(mgr._state_root_fd) or ""
    err_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=err_env,
        start_new_session=True,
    )
    try:
        err_dir = state / err_id
        (err_dir / "session").mkdir(parents=True)
        (err_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": err_id,
                    "session_id": "err-sid",
                    "session_dir": str(err_dir / "session"),
                    "state": "failed",
                    "error": "original provider timeout",
                    "terminated": False,
                    "finished_at": 1700000000.0,
                    "pid": err_proc.pid,
                    "proc_start_time": get_proc_start_time(err_proc.pid),
                    "launch_provenance": "env",
                    "owner_pid": 99999999,
                    "owner_start_time": 1,
                    "cwd": str(tmp_path),
                    "telemetry": {},
                }
            ),
            encoding="utf-8",
        )
        ec_res = await mgr.cancel(err_id)
        err_proc.wait(timeout=3.0)
        assert ec_res["state"] == "failed"
        assert ec_res["terminated"] is True
        disk_after = json.loads((err_dir / "meta.json").read_text())
        assert disk_after["state"] == "failed"
        assert disk_after["error"] == "original provider timeout"
        assert disk_after["terminated"] is True
    finally:
        if err_proc.poll() is None:
            err_proc.kill()
            err_proc.wait()

    # 7. [R7 #2.3] Interrupted shutdown() #1 + second shutdown() #2 waits for running replay thread
    #    before closing _state_root_fd!
    rep_started = threading.Event()
    rep_release = threading.Event()
    fd_valid_at_exit: list[bool] = []
    orig_open_file = omp_manager_mod._recover_text_from_omp_events_open_file

    def blocking_worker(fobj):
        rep_started.set()
        rep_release.wait(timeout=5.0)
        try:
            fd_valid_at_exit.append(mgr._state_root_fd is not None and os.fstat(mgr._state_root_fd).st_ino > 0)
        except OSError:
            fd_valid_at_exit.append(False)
        return orig_open_file(fobj)

    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", blocking_worker)
    replay_task = asyncio.create_task(mgr._recover_events_async(j_nest["job_id"]))
    while not rep_started.is_set():
        await asyncio.sleep(0.01)

    # First shutdown() gets cancelled while worker thread is still running!
    sd1 = asyncio.create_task(mgr.shutdown())
    await asyncio.sleep(0.05)
    assert not sd1.done()
    sd1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sd1
    assert mgr._state_root_fd is not None  # Still open!

    # Second shutdown() STILL waits for the running worker thread before closing _state_root_fd!
    sd2 = asyncio.create_task(mgr.shutdown())
    await asyncio.sleep(0.05)
    assert not sd2.done()
    assert mgr._state_root_fd is not None
    rep_release.set()
    await asyncio.wait_for(sd2, timeout=5.0)
    await asyncio.gather(replay_task, return_exceptions=True)
    assert fd_valid_at_exit == [True]
    assert mgr._state_root_fd is None
    # Verify [R7 #2.5a]: shutdown() retried unsaved final.txt for j_rot BEFORE closing job_dir_fd!
    assert (state / j_rot["job_id"] / "final.txt").read_text(encoding="utf-8").startswith("LONG_BODY_")
    monkeypatch.undo()

    # 8. [R7 #2.5b] list_models() rejected after shutdown, and active list_models() cancelled & awaited during shutdown!
    with pytest.raises(RuntimeError, match="shutting down"):
        await mgr.list_models()

    slow_models = tmp_path / "slow_models_omp.py"
    slow_models.write_text(
        f"#!{sys.executable}\nimport time\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    slow_models.chmod(slow_models.stat().st_mode | stat.S_IXUSR)
    mgr_m = OmpJobManager(state_dir=tmp_path / "r7_m_state", omp_bin=str(slow_models), cancel_grace_sec=0.2)
    m_call = asyncio.create_task(mgr_m.list_models())
    await asyncio.sleep(0.1)
    assert len(mgr_m._model_tasks) > 0
    await asyncio.wait_for(mgr_m.shutdown(), timeout=5.0)
    assert len(mgr_m._model_tasks) == 0
    with pytest.raises(asyncio.CancelledError):
        await m_call


@pytest.mark.asyncio
async def test_round8_pidfd_fallback_ident_replay_eviction_and_role_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r8_omp_state"
    mgr = OmpJobManager(
        state_dir=state,
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.25,
        reader_eof_grace_sec=0.2,
    )

    # 1. [R8 #1 & #8] Unverified proc.pid (reused PID mismatch) and identity-less force_kill_pgid_sync send ZERO signals
    dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        class _StaleProc:
            pid = dummy.pid
            returncode = None

            async def wait(self) -> int:
                await asyncio.sleep(10)
                return 0

        omp_manager_mod.force_kill_pgid_sync(dummy.pid)  # No proc/job_id/leader_start_time -> no-op
        assert dummy.poll() is None
        omp_manager_mod.force_kill_pgid_sync(
            dummy.pid,
            proc=_StaleProc(),  # type: ignore[arg-type]
            leader_start_time=1,
            job_id="omp-nonexistent1234",
            state_id=mgr._state_id,
        )
        assert dummy.poll() is None
        await omp_manager_mod.terminate_pgid(
            dummy.pid,
            proc=_StaleProc(),  # type: ignore[arg-type]
            leader_start_time=1,  # Wrong start time
            job_id="omp-nonexistent1234",
            state_id=mgr._state_id,
            grace_sec=0.05,
        )
        assert dummy.poll() is None  # Unverified process was NEVER signalled!
    finally:
        dummy.kill()
        dummy.wait()

    # 2. [R8 #2] Owned child cancel() does NOT hang when pidfd_open or pidfd_send_signal raises ENOSYS/EPERM
    for err_no in (errno.ENOSYS, errno.EPERM):
        def fail_pidfd(*args, _err=err_no, **kwargs):
            raise OSError(_err, "pidfd blocked")

        j_sec = await mgr.start(prompt="MODE=IGNORE_SIGTERM", cwd=str(tmp_path), idle_timeout_sec=60)
        await asyncio.sleep(0.05)
        monkeypatch.setattr(os, "pidfd_open", fail_pidfd)
        c_sec = await asyncio.wait_for(mgr.cancel(j_sec["job_id"]), timeout=3.0)
        assert c_sec["state"] == "cancelled"
        assert not has_live_group_members(j_sec["pid"])
        monkeypatch.undo()

        j_sec2 = await mgr.start(prompt="MODE=IGNORE_SIGTERM", cwd=str(tmp_path), idle_timeout_sec=60)
        await asyncio.sleep(0.05)
        monkeypatch.setattr(signal, "pidfd_send_signal", fail_pidfd)
        c_sec2 = await asyncio.wait_for(mgr.cancel(j_sec2["job_id"]), timeout=3.0)
        assert c_sec2["state"] == "cancelled"
        assert not has_live_group_members(j_sec2["pid"])
        monkeypatch.undo()

    # 3. [R8 #6] OMP message_end role filter supports "content" preceding "role":"assistant"
    #    while still rejecting toolResult whose content mentions "role":"assistant"
    content_first_hdr = (
        b'{"type":"message_end","message":{"content":[{"type":"text","text":"short"}],"role":"assistant"}}'
    )
    assert omp_manager_mod._omp_replay_header_matches(content_first_hdr) is True
    assert omp_manager_mod._classify_omp_oversized_prefix(content_first_hdr) == "message_end"
    tool_with_assist_str = (
        b'{"type":"message_end","message":{"role":"toolResult","content":[{"type":"text","text":"\\"role\\":\\"assistant\\""}]}}'
    )
    assert omp_manager_mod._omp_replay_header_matches(tool_with_assist_str) is False
    assert omp_manager_mod._classify_omp_oversized_prefix(tool_with_assist_str) is None

    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_cf = await mgr.start(prompt="MODE=CONTENT_BEFORE_ROLE_OVERSIZED", cwd=str(tmp_path))
    cf_res = await mgr.wait(j_cf["job_id"])
    assert cf_res["state"] == "done"
    assert cf_res["final_text"].startswith("CONTENT_FIRST_OMP_")
    monkeypatch.undo()

    # 4. [R8 #3] Live replay verifies expected_ident=job.events_ident and rejects rotated decoy events.jsonl
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    real_open_append = omp_manager_mod.open_artifact_append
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
                        "type": "message_end",
                        "message": {"role": "assistant", "content": [{"type": "text", "text": "DECOY_ROTATED_OMP"}]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

    orig_create = mgr._create_job_dirs

    def spy_create(job_id: str, *, create_session: bool):
        rot_jid.clear()
        rot_jid.append(job_id)
        return orig_create(job_id, create_session=create_session)

    def open_append_rot(dir_fd, filename):
        f = real_open_append(dir_fd, filename)
        if filename == "events.jsonl" and f is not None and rot_jid:
            return _RotateDecoyOnClose(f, state / rot_jid[0] / "events.jsonl")
        return f

    monkeypatch.setattr(mgr, "_create_job_dirs", spy_create)
    monkeypatch.setattr(omp_manager_mod, "open_artifact_append", open_append_rot)
    j_decoy = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(tmp_path))
    decoy_res = await mgr.wait(j_decoy["job_id"])
    assert decoy_res["state"] == "failed"
    assert "DECOY_ROTATED_OMP" not in decoy_res["final_text"]
    assert not (state / j_decoy["job_id"] / "final.txt").exists()
    monkeypatch.undo()

    # 5. [R8 #4] job.active_replays blocks cache eviction and job_dir_fd closure while replay worker is active
    monkeypatch.setattr(omp_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)
    j_act = await mgr.start(prompt="active replay pin", cwd=str(tmp_path))
    await mgr.wait(j_act["job_id"])
    act_job = mgr._jobs[j_act["job_id"]]
    # Re-open a pinned dir_fd on act_job to simulate an in-flight replay using job.job_dir_fd
    act_job.job_dir_fd = os.open(state / j_act["job_id"], os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    rep_started = threading.Event()
    rep_release = threading.Event()
    orig_of = omp_manager_mod._recover_text_from_omp_events_open_file

    def hold_replay(fobj):
        rep_started.set()
        rep_release.wait(timeout=5.0)
        return orig_of(fobj)

    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", hold_replay)
    rep_t = asyncio.create_task(mgr._recover_events_async(j_act["job_id"], job=act_job))
    while not rep_started.is_set():
        await asyncio.sleep(0.01)
    assert act_job.active_replays == 1
    # Complete two more jobs to trigger eviction; act_job MUST stay cached with open job_dir_fd!
    for i in range(2):
        jn = await mgr.start(prompt=f"evict trigger {i}", cwd=str(tmp_path))
        await mgr.wait(jn["job_id"])
    assert j_act["job_id"] in mgr._jobs
    assert act_job.job_dir_fd is not None
    rep_release.set()
    await asyncio.wait_for(rep_t, timeout=5.0)
    assert act_job.active_replays == 0
    monkeypatch.undo()

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_round9_omp_direct_child_events_ident_eio_nonzero_and_fd_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r9_omp_state"
    mgr = OmpJobManager(
        state_dir=state,
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.25,
        reader_eof_grace_sec=0.2,
    )

    # 1. [R9 #1a] Owned direct child that ran `exec env -i` (strips JOB_ID) is cleanly cancelled via pidfd!
    killpg_calls: list[int] = []
    real_killpg = os.killpg

    def spy_killpg(pgid: int, sig: int) -> None:
        if sig != 0:
            killpg_calls.append(sig)
        return real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", spy_killpg)
    j_env = await mgr.start(prompt="MODE=EXEC_ENV_STRIPPED", cwd=str(tmp_path), idle_timeout_sec=60)
    await asyncio.sleep(0.1)
    c_env = await asyncio.wait_for(mgr.cancel(j_env["job_id"]), timeout=3.0)
    assert c_env["state"] == "cancelled"
    assert not has_live_group_members(j_env["pid"])
    assert killpg_calls == []  # Signalled cleanly via pidfd_send_signal using ppid+start_ticks!
    monkeypatch.undo()

    # 2. [R9 #1b / R10 B.1] When pidfd raises ENOSYS, owned child cancel uses proc.terminate()/kill()
    #    (NEVER calls raw os.killpg or scans /proc for helper PIDs!)
    killpg_nosys: list[int] = []
    os_kill_targets: list[int] = []
    real_os_kill = os.kill

    def spy_killpg_nosys(pgid: int, sig: int) -> None:
        if sig != 0:
            killpg_nosys.append(sig)
        return real_killpg(pgid, sig)

    def spy_os_kill(pid: int, sig: int) -> None:
        if sig != 0:
            os_kill_targets.append(pid)
        return real_os_kill(pid, sig)

    def fail_enosys(*args, **kwargs):
        raise OSError(errno.ENOSYS, "Function not implemented")

    j_nosys = await mgr.start(prompt="MODE=IGNORE_SIGTERM", cwd=str(tmp_path), idle_timeout_sec=60)
    await asyncio.sleep(0.05)
    monkeypatch.setattr(os, "pidfd_open", fail_enosys)
    monkeypatch.setattr(os, "killpg", spy_killpg_nosys)
    monkeypatch.setattr(os, "kill", spy_os_kill)
    c_nosys = await asyncio.wait_for(mgr.cancel(j_nosys["job_id"]), timeout=3.0)
    assert c_nosys["state"] == "cancelled"
    assert c_nosys["terminated"] is True
    assert killpg_nosys == []
    assert all(p == j_nosys["pid"] for p in os_kill_targets)
    assert not has_live_group_members(j_nosys["pid"])
    monkeypatch.undo()

    # 3. [R9 #5a & #4] Content-first message_end AFTER earlier progress triggers replay;
    #    nonzero-exit replays recoverable oversized message AND clears stale progress on unrecoverable!
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_cfa = await mgr.start(prompt="MODE=CONTENT_BEFORE_ROLE_AFTER_EARLY", cwd=str(tmp_path))
    cfa_res = await mgr.wait(j_cfa["job_id"])
    assert cfa_res["state"] == "done"
    assert cfa_res["final_text"].startswith("CONTENT_FIRST_LATER_")

    j_nz_rec = await mgr.start(prompt="MODE=NONZERO_OVERSIZED_RECOVERABLE", cwd=str(tmp_path))
    nz_rec_res = await mgr.wait(j_nz_rec["job_id"])
    assert nz_rec_res["state"] == "failed"
    assert nz_rec_res["final_text"].startswith("OMP_NZ_REC:")

    j_nz_big = await mgr.start(prompt="MODE=NONZERO_OVERSIZED_UNRECOVERABLE", cwd=str(tmp_path))
    nz_big_res = await mgr.wait(j_nz_big["job_id"])
    assert nz_big_res["state"] == "failed"
    assert nz_big_res["final_text"] == ""
    assert not (state / j_nz_big["job_id"] / "final.txt").exists()
    monkeypatch.undo()

    # 4. [R9 #3] Replay EIO discards partial earlier progress and flags read_error=True
    class _EioFile:
        def __init__(self) -> None:
            self._calls = 0

        def read(self, _n: int = -1) -> bytes:
            self._calls += 1
            if self._calls == 1:
                return (
                    json.dumps(
                        {
                            "type": "message_end",
                            "message": {"role": "assistant", "content": [{"type": "text", "text": "PARTIAL_EIO"}]},
                        }
                    ).encode()
                    + b"\n"
                )
            raise OSError(errno.EIO, "Input/output error")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    eio = omp_manager_mod._recover_text_from_omp_events_open_file(_EioFile())  # type: ignore[arg-type]
    assert eio.text == ""
    assert eio.read_error is True

    # 5. [R9 #6] Unrelated replay on Job A does NOT hold completed Job B's job_dir_fd open
    j_a = await mgr.start(prompt="job a", cwd=str(tmp_path))
    await mgr.wait(j_a["job_id"])
    job_a = mgr._jobs[j_a["job_id"]]
    job_a.job_dir_fd = os.open(state / j_a["job_id"], os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    rep_started = threading.Event()
    rep_release = threading.Event()
    orig_of = omp_manager_mod._recover_text_from_omp_events_open_file

    def hold_a(fobj):
        rep_started.set()
        rep_release.wait(timeout=5.0)
        return orig_of(fobj)

    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", hold_a)
    rep_a = asyncio.create_task(mgr._recover_events_async(j_a["job_id"], job=job_a))
    while not rep_started.is_set():
        await asyncio.sleep(0.01)
    assert len(mgr._active_replay_threads) == 1
    j_b = await mgr.start(prompt="job b finishes during a replay", cwd=str(tmp_path))
    await mgr.wait(j_b["job_id"])
    assert mgr._jobs[j_b["job_id"]].job_dir_fd is None  # Closed immediately!
    rep_release.set()
    await asyncio.wait_for(rep_a, timeout=5.0)
    monkeypatch.undo()

    # 6. [R9 #2] Persisted events_ident in meta.json rejects rotated events.jsonl on a FRESH manager's disk wait()!
    meta_b = json.loads((state / j_b["job_id"] / "meta.json").read_text())
    assert isinstance(meta_b.get("events_ident"), list) and len(meta_b["events_ident"]) == 2
    (state / j_b["job_id"] / "final.txt").unlink()
    ev_path = state / j_b["job_id"] / "events.jsonl"
    ev_path.rename(ev_path.with_name("events.jsonl.orig"))
    ev_path.write_text(
        json.dumps(
            {
                "type": "message_end",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "DECOY_FRESH_OMP"}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    fresh_mgr = OmpJobManager(state_dir=state, omp_bin=str(fake))
    fresh_res = await fresh_mgr.wait(j_b["job_id"])
    assert fresh_res["state"] == "failed"
    assert "DECOY_FRESH_OMP" not in fresh_res["final_text"]
    await fresh_mgr.shutdown()
    await mgr.shutdown()


@pytest.mark.asyncio
async def test_round10_recursion_guard_and_omp_micro_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. [R10 A] Hard recursion guard unit checks (direct cycle, indirect cycle, depth limit, custom/invalid depth)
    assert guard_and_extend_call_chain("omp", {}) == "omp"
    assert guard_and_extend_call_chain("codex", {CALL_CHAIN_ENV_VAR: "omp"}) == "omp,codex"
    assert guard_and_extend_call_chain("omp", {CALL_CHAIN_ENV_VAR: " Codex ", MAX_DEPTH_ENV_VAR: "bogus"}) == "codex,omp"
    assert guard_and_extend_call_chain("omp", {CALL_CHAIN_ENV_VAR: "codex", MAX_DEPTH_ENV_VAR: "-3"}) == "codex,omp"
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        guard_and_extend_call_chain("omp", {CALL_CHAIN_ENV_VAR: "omp"})
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        guard_and_extend_call_chain("omp", {CALL_CHAIN_ENV_VAR: "omp,codex", MAX_DEPTH_ENV_VAR: "5"})
    with pytest.raises(ValueError, match="Nested CLI call depth limit exceeded"):
        guard_and_extend_call_chain("pi", {CALL_CHAIN_ENV_VAR: "omp,codex"})
    with pytest.raises(ValueError, match="Nested CLI call depth limit exceeded"):
        guard_and_extend_call_chain("codex", {CALL_CHAIN_ENV_VAR: "omp", MAX_DEPTH_ENV_VAR: "1"})
    with pytest.raises(ValueError, match="Nested CLI call depth limit exceeded"):
        guard_and_extend_call_chain("omp", {MAX_DEPTH_ENV_VAR: "0"})

    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r10_omp_state"
    mgr = OmpJobManager(
        state_dir=state,
        omp_bin=str(fake),
        watchdog_interval_sec=0.1,
        cancel_grace_sec=0.25,
        reader_eof_grace_sec=0.2,
    )

    # End-to-end OMP call-chain propagation, blocking on start()/resume(), and non-blocking list_models()
    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "codex")
    j_cc = await mgr.start(prompt="MODE=ECHO_CALL_CHAIN", cwd=str(tmp_path))
    cc_res = await mgr.wait(j_cc["job_id"])
    assert cc_res["state"] == "done"
    assert cc_res["final_text"] == "CALL_CHAIN=codex,omp|MAX_DEPTH="

    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "omp")
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        await mgr.start(prompt="loop", cwd=str(tmp_path))
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        await mgr.resume(job_id=j_cc["job_id"], prompt="loop")
    # list_models() is read-only metadata discovery -> NOT blocked
    models_res = await mgr.list_models()
    assert models_res["total_matched"] >= 1
    monkeypatch.delenv(CALL_CHAIN_ENV_VAR, raising=False)

    # 2. [R10 B.1] _open_verified_single_pidfd refuses ppid-only match when leader_start_time is None
    env_stripped = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        start_new_session=True,
    )
    try:
        from cli_agents_mcp.runtime import _open_verified_single_pidfd

        pfd, ok = _open_verified_single_pidfd(
            env_stripped.pid, leader_start_time=None, job_id="omp-missing0000", allow_direct_child=True
        )
        assert pfd is None and ok is True
        assert env_stripped.poll() is None
    finally:
        env_stripped.kill()
        env_stripped.wait()

    # 3. [R10 B.3] events_ident is captured & persisted in meta.json immediately while job is still running
    j_live = await mgr.start(prompt="MODE=STALL", cwd=str(tmp_path), idle_timeout_sec=60)
    live_meta = None
    for _ in range(50):
        live_meta = json.loads((state / j_live["job_id"] / "meta.json").read_text())
        if live_meta.get("events_ident") is not None:
            break
        await asyncio.sleep(0.02)
    assert live_meta is not None and isinstance(live_meta.get("events_ident"), list)
    c_live = await mgr.cancel(j_live["job_id"])
    assert "terminated" in c_live and c_live["terminated"] is True

    # 4. [R10 B.2 & B.5] OMP content-first message_end > replay cap sets skipped_msg=True + answer_unrecoverable=True,
    #    while content-first toolResult > replay cap does NOT falsely fail!
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    j_cf_big = await mgr.start(prompt="MODE=CONTENT_FIRST_EXCEEDS_REPLAY", cwd=str(tmp_path))
    cf_big_res = await mgr.wait(j_cf_big["job_id"])
    assert cf_big_res["state"] == "failed"
    assert cf_big_res["final_text"] == ""
    cf_meta = json.loads((state / j_cf_big["job_id"] / "meta.json").read_text())
    assert cf_meta.get("answer_unrecoverable") is True

    # Fresh manager disk wait() respects answer_unrecoverable=True and NEVER restores EARLY_PROGRESS!
    fresh = OmpJobManager(state_dir=state, omp_bin=str(fake))
    fresh_unrec = await fresh.wait(j_cf_big["job_id"])
    assert fresh_unrec["state"] == "failed"
    assert fresh_unrec["final_text"] == ""
    await fresh.shutdown()

    j_cf_tr = await mgr.start(prompt="MODE=CONTENT_FIRST_TOOLRESULT_EXCEEDS_REPLAY", cwd=str(tmp_path))
    cf_tr_res = await mgr.wait(j_cf_tr["job_id"])
    assert cf_tr_res["state"] == "done"
    assert cf_tr_res["final_text"] == "KEEP_VALID_ANSWER"
    monkeypatch.undo()

    # 5. [R10 B.4] Disk wait() verifies events.jsonl against worker's read_ident (swap after open -> inline full text!)
    monkeypatch.setattr(omp_manager_mod, "FINAL_TEXT_INLINE_LIMIT", 64)
    j_long = await mgr.start(prompt="MODE=LONG_TEXT", cwd=str(tmp_path))
    await mgr.wait(j_long["job_id"])
    (state / j_long["job_id"] / "final.txt").unlink()
    orig_of = omp_manager_mod._recover_text_from_omp_events_open_file

    def rotate_during_disk_replay(fobj):
        ev_p = state / j_long["job_id"] / "events.jsonl"
        if ev_p.exists():
            ev_p.rename(ev_p.with_name("events.jsonl.moved"))
            ev_p.write_text("", encoding="utf-8")
        return orig_of(fobj)

    fresh2 = OmpJobManager(state_dir=state, omp_bin=str(fake))
    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", rotate_during_disk_replay)
    disk_rot_res = await fresh2.wait(j_long["job_id"])
    assert disk_rot_res["final_text"].startswith("LONG_BODY_")
    assert len(disk_rot_res["final_text"]) == len("LONG_BODY_") + 240
    assert "final_text_truncated" not in disk_rot_res
    assert "final_text_path" not in disk_rot_res
    await fresh2.shutdown()
    monkeypatch.undo()

    # 6. [R10 B.7] Completing a job's replay immediately closes job.job_dir_fd when active_replays hits 0
    j_close = await mgr.start(prompt="close on replay done", cwd=str(tmp_path))
    await mgr.wait(j_close["job_id"])
    close_job = mgr._jobs[j_close["job_id"]]
    close_job.job_dir_fd = os.open(state / j_close["job_id"], os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    await mgr._recover_events_async(j_close["job_id"], job=close_job)
    assert close_job.active_replays == 0
    assert close_job.job_dir_fd is None  # Closed immediately by _mark_thread_done!

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_round11_omp_ancestor_guard_transient_eio_and_disk_cancel_terminated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")

    # 1. [R11 #1] Real subprocess test: parent sets CALL_CHAIN=codex + MAX_DEPTH=1, spawns child with STRIPPED env!
    child_code = (
        "import json, os\n"
        "from cli_agents_mcp.runtime import guard_and_extend_call_chain\n"
        "assert 'CLI_AGENTS_MCP_CALL_CHAIN' not in os.environ\n"
        "assert 'CLI_AGENTS_MCP_MAX_DEPTH' not in os.environ\n"
        "out = {}\n"
        "try:\n"
        "    guard_and_extend_call_chain('codex')\n"
        "except ValueError as e:\n"
        "    out['cycle_err'] = str(e)\n"
        "try:\n"
        "    guard_and_extend_call_chain('omp')\n"
        "except ValueError as e:\n"
        "    out['depth_err'] = str(e)\n"
        "print(json.dumps(out))\n"
    )
    parent_code = (
        "import os, subprocess, sys; "
        "stripped = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'PYTHONPATH': os.environ['PYTHONPATH']}; "
        f"p = subprocess.run([sys.executable, '-c', {child_code!r}], env=stripped, capture_output=True, text=True, check=True); "
        "sys.stdout.write(p.stdout)"
    )
    p_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": src_dir,
        CALL_CHAIN_ENV_VAR: "codex",
        MAX_DEPTH_ENV_VAR: "1",
    }
    proc1 = subprocess.run(
        [sys.executable, "-c", parent_code], env=p_env, capture_output=True, text=True, check=True, timeout=10
    )
    res1 = json.loads(proc1.stdout)
    assert "Recursive CLI invocation blocked" in res1.get("cycle_err", "")
    assert "Nested CLI call depth limit exceeded" in res1.get("depth_err", "")

    # Stripped child inherits CALL_CHAIN=codex + MAX_DEPTH=3 and propagates BOTH!
    child_code_prop = (
        "import json, os; "
        "from cli_agents_mcp.runtime import guard_call_chain_env; "
        "assert 'CLI_AGENTS_MCP_CALL_CHAIN' not in os.environ; "
        "assert 'CLI_AGENTS_MCP_MAX_DEPTH' not in os.environ; "
        "print(json.dumps(guard_call_chain_env('omp')))"
    )
    parent_code_prop = (
        "import os, subprocess, sys; "
        "stripped = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'PYTHONPATH': os.environ['PYTHONPATH']}; "
        f"p = subprocess.run([sys.executable, '-c', {child_code_prop!r}], env=stripped, capture_output=True, text=True, check=True); "
        "sys.stdout.write(p.stdout)"
    )
    p_env_prop = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": src_dir,
        CALL_CHAIN_ENV_VAR: "codex",
        MAX_DEPTH_ENV_VAR: "3",
    }
    proc2 = subprocess.run(
        [sys.executable, "-c", parent_code_prop], env=p_env_prop, capture_output=True, text=True, check=True, timeout=10
    )
    res2 = json.loads(proc2.stdout)
    assert res2 == {CALL_CHAIN_ENV_VAR: "codex,omp", MAX_DEPTH_ENV_VAR: "3"}

    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r11_omp_state"
    mgr = OmpJobManager(state_dir=state, omp_bin=str(fake), cancel_grace_sec=0.3)

    # Child CLI launched by OmpJobManager receives propagated MAX_DEPTH too
    monkeypatch.setenv(CALL_CHAIN_ENV_VAR, "codex")
    monkeypatch.setenv(MAX_DEPTH_ENV_VAR, "3")
    j_prop = await mgr.start(prompt="MODE=ECHO_CALL_CHAIN", cwd=str(tmp_path))
    prop_res = await mgr.wait(j_prop["job_id"])
    assert prop_res["final_text"] == "CALL_CHAIN=codex,omp|MAX_DEPTH=3"
    monkeypatch.delenv(CALL_CHAIN_ENV_VAR, raising=False)
    monkeypatch.delenv(MAX_DEPTH_ENV_VAR, raising=False)

    # 2. [R11 #2] Transient EIO during live replay marks run failed & clears stale text,
    #    but does NOT set answer_unrecoverable=True -> fresh manager recovers once EIO clears!
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    orig_of = omp_manager_mod._recover_text_from_omp_events_open_file

    def transient_eio_of(fobj):
        with fobj:
            pass
        return omp_manager_mod.AgentReplay(read_error=True, transient=True)

    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", transient_eio_of)
    j_eio = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(tmp_path))
    eio_res = await mgr.wait(j_eio["job_id"])
    assert eio_res["state"] == "failed"
    assert eio_res["final_text"] == ""
    assert not (state / j_eio["job_id"] / "final.txt").exists()
    eio_meta = json.loads((state / j_eio["job_id"] / "meta.json").read_text())
    assert eio_meta.get("answer_unrecoverable") is False

    # Once transient EIO clears, fresh manager recovers the intact spool!
    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", orig_of)
    fresh = OmpJobManager(state_dir=state, omp_bin=str(fake))
    rec_res = await fresh.wait(j_eio["job_id"])
    assert rec_res["final_text"].startswith("RECOVERED_BIG:")

    # 3. [R11 #4] Disk-backed cancel() includes "terminated" for finished, legacy, and peer-running jobs
    c_done = await fresh.cancel(j_prop["job_id"])
    assert c_done["state"] == "done"
    assert c_done["terminated"] is True

    leg_done_id = "omp-deadbeef11112222"
    (state / leg_done_id).mkdir(parents=True)
    (state / leg_done_id / "meta.json").write_text(
        json.dumps({"job_id": leg_done_id, "session_id": "s1", "state": "done", "cwd": str(tmp_path)}),
        encoding="utf-8",
    )
    assert (await fresh.cancel(leg_done_id))["terminated"] is True

    peer_run_id = "omp-deadbeef33334444"
    (state / peer_run_id).mkdir(parents=True)
    (state / peer_run_id / "meta.json").write_text(
        json.dumps(
            {
                "job_id": peer_run_id,
                "session_id": "s2",
                "state": "running",
                "terminated": False,
                "owner_pid": os.getpid(),
                "owner_start_time": get_proc_start_time(os.getpid()),
                "cwd": str(tmp_path),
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
async def test_round12_omp_pid1_ancestor_terminated_reconcile_same_server_eio_retry_and_malformed_ident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cli_agents_mcp import runtime as rt

    # 1. [R12 #1] Ancestor /proc walk inspects PID 1 (container entrypoint CLI) before stopping
    monkeypatch.delenv(CALL_CHAIN_ENV_VAR, raising=False)
    monkeypatch.delenv(MAX_DEPTH_ENV_VAR, raising=False)
    monkeypatch.setattr(rt, "_read_linux_proc_stat", lambda pid: ("S", 1, 1, 100) if pid != 1 else ("S", 0, 1, 1))
    monkeypatch.setattr(
        rt,
        "_read_linux_proc_env_vars",
        lambda pid, keys: {CALL_CHAIN_ENV_VAR: "omp", MAX_DEPTH_ENV_VAR: "1"} if pid == 1 else {},
    )
    with pytest.raises(ValueError, match="Recursive CLI invocation blocked"):
        guard_and_extend_call_chain("omp")
    with pytest.raises(ValueError, match="Nested CLI call depth limit exceeded"):
        guard_and_extend_call_chain("codex")
    monkeypatch.undo()

    # 4. [R12 #4] parse_events_ident fails closed on malformed non-None values
    assert rt.parse_events_ident(None) is None
    assert rt.parse_events_ident([7, 42]) == (7, 42)
    assert rt.parse_events_ident([True, 42]) == (-1, -1)
    assert rt.parse_events_ident("corrupt") == (-1, -1)

    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r12_omp_state"
    mgr = OmpJobManager(state_dir=state, omp_bin=str(fake), cancel_grace_sec=0.3)

    # 3. [R12 #3] Transient EIO (even with skipped_msg=True before EIO) never sets answer_unrecoverable=True,
    #    and retrying wait() on the SAME owning server recovers final_text, saves final.txt, and marks state="done"!
    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    orig_of = omp_manager_mod._recover_text_from_omp_events_open_file

    def eio_after_skip_of(fobj):
        with fobj:
            pass
        return omp_manager_mod.AgentReplay(skipped_msg=True, read_error=True, transient=True)

    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", eio_after_skip_of)
    j_eio = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(tmp_path))
    r_fail = await mgr.wait(j_eio["job_id"])
    assert r_fail["state"] == "failed"
    assert r_fail["final_text"] == ""
    assert mgr._jobs[j_eio["job_id"]].answer_unrecoverable is False
    assert mgr._jobs[j_eio["job_id"]].replay_read_failed is True

    # EIO clears -> retry wait() on the SAME owning manager (pure read-only, immutable terminal state)!
    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", orig_of)
    meta_before = (state / j_eio["job_id"] / "meta.json").read_text(encoding="utf-8")
    r_ok = await mgr.wait(j_eio["job_id"])
    assert r_ok["state"] == "failed"
    assert r_ok["state"] == mgr.status(j_eio["job_id"])["state"]
    assert r_ok["final_text"].startswith("RECOVERED_BIG:")
    assert not (state / j_eio["job_id"] / "final.txt").exists()
    assert (state / j_eio["job_id"] / "meta.json").read_text(encoding="utf-8") == meta_before
    meta_before_obj = json.loads(meta_before)
    assert meta_before_obj["replay_read_failed"] is True
    assert isinstance(meta_before_obj["events_size"], int) and meta_before_obj["events_size"] > 0
    monkeypatch.undo()

    # 2. [R12 #2] Dead owner + dead child group with terminated=False reconciles terminated=True on disk cancel()
    gone_id = "omp-deadbeef99990001"
    (state / gone_id).mkdir(parents=True)
    (state / gone_id / "meta.json").write_text(
        json.dumps(
            {
                "job_id": gone_id,
                "session_id": "s-gone",
                "state": "running",
                "terminated": False,
                "pid": 99999999,
                "proc_start_time": 1,
                "launch_provenance": "env",
                "owner_pid": 99999999,
                "owner_start_time": 1,
                "cwd": str(tmp_path),
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    c_gone = await mgr.cancel(gone_id)
    assert c_gone["state"] == "failed"
    assert c_gone["terminated"] is True

    # 4b. [R12 #4] Malformed non-None events_ident in meta.json fails closed on disk wait()
    bad_id = "omp-deadbeef99990002"
    bad_dir = state / bad_id
    bad_dir.mkdir(parents=True)
    (bad_dir / "events.jsonl").write_text(
        json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "SHOULD_NOT_BYPASS"}]}}) + "\n",
        encoding="utf-8",
    )
    (bad_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": bad_id,
                "session_id": "s-bad",
                "state": "done",
                "terminated": True,
                "events_ident": [True, 123],
                "cwd": str(tmp_path),
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    bad_res = await mgr.wait(bad_id)
    assert bad_res["state"] == "failed"
    assert "SHOULD_NOT_BYPASS" not in bad_res["final_text"]

    await mgr.shutdown()


@pytest.mark.asyncio
async def test_round13_omp_readonly_replay_recovery_eviction_replace_truncate_and_emfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_omp(tmp_path)
    state = tmp_path / "r13_omp_state"
    mgr = OmpJobManager(state_dir=state, omp_bin=str(fake), cancel_grace_sec=0.3)

    monkeypatch.setattr(omp_manager_mod, "DEFAULT_STREAM_LIMIT", 2048)
    monkeypatch.setattr(omp_manager_mod, "MAX_REPLAY_MATCH_LINE_BYTES", 8192)
    monkeypatch.setattr(omp_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 1)
    orig_of = omp_manager_mod._recover_text_from_omp_events_open_file

    def transient_eio_of(fobj):
        with fobj:
            pass
        return omp_manager_mod.AgentReplay(read_error=True, transient=True)

    # 1. Evicted & restarted disk wait() agrees with cached wait() & status() (immutable state="failed"),
    #    recovers final_text read-only with zero retained FDs and zero disk writes!
    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", transient_eio_of)
    j1 = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(tmp_path))
    r1 = await mgr.wait(j1["job_id"])
    assert r1["state"] == "failed"
    await asyncio.sleep(0.05)  # Allow _mark_thread_done callback to run
    assert mgr._jobs[j1["job_id"]].replay_read_failed is True
    assert mgr._jobs[j1["job_id"]].job_dir_fd is None
    meta1_before = (state / j1["job_id"] / "meta.json").read_text(encoding="utf-8")
    meta1_obj = json.loads(meta1_before)
    assert meta1_obj["replay_read_failed"] is True
    assert meta1_obj["events_size"] == (state / j1["job_id"] / "events.jsonl").stat().st_size

    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", orig_of)
    r1_cached = await mgr.wait(j1["job_id"])
    assert r1_cached["state"] == "failed"
    assert r1_cached["state"] == mgr.status(j1["job_id"])["state"]
    assert r1_cached["error"] == r1["error"]
    assert r1_cached["final_text"].startswith("RECOVERED_BIG:")

    for i in range(2):
        jn = await mgr.start(prompt=f"normal job to evict j1 {i}", cwd=str(tmp_path))
        await mgr.wait(jn["job_id"])
    assert j1["job_id"] not in mgr._jobs

    r1_evicted = await mgr.wait(j1["job_id"])
    assert r1_evicted["state"] == "failed"
    assert r1_evicted["error"] == r1["error"]
    assert r1_evicted["final_text"] == r1_cached["final_text"]

    fresh = OmpJobManager(state_dir=state, omp_bin=str(fake))
    r1_fresh = await fresh.wait(j1["job_id"])
    assert r1_fresh["state"] == "failed"
    assert r1_fresh["error"] == r1["error"]
    assert r1_fresh["final_text"] == r1_cached["final_text"]
    assert not (state / j1["job_id"] / "final.txt").exists()
    assert (state / j1["job_id"] / "meta.json").read_text(encoding="utf-8") == meta1_before

    # 1b. Cancelled disk job does NOT flip state="cancelled" to "failed" on replay rejection!
    canc_id = "omp-deadbeef13131313"
    canc_dir = state / canc_id
    canc_dir.mkdir(parents=True)
    (canc_dir / "meta.json").write_text(
        json.dumps(
            {
                "job_id": canc_id,
                "session_id": "s-canc",
                "state": "cancelled",
                "terminated": True,
                "error": "Cancelled by caller.",
                "events_ident": [999, 999],
                "events_size": 100,
                "cwd": str(tmp_path),
                "telemetry": {},
            }
        ),
        encoding="utf-8",
    )
    r_canc = await fresh.wait(canc_id)
    assert r_canc["state"] == "cancelled"
    assert r_canc["error"] == "Cancelled by caller."
    assert r_canc["final_text"] == ""

    # 2. Replaced job dir is NEVER written to during wait() retry (zero decoy mutation, decoy rejected)!
    monkeypatch.setattr(omp_manager_mod, "MAX_CACHED_TERMINAL_JOBS", 16)
    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", transient_eio_of)
    j_rep = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(tmp_path))
    assert (await mgr.wait(j_rep["job_id"]))["state"] == "failed"
    await asyncio.sleep(0.05)
    assert mgr._jobs[j_rep["job_id"]].job_dir_fd is None

    orig_rep_dir = state / j_rep["job_id"]
    moved_rep_dir = tmp_path / "moved_rep_omp"
    orig_rep_dir.rename(moved_rep_dir)
    orig_rep_dir.mkdir()
    decoy_ev = orig_rep_dir / "events.jsonl"
    decoy_ev.write_text(
        json.dumps({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "DECOY_TEXT"}]}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", orig_of)
    r_rep = await mgr.wait(j_rep["job_id"])
    assert r_rep["state"] == "failed"
    assert r_rep["final_text"] == ""
    assert sorted(p.name for p in orig_rep_dir.iterdir()) == ["events.jsonl"]

    # 3. Partial in-place spool truncation (keeping EARLY_PROGRESS on same inode!) is rejected via events_size!
    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", transient_eio_of)
    j_trunc = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(tmp_path))
    r_trunc_init = await mgr.wait(j_trunc["job_id"])
    assert r_trunc_init["state"] == "failed"
    trunc_meta_before = (state / j_trunc["job_id"] / "meta.json").read_text(encoding="utf-8")
    # Also verify skipped_agent_end on replay_read_failed rejects stale EARLY_PROGRESS on cached & disk wait()!
    def skipped_ae_after_early_of(fobj):
        with fobj:
            pass
        return omp_manager_mod.AgentReplay(text="EARLY_PROGRESS", skipped_agent_end=True)

    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", skipped_ae_after_early_of)
    for label_res in (await mgr.wait(j_trunc["job_id"]), await fresh.wait(j_trunc["job_id"])):
        assert label_res["state"] == "failed"
        assert label_res["final_text"] == ""

    # Truncate events.jsonl in place right after EARLY_PROGRESS line (same inode, valid JSONL, < events_size!)
    ev_trunc_path = state / j_trunc["job_id"] / "events.jsonl"
    raw_ev = ev_trunc_path.read_bytes()
    cut_at = raw_ev.index(b"EARLY_PROGRESS")
    cut_end = raw_ev.index(b"\n", cut_at) + 1
    assert cut_end < len(raw_ev)
    with open(ev_trunc_path, "r+b") as tf:
        tf.truncate(cut_end)

    monkeypatch.setattr(omp_manager_mod, "_recover_text_from_omp_events_open_file", orig_of)
    r_trunc_cached = await mgr.wait(j_trunc["job_id"])
    assert r_trunc_cached["state"] == "failed"
    assert r_trunc_cached["final_text"] == ""
    assert r_trunc_cached.get("error") == r_trunc_init.get("error")
    r_trunc_disk = await fresh.wait(j_trunc["job_id"])
    assert r_trunc_disk["state"] == "failed"
    assert r_trunc_disk["final_text"] == ""
    assert r_trunc_disk.get("error") == r_trunc_init.get("error")
    assert not (state / j_trunc["job_id"] / "final.txt").exists()
    assert (state / j_trunc["job_id"] / "meta.json").read_text(encoding="utf-8") == trunc_meta_before

    # 4. Transient EMFILE when opening events.jsonl keeps replay_read_failed=True,
    #    never sets answer_unrecoverable=True, and recovers final_text read-only once EMFILE clears!
    real_os_open = omp_manager_mod.os.open
    fail_emfile = [True]

    def flaky_open(path, flags, *args, **kwargs):
        if fail_emfile[0] and path == "events.jsonl" and (flags & os.O_ACCMODE) == os.O_RDONLY:
            raise OSError(errno.EMFILE, "Too many open files")
        return real_os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(omp_manager_mod.os, "open", flaky_open)
    j_em = await mgr.start(prompt="MODE=OVERSIZED_FINAL_RECOVERABLE", cwd=str(tmp_path))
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
    assert r_em_ok["final_text"].startswith("RECOVERED_BIG:")
    assert not (state / j_em["job_id"] / "final.txt").exists()

    monkeypatch.undo()
    await fresh.shutdown()
    await mgr.shutdown()
