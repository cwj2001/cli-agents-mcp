"""Async subprocess lifecycle, idle-liveness watchdog, and durable job state for Codex CLI."""

from __future__ import annotations

import asyncio
import json
import os
import time
import tomllib
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..runtime import (
    DEFAULT_IDLE_TIMEOUT_SEC,
    DEFAULT_STREAM_LIMIT,
    FINAL_TEXT_INLINE_LIMIT,
    STDERR_TAIL_LIMIT,
    TERMINAL_STATES,
    ProgressCallback,
    atomic_write_json,
    build_child_env,
    is_pid_alive,
    read_line_safe,
    resolve_binary,
    terminate_process_group,
)
from .events import CodexTelemetry

VALID_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
VALID_SANDBOX_MODES = ("read-only", "workspace-write", "danger-full-access")


@dataclass
class CodexJob:
    job_id: str
    job_dir: Path
    cwd: str
    kind: str  # "exec" | "review" | "resume"
    requested_model: str | None
    requested_effort: str | None
    sandbox: str
    profile: str | None
    idle_timeout_sec: int
    parent_job_id: str | None = None
    thread_id: str | None = None
    state: str = "running"
    pid: int | None = None
    exit_code: int | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    last_activity_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    telemetry: CodexTelemetry = field(default_factory=CodexTelemetry)
    stderr_tail: deque[str] = field(default_factory=lambda: deque(maxlen=STDERR_TAIL_LIMIT))
    proc: asyncio.subprocess.Process | None = field(default=None, repr=False)
    supervisor_task: asyncio.Task[None] | None = field(default=None, repr=False)
    done_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    progress_callbacks: list[ProgressCallback] = field(default_factory=list, repr=False)
    progress_seq: int = 0
    _last_persist_at: float = 0.0

    @property
    def meta_path(self) -> Path:
        return self.job_dir / "meta.json"

    @property
    def events_path(self) -> Path:
        return self.job_dir / "events.jsonl"

    @property
    def stderr_path(self) -> Path:
        return self.job_dir / "stderr.log"

    @property
    def last_message_path(self) -> Path:
        return self.job_dir / "last_message.txt"

    @property
    def final_text_path(self) -> Path:
        return self.job_dir / "final.txt"

    def to_meta(self, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else now
        end_ts = self.finished_at if self.finished_at is not None else ts
        snap = self.telemetry.snapshot(ts)
        return {
            "job_id": self.job_id,
            "parent_job_id": self.parent_job_id,
            "thread_id": self.telemetry.thread_id or self.thread_id,
            "kind": self.kind,
            "state": self.state,
            "pid": self.pid,
            "cwd": self.cwd,
            "requested_model": self.requested_model,
            "requested_effort": self.requested_effort,
            "sandbox": self.sandbox,
            "profile": self.profile,
            "idle_timeout_sec": self.idle_timeout_sec,
            "started_at": self.started_at,
            "last_activity_at": self.last_activity_at,
            "finished_at": self.finished_at,
            "elapsed_sec": round(max(0.0, end_ts - self.started_at), 1),
            "idle_sec": round(max(0.0, ts - self.last_activity_at), 1)
            if self.state == "running"
            else 0.0,
            "exit_code": self.exit_code,
            "error": self.error,
            "stderr_tail": list(self.stderr_tail),
            "telemetry": snap,
            "events_path": str(self.events_path),
            "final_text_path": str(self.final_text_path),
        }

    def persist(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_persist_at) < 2.0:
            return
        self._last_persist_at = now
        atomic_write_json(self.meta_path, self.to_meta(now))


class CodexJobManager:
    """Manages async `codex exec --json` subprocesses, live telemetry, idle watchdogs, and persistence."""

    def __init__(
        self,
        state_dir: Path | str | None = None,
        codex_bin: str | None = None,
        codex_home: Path | str | None = None,
        watchdog_interval_sec: float = 2.0,
        cancel_grace_sec: float = 5.0,
    ) -> None:
        default_dir = Path(
            os.environ.get(
                "CODEX_MCP_STATE_DIR",
                Path.home() / ".cache" / "cli-agents-mcp" / "codex",
            )
        )
        self.state_dir = Path(state_dir) if state_dir is not None else default_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._explicit_codex_bin = codex_bin
        self._codex_home = (
            Path(codex_home)
            if codex_home is not None
            else Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
        )
        self.watchdog_interval_sec = watchdog_interval_sec
        self.cancel_grace_sec = cancel_grace_sec
        self._jobs: dict[str, CodexJob] = {}

    def _codex_bin(self) -> str:
        return resolve_binary(
            "codex",
            explicit=self._explicit_codex_bin,
            env_var="CODEX_BIN",
            fallback_paths=(
                Path.home() / ".local" / "share" / "mise" / "installs" / "node" / "latest" / "bin" / "codex",
                Path.home() / ".local" / "bin" / "codex",
            ),
        )

    def _child_env(self, codex_bin: str) -> dict[str, str]:
        return build_child_env((str(Path(codex_bin).parent),))

    def list_models(self, query: str = "", limit: int = 30) -> dict[str, Any]:
        """Return safe Codex config defaults and compact models from configured model_catalog_json."""
        cfg_path = self._codex_home / "config.toml"
        configured: dict[str, Any] = {}
        catalog_path: Path | None = None

        if cfg_path.is_file():
            try:
                cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
                for key in (
                    "model",
                    "model_provider",
                    "model_reasoning_effort",
                    "sandbox_mode",
                    "approval_policy",
                ):
                    if key in cfg:
                        configured[key] = cfg[key]
                raw_cat = cfg.get("model_catalog_json")
                if isinstance(raw_cat, str) and raw_cat:
                    catalog_path = Path(raw_cat).expanduser()
            except (OSError, tomllib.TOMLDecodeError):
                pass

        q = query.strip().lower()
        matched: list[dict[str, Any]] = []
        if catalog_path and catalog_path.is_file():
            try:
                cat = json.loads(catalog_path.read_text(encoding="utf-8"))
                raw_models = cat.get("models", cat) if isinstance(cat, dict) else cat
                if isinstance(raw_models, list):
                    for m in raw_models:
                        if not isinstance(m, dict):
                            continue
                        slug = str(m.get("slug") or m.get("id") or "")
                        display = str(m.get("display_name") or "")
                        if not slug:
                            continue
                        if q and q not in f"{slug} {display}".lower():
                            continue
                        efforts = [
                            e.get("effort") if isinstance(e, dict) else str(e)
                            for e in (m.get("supported_reasoning_levels") or [])
                            if (isinstance(e, dict) and e.get("effort")) or isinstance(e, str)
                        ]
                        matched.append(
                            {
                                "slug": slug,
                                "default_effort": m.get("default_reasoning_level"),
                                "efforts": efforts,
                                "context": m.get("context_window") or m.get("max_context_window"),
                            }
                        )
            except (OSError, json.JSONDecodeError):
                pass

        capped_limit = max(1, min(limit, 100))
        return {
            "configured": configured,
            "valid_reasoning_efforts": list(VALID_REASONING_EFFORTS),
            "valid_sandbox_modes": list(VALID_SANDBOX_MODES),
            "total_matched": len(matched),
            "showing": min(len(matched), capped_limit),
            "models": matched[:capped_limit],
        }

    def _validate_common(
        self,
        *,
        cwd: str,
        reasoning_effort: str | None,
        sandbox: str,
        idle_timeout_sec: int,
        output_schema: str | None = None,
    ) -> Path:
        cwd_path = Path(cwd).expanduser().resolve()
        if not cwd_path.is_dir():
            raise ValueError(f"cwd does not exist or is not a directory: {cwd}")
        if reasoning_effort is not None and reasoning_effort not in VALID_REASONING_EFFORTS:
            raise ValueError(
                f"Invalid reasoning_effort '{reasoning_effort}'. Valid: {', '.join(VALID_REASONING_EFFORTS)}"
            )
        if sandbox not in VALID_SANDBOX_MODES:
            raise ValueError(
                f"Invalid sandbox '{sandbox}'. Valid: {', '.join(VALID_SANDBOX_MODES)}"
            )
        if idle_timeout_sec < 0:
            raise ValueError("idle_timeout_sec must be >= 0 (0 disables idle kill).")
        if output_schema is not None and not Path(output_schema).expanduser().is_file():
            raise ValueError(f"output_schema file does not exist: {output_schema}")
        return cwd_path

    async def start(
        self,
        *,
        prompt: str,
        cwd: str,
        model: str | None = None,
        reasoning_effort: str | None = None,
        sandbox: str = "workspace-write",
        profile: str | None = None,
        worktree: bool = False,
        add_dirs: list[str] | None = None,
        output_schema: str | None = None,
        skip_git_repo_check: bool = True,
        idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        """Spawn a non-blocking `codex exec --json` job and return its handle immediately."""
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty.")
        cwd_path = self._validate_common(
            cwd=cwd,
            reasoning_effort=reasoning_effort,
            sandbox=sandbox,
            idle_timeout_sec=idle_timeout_sec,
            output_schema=output_schema,
        )

        codex_bin = self._codex_bin()
        job_id = f"codex-{uuid.uuid4().hex[:10]}"
        job_dir = self.state_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        last_msg_path = job_dir / "last_message.txt"

        argv = [
            codex_bin,
            "exec",
            "--json",
            "-o",
            str(last_msg_path),
            "-C",
            str(cwd_path),
            "-s",
            sandbox,
            "-c",
            'approval_policy="never"',
        ]
        if skip_git_repo_check:
            argv.append("--skip-git-repo-check")
        if model:
            argv.extend(["-m", model])
        if reasoning_effort:
            argv.extend(["-c", f'model_reasoning_effort="{reasoning_effort}"'])
        if profile:
            argv.extend(["-p", profile])
        if worktree:
            argv.append("--worktree")
        if add_dirs:
            for d in add_dirs:
                argv.extend(["--add-dir", d])
        if output_schema:
            argv.extend(["--output-schema", str(Path(output_schema).expanduser().resolve())])
        argv.append("-")

        return await self._launch_job(
            codex_bin=codex_bin,
            argv=argv,
            prompt=prompt,
            job_id=job_id,
            job_dir=job_dir,
            cwd=str(cwd_path),
            kind="exec",
            model=model,
            effort=reasoning_effort,
            sandbox=sandbox,
            profile=profile,
            idle_timeout_sec=idle_timeout_sec,
        )

    async def review(
        self,
        *,
        cwd: str,
        uncommitted: bool = False,
        base: str | None = None,
        commit: str | None = None,
        prompt: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        profile: str | None = None,
        idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        """Run a non-blocking read-only `codex exec review` job."""
        cwd_path = self._validate_common(
            cwd=cwd,
            reasoning_effort=reasoning_effort,
            sandbox="read-only",
            idle_timeout_sec=idle_timeout_sec,
        )
        targets = int(bool(uncommitted)) + int(bool(base)) + int(bool(commit))
        if targets > 1:
            raise ValueError("Specify at most one of uncommitted, base, or commit.")
        if targets == 0 and not (prompt and prompt.strip()):
            uncommitted = True

        codex_bin = self._codex_bin()
        job_id = f"codex-{uuid.uuid4().hex[:10]}"
        job_dir = self.state_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        last_msg_path = job_dir / "last_message.txt"

        argv = [
            codex_bin,
            "exec",
            "--json",
            "-o",
            str(last_msg_path),
            "-s",
            "read-only",
            "-c",
            'approval_policy="never"',
        ]
        if model:
            argv.extend(["-m", model])
        if reasoning_effort:
            argv.extend(["-c", f'model_reasoning_effort="{reasoning_effort}"'])
        if profile:
            argv.extend(["-p", profile])

        argv.append("review")
        if uncommitted:
            argv.append("--uncommitted")
        elif base:
            argv.extend(["--base", base])
        elif commit:
            argv.extend(["--commit", commit])

        has_prompt = bool(prompt and prompt.strip())
        if has_prompt:
            argv.append("-")

        return await self._launch_job(
            codex_bin=codex_bin,
            argv=argv,
            prompt=prompt if has_prompt else None,
            job_id=job_id,
            job_dir=job_dir,
            cwd=str(cwd_path),
            kind="review",
            model=model,
            effort=reasoning_effort,
            sandbox="read-only",
            profile=profile,
            idle_timeout_sec=idle_timeout_sec,
        )

    async def resume(
        self,
        *,
        job_id: str,
        prompt: str,
        model: str | None = None,
        reasoning_effort: str | None = None,
        idle_timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        """Continue a prior Codex thread (`codex exec resume <thread_id>`) with a follow-up prompt."""
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty for codex_resume.")
        prior = self._load_job_meta(job_id)
        if prior is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if job_id in self._jobs and self._jobs[job_id].state == "running":
            raise ValueError(f"Job '{job_id}' is still running; wait or cancel before resuming.")

        thread_id = prior.get("thread_id") or prior.get("telemetry", {}).get("thread_id")
        if not thread_id:
            raise ValueError(f"Job '{job_id}' has no recorded Codex thread_id to resume.")

        eff_cwd = str(prior["cwd"])
        eff_model = model if model is not None else prior.get("requested_model")
        eff_effort = reasoning_effort if reasoning_effort is not None else prior.get("requested_effort")
        eff_sandbox = str(prior.get("sandbox") or "workspace-write")
        eff_profile = prior.get("profile")
        eff_idle = (
            idle_timeout_sec
            if idle_timeout_sec is not None
            else int(prior.get("idle_timeout_sec", DEFAULT_IDLE_TIMEOUT_SEC))
        )
        cwd_path = self._validate_common(
            cwd=eff_cwd,
            reasoning_effort=eff_effort,
            sandbox=eff_sandbox,
            idle_timeout_sec=eff_idle,
        )

        codex_bin = self._codex_bin()
        new_job_id = f"codex-{uuid.uuid4().hex[:10]}"
        new_job_dir = self.state_dir / new_job_id
        new_job_dir.mkdir(parents=True, exist_ok=True)
        last_msg_path = new_job_dir / "last_message.txt"

        argv = [
            codex_bin,
            "exec",
            "resume",
            "--json",
            "-o",
            str(last_msg_path),
            "--skip-git-repo-check",
            "-c",
            'approval_policy="never"',
            "-c",
            f'sandbox_mode="{eff_sandbox}"',
        ]
        if eff_model:
            argv.extend(["-m", eff_model])
        if eff_effort:
            argv.extend(["-c", f'model_reasoning_effort="{eff_effort}"'])
        argv.extend([str(thread_id), "-"])

        return await self._launch_job(
            codex_bin=codex_bin,
            argv=argv,
            prompt=prompt,
            job_id=new_job_id,
            job_dir=new_job_dir,
            cwd=str(cwd_path),
            kind="resume",
            model=eff_model,
            effort=eff_effort,
            sandbox=eff_sandbox,
            profile=eff_profile,
            idle_timeout_sec=eff_idle,
            parent_job_id=job_id,
            thread_id=str(thread_id),
        )

    async def _launch_job(
        self,
        *,
        codex_bin: str,
        argv: list[str],
        prompt: str | None,
        job_id: str,
        job_dir: Path,
        cwd: str,
        kind: str,
        model: str | None,
        effort: str | None,
        sandbox: str,
        profile: str | None,
        idle_timeout_sec: int,
        parent_job_id: str | None = None,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdin=asyncio.subprocess.PIPE if prompt is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self._child_env(codex_bin),
            start_new_session=True,
            limit=DEFAULT_STREAM_LIMIT,
        )

        if prompt is not None and proc.stdin is not None:
            try:
                proc.stdin.write(prompt.encode("utf-8"))
                await proc.stdin.drain()
            except BrokenPipeError:
                pass
            finally:
                proc.stdin.close()

        now = time.time()
        job = CodexJob(
            job_id=job_id,
            parent_job_id=parent_job_id,
            thread_id=thread_id,
            job_dir=job_dir,
            cwd=cwd,
            kind=kind,
            requested_model=model,
            requested_effort=effort,
            sandbox=sandbox,
            profile=profile,
            idle_timeout_sec=idle_timeout_sec,
            pid=proc.pid,
            started_at=now,
            last_activity_at=now,
            proc=proc,
        )
        if thread_id:
            job.telemetry.thread_id = thread_id
        self._jobs[job_id] = job
        job.persist(force=True)
        job.supervisor_task = asyncio.create_task(self._supervise_job(job))

        return {
            "job_id": job.job_id,
            "parent_job_id": job.parent_job_id,
            "thread_id": job.thread_id,
            "kind": job.kind,
            "state": job.state,
            "pid": job.pid,
            "cwd": job.cwd,
            "model": job.requested_model or "(codex default)",
            "reasoning_effort": job.requested_effort or "(codex default)",
            "sandbox": job.sandbox,
            "idle_timeout_sec": job.idle_timeout_sec,
            "next_step": f"Call codex_wait(job_id='{job.job_id}') to wait for completion without polling.",
        }

    async def _notify_progress(self, job: CodexJob, message: str) -> None:
        job.progress_seq += 1
        seq = job.progress_seq
        for cb in list(job.progress_callbacks):
            try:
                await cb(seq, message)
            except Exception:
                pass

    async def _supervise_job(self, job: CodexJob) -> None:
        proc = job.proc
        assert proc is not None and proc.stdout is not None and proc.stderr is not None

        async def read_stdout() -> None:
            with job.events_path.open("ab") as raw_f:
                while True:
                    line = await read_line_safe(proc.stdout)
                    if not line:
                        break
                    now = time.time()
                    job.last_activity_at = now
                    raw_f.write(line)
                    raw_f.flush()

                    text = line.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    try:
                        ev = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue

                    milestone = job.telemetry.apply_event(ev, now=now, started_at=job.started_at)
                    if job.telemetry.thread_id and not job.thread_id:
                        job.thread_id = job.telemetry.thread_id
                    if milestone:
                        job.persist(force=False)
                        await self._notify_progress(job, milestone)

        async def read_stderr() -> None:
            with job.stderr_path.open("ab") as err_f:
                while True:
                    line = await read_line_safe(proc.stderr)
                    if not line:
                        break
                    job.last_activity_at = time.time()
                    err_f.write(line)
                    err_f.flush()
                    decoded = line.decode("utf-8", errors="replace").strip()
                    if decoded:
                        job.stderr_tail.append(decoded[:300])

        async def idle_watchdog() -> None:
            while proc.returncode is None and job.state == "running":
                await asyncio.sleep(self.watchdog_interval_sec)
                if proc.returncode is not None or job.state != "running":
                    break
                if job.idle_timeout_sec <= 0:
                    continue
                idle_sec = time.time() - job.last_activity_at
                if idle_sec >= job.idle_timeout_sec:
                    job.state = "stalled"
                    hint = (
                        f" Call codex_resume(job_id='{job.job_id}', prompt='Continue') to resume."
                        if job.thread_id
                        else ""
                    )
                    job.error = (
                        f"No activity for {idle_sec:.0f}s (idle_timeout_sec={job.idle_timeout_sec}).{hint}"
                    )
                    job.persist(force=True)
                    await self._notify_progress(job, f"stalled after {idle_sec:.0f}s idle")
                    await terminate_process_group(proc, grace_sec=self.cancel_grace_sec)
                    return

        stdout_task = asyncio.create_task(read_stdout())
        stderr_task = asyncio.create_task(read_stderr())
        watchdog_task = asyncio.create_task(idle_watchdog())

        try:
            exit_code = await proc.wait()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        finally:
            watchdog_task.cancel()
            await asyncio.gather(watchdog_task, return_exceptions=True)

        job.exit_code = exit_code
        job.finished_at = time.time()

        final_text = ""
        if job.last_message_path.is_file():
            try:
                final_text = job.last_message_path.read_text(encoding="utf-8").strip()
            except OSError:
                pass
        if not final_text:
            final_text = job.telemetry.final_text
        if final_text:
            job.telemetry.final_text = final_text
            job.final_text_path.write_text(final_text, encoding="utf-8")

        if job.state == "running":
            if exit_code == 0 and job.telemetry.phase != "failed":
                job.state = "done"
            else:
                job.state = "failed"
                reason = job.telemetry.error_message or " | ".join(list(job.stderr_tail)[-3:])
                job.error = f"codex exited with code {exit_code}" + (f": {reason}" if reason else "")

        job.persist(force=True)
        job.done_event.set()

    def _load_job_meta(self, job_id: str) -> dict[str, Any] | None:
        if job_id in self._jobs:
            return self._jobs[job_id].to_meta()
        meta_path = self.state_dir / job_id / "meta.json"
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if meta.get("state") == "running" and not is_pid_alive(meta.get("pid")):
            meta["state"] = "failed"
            meta["finished_at"] = meta.get("finished_at") or time.time()
            meta["error"] = (
                meta.get("error")
                or "Process is no longer alive (server may have restarted). Use codex_resume if thread_id exists."
            )
            meta["idle_sec"] = 0.0
            try:
                atomic_write_json(meta_path, meta)
            except OSError:
                pass
        return meta

    def _format_terminal_result(self, meta: dict[str, Any], final_text: str) -> dict[str, Any]:
        truncated = False
        inline_text = final_text
        if len(final_text) > FINAL_TEXT_INLINE_LIMIT:
            inline_text = final_text[:FINAL_TEXT_INLINE_LIMIT] + "\n...[truncated; see final_text_path]"
            truncated = True

        tel = meta.get("telemetry", {})
        result: dict[str, Any] = {
            "job_id": meta["job_id"],
            "thread_id": meta.get("thread_id") or tel.get("thread_id"),
            "kind": meta.get("kind"),
            "state": meta["state"],
            "exit_code": meta.get("exit_code"),
            "model": meta.get("requested_model"),
            "reasoning_effort": meta.get("requested_effort"),
            "sandbox": meta.get("sandbox"),
            "elapsed_sec": meta.get("elapsed_sec"),
            "turns": tel.get("turns", 0),
            "tool_calls_count": tel.get("tool_calls_count", 0),
            "touched_files": tel.get("touched_files", []),
            "usage": tel.get("usage", {}),
            "final_text": inline_text,
        }
        if truncated:
            result["final_text_truncated"] = True
            result["final_text_path"] = meta.get("final_text_path")
        if meta.get("error"):
            result["error"] = meta["error"]
            result["stderr_tail"] = meta.get("stderr_tail", [])
            result["events_path"] = meta.get("events_path")
        return result

    async def wait(
        self,
        job_id: str,
        *,
        idle_timeout_sec: int | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Event-driven wait until the job reaches a terminal state."""
        job = self._jobs.get(job_id)
        if job is not None:
            if idle_timeout_sec is not None:
                if idle_timeout_sec < 0:
                    raise ValueError("idle_timeout_sec must be >= 0.")
                job.idle_timeout_sec = idle_timeout_sec
            if progress_cb is not None and not job.done_event.is_set():
                job.progress_callbacks.append(progress_cb)
            try:
                await job.done_event.wait()
            finally:
                if progress_cb is not None and progress_cb in job.progress_callbacks:
                    job.progress_callbacks.remove(progress_cb)
            return self._format_terminal_result(job.to_meta(), job.telemetry.final_text)

        meta = self._load_job_meta(job_id)
        if meta is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        final_path = Path(meta["final_text_path"])
        final_text = final_path.read_text(encoding="utf-8") if final_path.is_file() else ""
        return self._format_terminal_result(meta, final_text)

    def status(self, job_id: str | None = None) -> dict[str, Any]:
        """Return live telemetry for one job or a compact summary list of recent jobs."""
        if job_id is not None:
            meta = self._load_job_meta(job_id)
            if meta is None:
                raise ValueError(f"Unknown job_id: {job_id}")
            tel = meta.get("telemetry", {})
            return {
                "job_id": meta["job_id"],
                "thread_id": meta.get("thread_id") or tel.get("thread_id"),
                "kind": meta.get("kind"),
                "state": meta["state"],
                "cwd": meta.get("cwd"),
                "model": meta.get("requested_model"),
                "reasoning_effort": meta.get("requested_effort"),
                "sandbox": meta.get("sandbox"),
                "elapsed_sec": meta.get("elapsed_sec"),
                "idle_sec": meta.get("idle_sec"),
                "idle_timeout_sec": meta.get("idle_timeout_sec"),
                "phase": tel.get("phase"),
                "turns": tel.get("turns", 0),
                "tool_calls_count": tel.get("tool_calls_count", 0),
                "active_tools": tel.get("active_tools", []),
                "touched_files": tel.get("touched_files", []),
                "recent_events": tel.get("recent_events", []),
                "usage": tel.get("usage", {}),
                "last_text_preview": tel.get("last_text_preview", ""),
                "error": meta.get("error"),
            }

        summaries: list[dict[str, Any]] = []
        seen: set[str] = set()
        for jid, job in self._jobs.items():
            seen.add(jid)
            m = job.to_meta()
            tel = m["telemetry"]
            summaries.append(
                {
                    "job_id": jid,
                    "kind": m["kind"],
                    "state": m["state"],
                    "phase": tel["phase"],
                    "model": m["requested_model"],
                    "elapsed_sec": m["elapsed_sec"],
                    "idle_sec": m["idle_sec"],
                    "turns": tel["turns"],
                    "tool_calls": tel["tool_calls_count"],
                    "started_at": m["started_at"],
                }
            )
        if self.state_dir.is_dir():
            for child in self.state_dir.iterdir():
                if not child.is_dir() or child.name in seen:
                    continue
                m = self._load_job_meta(child.name)
                if not m:
                    continue
                tel = m.get("telemetry", {})
                summaries.append(
                    {
                        "job_id": m["job_id"],
                        "kind": m.get("kind"),
                        "state": m["state"],
                        "phase": tel.get("phase"),
                        "model": m.get("requested_model"),
                        "elapsed_sec": m.get("elapsed_sec"),
                        "idle_sec": m.get("idle_sec"),
                        "turns": tel.get("turns", 0),
                        "tool_calls": tel.get("tool_calls_count", 0),
                        "started_at": m.get("started_at", 0.0),
                    }
                )
        summaries.sort(key=lambda x: x.get("started_at", 0.0), reverse=True)
        for item in summaries:
            item.pop("started_at", None)
        return {"jobs": summaries[:20]}

    async def cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel a running job cleanly while preserving its thread_id for optional resume."""
        job = self._jobs.get(job_id)
        if job is None:
            meta = self._load_job_meta(job_id)
            if meta is None:
                raise ValueError(f"Unknown job_id: {job_id}")
            return {
                "job_id": job_id,
                "state": meta["state"],
                "message": "Job is not running in this server instance.",
            }

        if job.state in TERMINAL_STATES:
            return {
                "job_id": job_id,
                "state": job.state,
                "message": f"Job already finished with state '{job.state}'.",
            }

        job.state = "cancelled"
        job.error = "Cancelled by caller. Thread preserved if thread_id was recorded."
        job.persist(force=True)
        if job.proc is not None:
            await terminate_process_group(job.proc, grace_sec=self.cancel_grace_sec)
        await job.done_event.wait()
        return {
            "job_id": job.job_id,
            "thread_id": job.thread_id,
            "state": job.state,
            "elapsed_sec": round(max(0.0, (job.finished_at or time.time()) - job.started_at), 1),
        }

    async def shutdown(self) -> None:
        """Terminate any still-running child process groups when the MCP server exits."""
        running = [j for j in self._jobs.values() if j.state == "running" and j.proc is not None]
        if not running:
            return
        for job in running:
            job.state = "cancelled"
            job.error = "MCP server shut down while job was running."
            job.persist(force=True)
        await asyncio.gather(
            *(terminate_process_group(j.proc, grace_sec=self.cancel_grace_sec) for j in running if j.proc),
            return_exceptions=True,
        )
        await asyncio.gather(*(j.done_event.wait() for j in running), return_exceptions=True)
