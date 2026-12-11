"""Async subprocess lifecycle, idle-liveness watchdog, and durable job state for omp."""

from __future__ import annotations

import asyncio
import json
import os
import time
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
from .events import OmpTelemetry

VALID_THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max", "auto")
READ_ONLY_TOOLS = "read,grep,glob"


@dataclass
class OmpJob:
    job_id: str
    session_id: str
    job_dir: Path
    session_dir: Path
    cwd: str
    requested_model: str | None
    requested_thinking: str | None
    preset: str | None
    read_only: bool
    tools: str | None
    service_tier: str | None
    max_cost_usd: float | None
    idle_timeout_sec: int
    parent_job_id: str | None = None
    state: str = "running"
    pid: int | None = None
    exit_code: int | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    last_activity_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    telemetry: OmpTelemetry = field(default_factory=OmpTelemetry)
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
    def final_text_path(self) -> Path:
        return self.job_dir / "final.txt"

    def to_meta(self, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else now
        end_ts = self.finished_at if self.finished_at is not None else ts
        snap = self.telemetry.snapshot(ts)
        return {
            "job_id": self.job_id,
            "parent_job_id": self.parent_job_id,
            "session_id": self.telemetry.session_id or self.session_id,
            "session_dir": str(self.session_dir),
            "state": self.state,
            "pid": self.pid,
            "cwd": self.cwd,
            "requested_model": self.requested_model,
            "requested_thinking": self.requested_thinking,
            "preset": self.preset,
            "read_only": self.read_only,
            "tools": self.tools,
            "service_tier": self.service_tier,
            "max_cost_usd": self.max_cost_usd,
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


class OmpJobManager:
    """Manages async omp subprocesses, live telemetry, idle watchdogs, and persistence."""

    def __init__(
        self,
        state_dir: Path | str | None = None,
        omp_bin: str | None = None,
        watchdog_interval_sec: float = 2.0,
        cancel_grace_sec: float = 5.0,
    ) -> None:
        default_dir = Path(
            os.environ.get(
                "OMP_MCP_STATE_DIR",
                Path.home() / ".cache" / "cli-agents-mcp" / "omp",
            )
        )
        self.state_dir = Path(state_dir) if state_dir is not None else default_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._explicit_omp_bin = omp_bin
        self.watchdog_interval_sec = watchdog_interval_sec
        self.cancel_grace_sec = cancel_grace_sec
        self._jobs: dict[str, OmpJob] = {}

    def _omp_bin(self) -> str:
        return resolve_binary(
            "omp",
            explicit=self._explicit_omp_bin,
            env_var="OMP_BIN",
            fallback_paths=(Path.home() / ".local" / "bin" / "omp",),
        )

    def _child_env(self, omp_bin: str) -> dict[str, str]:
        return build_child_env((str(Path(omp_bin).parent),))

    async def list_models(
        self,
        query: str = "",
        provider: str = "",
        limit: int = 30,
    ) -> dict[str, Any]:
        """Return compact available omp models, supported thinking levels, and configured roles."""
        omp_bin = self._omp_bin()
        env = self._child_env(omp_bin)

        models_proc = await asyncio.create_subprocess_exec(
            omp_bin,
            "models",
            "--json",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        cfg_proc = await asyncio.create_subprocess_exec(
            omp_bin,
            "config",
            "list",
            "--scope",
            "global",
            "--json",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        (m_out, m_err), (c_out, _) = await asyncio.gather(
            models_proc.communicate(),
            cfg_proc.communicate(),
        )
        if models_proc.returncode != 0:
            raise RuntimeError(
                f"omp models --json failed (exit {models_proc.returncode}): "
                f"{m_err.decode('utf-8', 'replace').strip()}"
            )

        raw_models = json.loads(m_out.decode("utf-8")).get("models", [])
        provider_counts: dict[str, int] = {}
        for m in raw_models:
            prov = str(m.get("provider") or "unknown")
            provider_counts[prov] = provider_counts.get(prov, 0) + 1

        q = query.strip().lower()
        p_filter = provider.strip().lower()
        matched: list[dict[str, Any]] = []
        for m in raw_models:
            prov = str(m.get("provider") or "")
            selector = str(m.get("selector") or "")
            mid = str(m.get("id") or "")
            name = str(m.get("name") or "")
            if p_filter and prov.lower() != p_filter:
                continue
            if q and q not in f"{selector} {mid} {name} {prov}".lower():
                continue
            matched.append(
                {
                    "selector": selector,
                    "thinking": m.get("thinking") or [],
                    "context": m.get("contextWindow"),
                    "max_out": m.get("maxTokens"),
                }
            )

        configured: dict[str, Any] = {}
        if cfg_proc.returncode == 0 and c_out:
            try:
                cfg_data = json.loads(c_out.decode("utf-8"))
                if isinstance(cfg_data, dict):
                    for key in ("modelRoles", "defaultThinkingLevel", "modelProviderOrder"):
                        entry = cfg_data.get(key)
                        if isinstance(entry, dict) and "value" in entry:
                            configured[key] = entry["value"]
            except json.JSONDecodeError:
                pass

        capped_limit = max(1, min(limit, 100))
        return {
            "configured": configured,
            "providers": provider_counts,
            "valid_thinking_levels": list(VALID_THINKING_LEVELS),
            "total_matched": len(matched),
            "showing": min(len(matched), capped_limit),
            "models": matched[:capped_limit],
        }

    def _validate_common(
        self,
        cwd: str,
        thinking: str | None,
        idle_timeout_sec: int,
        max_cost_usd: float | None,
        read_only: bool,
        tools: str | None,
    ) -> Path:
        cwd_path = Path(cwd).expanduser().resolve()
        if not cwd_path.is_dir():
            raise ValueError(f"cwd does not exist or is not a directory: {cwd}")
        if thinking is not None and thinking not in VALID_THINKING_LEVELS:
            raise ValueError(
                f"Invalid thinking level '{thinking}'. Valid: {', '.join(VALID_THINKING_LEVELS)}"
            )
        if idle_timeout_sec < 0:
            raise ValueError("idle_timeout_sec must be >= 0 (0 disables idle kill).")
        if max_cost_usd is not None and max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be > 0.")
        if read_only and tools:
            raise ValueError("Specify either read_only=True or explicit tools, not both.")
        return cwd_path

    def _build_omp_argv(
        self,
        *,
        omp_bin: str,
        session_dir: Path,
        session_id: str,
        model: str | None,
        thinking: str | None,
        preset: str | None,
        read_only: bool,
        tools: str | None,
        service_tier: str | None,
        max_cost_usd: float | None,
        profile: str | None,
        add_dirs: list[str] | None,
        resume_mode: str | None = None,
        restore_target: str | None = None,
    ) -> list[str]:
        argv = [
            omp_bin,
            "-p",
            "--mode=json",
            "--no-pty",
            "--no-title",
            "--wait-async",
            "--session-dir",
            str(session_dir),
        ]
        if resume_mode == "continue":
            argv.extend(["--resume", session_id])
        elif resume_mode == "restore":
            argv.extend(["--restore", restore_target or session_id])
        else:
            argv.extend(["--session-id", session_id])

        if model:
            argv.extend(["--model", model])
        if thinking:
            argv.extend(["--thinking", thinking])
        if preset:
            argv.extend(["--preset", preset])
        if service_tier:
            argv.extend(["--service-tier", service_tier])
        if read_only:
            argv.extend(["--tools", READ_ONLY_TOOLS])
        elif tools:
            argv.extend(["--tools", tools])
        if max_cost_usd is not None:
            argv.extend(["--max-cost", str(max_cost_usd)])
        if profile:
            argv.extend(["--profile", profile])
        if add_dirs:
            for d in add_dirs:
                argv.extend(["--add-dir", d])
        return argv

    async def start(
        self,
        *,
        prompt: str,
        cwd: str,
        model: str | None = None,
        thinking: str | None = None,
        preset: str | None = None,
        read_only: bool = False,
        tools: str | None = None,
        service_tier: str | None = None,
        max_cost_usd: float | None = None,
        idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
        profile: str | None = None,
        add_dirs: list[str] | None = None,
    ) -> dict[str, Any]:
        """Spawn a non-blocking omp job and return its handle immediately."""
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty.")
        cwd_path = self._validate_common(
            cwd=cwd,
            thinking=thinking,
            idle_timeout_sec=idle_timeout_sec,
            max_cost_usd=max_cost_usd,
            read_only=read_only,
            tools=tools,
        )

        omp_bin = self._omp_bin()
        job_id = f"omp-{uuid.uuid4().hex[:10]}"
        session_id = str(uuid.uuid4())
        job_dir = self.state_dir / job_id
        session_dir = job_dir / "session"
        session_dir.mkdir(parents=True, exist_ok=True)

        argv = self._build_omp_argv(
            omp_bin=omp_bin,
            session_dir=session_dir,
            session_id=session_id,
            model=model,
            thinking=thinking,
            preset=preset,
            read_only=read_only,
            tools=tools,
            service_tier=service_tier,
            max_cost_usd=max_cost_usd,
            profile=profile,
            add_dirs=add_dirs,
        )
        return await self._launch_job(
            omp_bin=omp_bin,
            argv=argv,
            prompt=prompt,
            job_id=job_id,
            session_id=session_id,
            job_dir=job_dir,
            session_dir=session_dir,
            cwd=str(cwd_path),
            model=model,
            thinking=thinking,
            preset=preset,
            read_only=read_only,
            tools=tools,
            service_tier=service_tier,
            max_cost_usd=max_cost_usd,
            idle_timeout_sec=idle_timeout_sec,
        )

    async def resume(
        self,
        *,
        job_id: str,
        prompt: str | None = None,
        mode: str = "continue",
        model: str | None = None,
        thinking: str | None = None,
        idle_timeout_sec: int | None = None,
        max_cost_usd: float | None = None,
    ) -> dict[str, Any]:
        """Continue (follow-up prompt) or restore (interrupted/stalled turn) a prior omp session."""
        if mode not in ("continue", "restore"):
            raise ValueError("mode must be 'continue' or 'restore'.")
        if mode == "continue" and (not prompt or not prompt.strip()):
            raise ValueError("mode='continue' requires a non-empty prompt.")

        prior = self._load_job_meta(job_id)
        if prior is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if job_id in self._jobs and self._jobs[job_id].state == "running":
            raise ValueError(f"Job '{job_id}' is still running; wait or cancel before resuming.")

        session_id = str(prior["session_id"])
        session_dir = Path(prior["session_dir"])
        if not session_dir.is_dir():
            raise ValueError(f"Session directory no longer exists: {session_dir}")

        eff_cwd = str(prior["cwd"])
        eff_model = model if model is not None else prior.get("requested_model")
        eff_thinking = thinking if thinking is not None else prior.get("requested_thinking")
        eff_preset = prior.get("preset")
        eff_read_only = bool(prior.get("read_only", False))
        eff_tools = prior.get("tools")
        eff_service_tier = prior.get("service_tier")
        eff_idle = (
            idle_timeout_sec
            if idle_timeout_sec is not None
            else int(prior.get("idle_timeout_sec", DEFAULT_IDLE_TIMEOUT_SEC))
        )
        eff_max_cost = max_cost_usd if max_cost_usd is not None else prior.get("max_cost_usd")

        cwd_path = self._validate_common(
            cwd=eff_cwd,
            thinking=eff_thinking,
            idle_timeout_sec=eff_idle,
            max_cost_usd=eff_max_cost,
            read_only=eff_read_only,
            tools=eff_tools,
        )

        restore_target: str | None = None
        if mode == "restore":
            matches = list(session_dir.glob(f"*{session_id}.jsonl"))
            if matches:
                newest = max(matches, key=lambda p: p.stat().st_mtime)
                restore_target = str(newest)
            else:
                restore_target = session_id

        omp_bin = self._omp_bin()
        new_job_id = f"omp-{uuid.uuid4().hex[:10]}"
        new_job_dir = self.state_dir / new_job_id
        new_job_dir.mkdir(parents=True, exist_ok=True)

        argv = self._build_omp_argv(
            omp_bin=omp_bin,
            session_dir=session_dir,
            session_id=session_id,
            model=eff_model,
            thinking=eff_thinking,
            preset=eff_preset,
            read_only=eff_read_only,
            tools=eff_tools,
            service_tier=eff_service_tier,
            max_cost_usd=eff_max_cost,
            profile=None,
            add_dirs=None,
            resume_mode=mode,
            restore_target=restore_target,
        )
        return await self._launch_job(
            omp_bin=omp_bin,
            argv=argv,
            prompt=prompt if (prompt and prompt.strip()) else None,
            job_id=new_job_id,
            session_id=session_id,
            job_dir=new_job_dir,
            session_dir=session_dir,
            cwd=str(cwd_path),
            model=eff_model,
            thinking=eff_thinking,
            preset=eff_preset,
            read_only=eff_read_only,
            tools=eff_tools,
            service_tier=eff_service_tier,
            max_cost_usd=eff_max_cost,
            idle_timeout_sec=eff_idle,
            parent_job_id=job_id,
        )

    async def _launch_job(
        self,
        *,
        omp_bin: str,
        argv: list[str],
        prompt: str | None,
        job_id: str,
        session_id: str,
        job_dir: Path,
        session_dir: Path,
        cwd: str,
        model: str | None,
        thinking: str | None,
        preset: str | None,
        read_only: bool,
        tools: str | None,
        service_tier: str | None,
        max_cost_usd: float | None,
        idle_timeout_sec: int,
        parent_job_id: str | None = None,
    ) -> dict[str, Any]:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdin=asyncio.subprocess.PIPE if prompt is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self._child_env(omp_bin),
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
        job = OmpJob(
            job_id=job_id,
            parent_job_id=parent_job_id,
            session_id=session_id,
            job_dir=job_dir,
            session_dir=session_dir,
            cwd=cwd,
            requested_model=model,
            requested_thinking=thinking,
            preset=preset,
            read_only=read_only,
            tools=tools,
            service_tier=service_tier,
            max_cost_usd=max_cost_usd,
            idle_timeout_sec=idle_timeout_sec,
            pid=proc.pid,
            started_at=now,
            last_activity_at=now,
            proc=proc,
        )
        job.telemetry.session_id = session_id
        self._jobs[job_id] = job
        job.persist(force=True)
        job.supervisor_task = asyncio.create_task(self._supervise_job(job))

        return {
            "job_id": job.job_id,
            "parent_job_id": job.parent_job_id,
            "session_id": job.session_id,
            "state": job.state,
            "pid": job.pid,
            "cwd": job.cwd,
            "model": job.requested_model or "(omp default)",
            "thinking": job.requested_thinking or "(omp default)",
            "read_only": job.read_only,
            "idle_timeout_sec": job.idle_timeout_sec,
            "next_step": f"Call omp_wait(job_id='{job.job_id}') to wait for completion without polling.",
        }

    async def _notify_progress(self, job: OmpJob, message: str) -> None:
        job.progress_seq += 1
        seq = job.progress_seq
        for cb in list(job.progress_callbacks):
            try:
                await cb(seq, message)
            except Exception:
                pass

    async def _supervise_job(self, job: OmpJob) -> None:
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
                    job.error = (
                        f"No activity for {idle_sec:.0f}s (idle_timeout_sec={job.idle_timeout_sec}). "
                        f"Session preserved; call omp_resume(job_id='{job.job_id}', mode='restore') to continue."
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

        if job.telemetry.final_text:
            job.final_text_path.write_text(job.telemetry.final_text, encoding="utf-8")

        if job.state == "running":
            if exit_code == 0 and (job.telemetry.is_terminal or bool(job.telemetry.final_text)):
                job.state = "done"
            elif exit_code == 3 and job.max_cost_usd is not None:
                job.state = "cost_limit"
                job.error = f"Stopped by omp --max-cost={job.max_cost_usd} USD (exit 3)."
            elif exit_code == 0:
                job.state = "done"
            else:
                job.state = "failed"
                tail = " | ".join(list(job.stderr_tail)[-3:])
                job.error = f"omp exited with code {exit_code}" + (f": {tail}" if tail else "")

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
                or "Process is no longer alive (server may have restarted). Use omp_resume(mode='restore')."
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
            "session_id": meta["session_id"],
            "state": meta["state"],
            "exit_code": meta.get("exit_code"),
            "model": tel.get("model") or meta.get("requested_model"),
            "provider": tel.get("provider"),
            "thinking": meta.get("requested_thinking"),
            "elapsed_sec": meta.get("elapsed_sec"),
            "turns": tel.get("turns", 0),
            "tool_calls_count": tel.get("tool_calls_count", 0),
            "touched_files": tel.get("touched_files", []),
            "usage": tel.get("usage", {}),
            "stop_reason": tel.get("stop_reason"),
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
                "session_id": meta["session_id"],
                "state": meta["state"],
                "cwd": meta.get("cwd"),
                "model": tel.get("model") or meta.get("requested_model"),
                "provider": tel.get("provider"),
                "thinking": meta.get("requested_thinking"),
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
                    "state": m["state"],
                    "phase": tel["phase"],
                    "model": tel["model"] or m["requested_model"],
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
                        "state": m["state"],
                        "phase": tel.get("phase"),
                        "model": tel.get("model") or m.get("requested_model"),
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
        """Cancel a running job cleanly while keeping its session on disk for optional resume."""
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
        job.error = "Cancelled by caller. Session preserved for omp_resume."
        job.persist(force=True)
        if job.proc is not None:
            await terminate_process_group(job.proc, grace_sec=self.cancel_grace_sec)
        await job.done_event.wait()
        return {
            "job_id": job.job_id,
            "session_id": job.session_id,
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
            job.error = "MCP server shut down while job was running. Session preserved for omp_resume."
            job.persist(force=True)
        await asyncio.gather(
            *(terminate_process_group(j.proc, grace_sec=self.cancel_grace_sec) for j in running if j.proc),
            return_exceptions=True,
        )
        await asyncio.gather(*(j.done_event.wait() for j in running), return_exceptions=True)
