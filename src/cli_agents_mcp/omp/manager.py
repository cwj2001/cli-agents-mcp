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
    MAX_CACHED_TERMINAL_JOBS,
    PROGRESS_CALLBACK_TIMEOUT_SEC,
    STDERR_MAX_LINE_BYTES,
    STDERR_TAIL_LIMIT,
    TERMINAL_STATES,
    ProgressCallback,
    atomic_write_json,
    build_child_env,
    drain_readers_after_exit,
    ensure_private_dir,
    is_pid_alive,
    iter_stream_lines,
    resolve_binary,
    resolve_job_dir,
    terminate_pgid,
)
from .events import OmpTelemetry, extract_final_text, extract_text_from_content

VALID_THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max", "auto")
READ_ONLY_TOOLS = "read,grep,glob"


def _recover_text_from_omp_events(events_path: Path) -> str:
    """Best-effort recovery of final assistant text from events.jsonl after a crash."""
    if not events_path.is_file():
        return ""
    last_text = ""
    try:
        with events_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                ev_type = ev.get("type")
                if ev_type == "agent_end":
                    txt = extract_final_text(ev.get("messages"))
                    if txt:
                        last_text = txt
                elif ev_type == "message_end":
                    msg = ev.get("message")
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        txt = extract_text_from_content(msg.get("content"))
                        if txt:
                            last_text = txt
    except OSError:
        return ""
    return last_text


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
    profile: str | None
    idle_timeout_sec: int
    parent_job_id: str | None = None
    owner_pid: int = field(default_factory=os.getpid)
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
    terminate_task: asyncio.Task[None] | None = field(default=None, repr=False)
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
            "owner_pid": self.owner_pid,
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


class OmpJobManager:
    """Manages async omp subprocesses, live telemetry, idle watchdogs, and persistence."""

    def __init__(
        self,
        state_dir: Path | str | None = None,
        omp_bin: str | None = None,
        watchdog_interval_sec: float = 2.0,
        cancel_grace_sec: float = 5.0,
        reader_eof_grace_sec: float = 2.0,
    ) -> None:
        default_dir = Path(
            os.environ.get(
                "OMP_MCP_STATE_DIR",
                Path.home() / ".cache" / "cli-agents-mcp" / "omp",
            )
        )
        self.state_dir = (Path(state_dir) if state_dir is not None else default_dir).expanduser().resolve()
        ensure_private_dir(self.state_dir)
        self._explicit_omp_bin = omp_bin
        self.watchdog_interval_sec = watchdog_interval_sec
        self.cancel_grace_sec = cancel_grace_sec
        self.reader_eof_grace_sec = reader_eof_grace_sec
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

    def _evict_old_terminal_jobs(self) -> None:
        terminal = [
            j
            for j in self._jobs.values()
            if j.state in TERMINAL_STATES
            and j.done_event.is_set()
            and (j.supervisor_task is None or j.supervisor_task.done())
            and (j.terminate_task is None or j.terminate_task.done())
        ]
        if len(terminal) <= MAX_CACHED_TERMINAL_JOBS:
            return
        terminal.sort(key=lambda j: j.finished_at or j.started_at)
        for old in terminal[: len(terminal) - MAX_CACHED_TERMINAL_JOBS]:
            self._jobs.pop(old.job_id, None)

    async def list_models(
        self,
        query: str = "",
        provider: str = "",
        limit: int = 30,
    ) -> dict[str, Any]:
        """Return compact available omp models, supported thinking levels, and configured roles."""
        omp_bin = self._omp_bin()
        env = self._child_env(omp_bin)

        spawned: list[asyncio.subprocess.Process] = []
        try:
            models_proc = await asyncio.create_subprocess_exec(
                omp_bin,
                "models",
                "--json",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
            spawned.append(models_proc)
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
                start_new_session=True,
            )
            spawned.append(cfg_proc)
            (m_out, m_err), (c_out, _) = await asyncio.gather(
                models_proc.communicate(),
                cfg_proc.communicate(),
            )
        except BaseException:
            for p in spawned:
                if p.returncode is None:
                    await terminate_pgid(p.pid, proc=p, grace_sec=1.0)
            raise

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
        cwd_path: Path,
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
            "--cwd",
            str(cwd_path),
            "--session-dir",
            str(session_dir),
        ]
        if cwd_path == Path.home().resolve():
            argv.append("--allow-home")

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
            argv.extend(["--no-tools", "--tools", READ_ONLY_TOOLS])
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
        job_dir = ensure_private_dir(resolve_job_dir(self.state_dir, job_id, "omp"))
        session_dir = ensure_private_dir(job_dir / "session")

        argv = self._build_omp_argv(
            omp_bin=omp_bin,
            cwd_path=cwd_path,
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
            profile=profile,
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
        if prior.get("state") == "running":
            raise ValueError(f"Job '{job_id}' is still running; wait or cancel before resuming.")

        session_id = str(prior["session_id"])
        for active in self._jobs.values():
            if active.state == "running" and session_id in {active.session_id, active.telemetry.session_id}:
                raise ValueError(
                    f"Session '{session_id}' already has a running job ('{active.job_id}'); wait or cancel it first."
                )

        session_dir = Path(prior["session_dir"]).resolve()
        if not session_dir.is_dir():
            raise ValueError(f"Session directory no longer exists: {session_dir}")

        eff_cwd = str(prior["cwd"])
        eff_model = model if model is not None else prior.get("requested_model")
        eff_thinking = thinking if thinking is not None else prior.get("requested_thinking")
        eff_preset = prior.get("preset")
        eff_read_only = bool(prior.get("read_only", False))
        eff_tools = prior.get("tools")
        eff_service_tier = prior.get("service_tier")
        eff_profile = prior.get("profile")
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
        new_job_dir = ensure_private_dir(resolve_job_dir(self.state_dir, new_job_id, "omp"))

        argv = self._build_omp_argv(
            omp_bin=omp_bin,
            cwd_path=cwd_path,
            session_dir=session_dir,
            session_id=session_id,
            model=eff_model,
            thinking=eff_thinking,
            preset=eff_preset,
            read_only=eff_read_only,
            tools=eff_tools,
            service_tier=eff_service_tier,
            max_cost_usd=eff_max_cost,
            profile=eff_profile,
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
            profile=eff_profile,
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
        profile: str | None,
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

        try:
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
                profile=profile,
                idle_timeout_sec=idle_timeout_sec,
                pid=proc.pid,
                started_at=now,
                last_activity_at=now,
                proc=proc,
            )
            job.telemetry.session_id = session_id
            self._jobs[job_id] = job
            job.persist(force=True)
            job.supervisor_task = asyncio.create_task(self._supervise_job(job, prompt=prompt))
        except BaseException:
            self._jobs.pop(job_id, None)
            await terminate_pgid(proc.pid, proc=proc, grace_sec=1.0)
            raise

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

    def _ensure_terminate_task(self, job: OmpJob) -> asyncio.Task[None]:
        if job.terminate_task is None or job.terminate_task.done():
            pgid = job.pid or 0
            job.terminate_task = asyncio.create_task(
                terminate_pgid(pgid, proc=job.proc, grace_sec=self.cancel_grace_sec)
            )
        return job.terminate_task

    async def _notify_progress(self, job: OmpJob, message: str) -> None:
        job.progress_seq += 1
        seq = job.progress_seq
        for cb in list(job.progress_callbacks):
            try:
                await asyncio.wait_for(cb(seq, message), timeout=PROGRESS_CALLBACK_TIMEOUT_SEC)
            except Exception:
                pass

    async def _supervise_job(self, job: OmpJob, *, prompt: str | None) -> None:
        proc = job.proc
        assert proc is not None and proc.stdout is not None and proc.stderr is not None
        pgid = proc.pid

        def touch_activity() -> None:
            job.last_activity_at = time.time()

        async def feed_stdin() -> None:
            if prompt is None or proc.stdin is None:
                return
            try:
                proc.stdin.write(prompt.encode("utf-8"))
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

        async def read_stdout() -> None:
            try:
                raw_f = job.events_path.open("ab")
            except OSError:
                raw_f = None
            try:
                async for line in iter_stream_lines(
                    proc.stdout,
                    raw_file=raw_f,
                    on_activity=touch_activity,
                    max_line_bytes=DEFAULT_STREAM_LIMIT,
                    split_cr=False,
                ):
                    text = line.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    try:
                        ev = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue

                    milestone = job.telemetry.apply_event(
                        ev, now=time.time(), started_at=job.started_at
                    )
                    if milestone:
                        try:
                            job.persist(force=False)
                        except OSError:
                            pass
                        await self._notify_progress(job, milestone)
            finally:
                if raw_f is not None:
                    raw_f.close()

        async def read_stderr() -> None:
            try:
                err_f = job.stderr_path.open("ab")
            except OSError:
                err_f = None
            try:
                async for line in iter_stream_lines(
                    proc.stderr,
                    raw_file=err_f,
                    on_activity=touch_activity,
                    max_line_bytes=STDERR_MAX_LINE_BYTES,
                    split_cr=True,
                ):
                    decoded = line.decode("utf-8", errors="replace").strip()
                    if decoded:
                        job.stderr_tail.append(decoded[:300])
            finally:
                if err_f is not None:
                    err_f.close()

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
                    try:
                        job.persist(force=True)
                    except OSError:
                        pass
                    term_task = self._ensure_terminate_task(job)
                    await asyncio.shield(term_task)
                    await self._notify_progress(job, f"stalled after {idle_sec:.0f}s idle")
                    return

        stdin_task = asyncio.create_task(feed_stdin())
        stdout_task = asyncio.create_task(read_stdout())
        stderr_task = asyncio.create_task(read_stderr())
        watchdog_task = asyncio.create_task(idle_watchdog())

        try:
            try:
                exit_code = await proc.wait()
                await drain_readers_after_exit(
                    pgid,
                    [stdout_task, stderr_task],
                    eof_grace_sec=self.reader_eof_grace_sec,
                    kill_grace_sec=min(1.0, self.cancel_grace_sec),
                )
            finally:
                watchdog_task.cancel()
                stdin_task.cancel()
                await asyncio.gather(watchdog_task, stdin_task, return_exceptions=True)

            job.exit_code = exit_code
            job.finished_at = time.time()

            if job.telemetry.final_text:
                try:
                    job.final_text_path.write_text(job.telemetry.final_text, encoding="utf-8")
                except OSError as exc:
                    job.error = job.error or f"Warning: failed to write final.txt ({exc})"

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

            try:
                job.persist(force=True)
            except OSError as exc:
                job.error = (
                    f"{job.error}; failed to persist meta.json ({exc})"
                    if job.error
                    else f"Warning: failed to persist meta.json ({exc})"
                )
        except BaseException as exc:
            if job.state == "running":
                job.state = "failed"
                job.error = f"Supervisor aborted: {exc}"
                job.finished_at = time.time()
            raise
        finally:
            job.done_event.set()
            self._evict_old_terminal_jobs()

    def _load_job_meta(self, job_id: str) -> dict[str, Any] | None:
        job_dir = resolve_job_dir(self.state_dir, job_id, "omp")
        if job_id in self._jobs:
            return self._jobs[job_id].to_meta()
        meta_path = job_dir / "meta.json"
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if meta.get("state") == "running":
            child_alive = is_pid_alive(meta.get("pid"))
            owner_pid = meta.get("owner_pid")
            owner_alive = is_pid_alive(owner_pid) if owner_pid else False
            if not child_alive and not owner_alive:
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

    def _format_terminal_result(
        self, meta: dict[str, Any], final_text: str, final_text_path: Path
    ) -> dict[str, Any]:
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
            result["final_text_path"] = str(final_text_path)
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
        job_dir = resolve_job_dir(self.state_dir, job_id, "omp")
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
            return self._format_terminal_result(
                job.to_meta(), job.telemetry.final_text, job.final_text_path
            )

        meta = self._load_job_meta(job_id)
        if meta is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if meta.get("state") == "running":
            raise RuntimeError(
                f"Job '{job_id}' is still running under another server instance "
                f"(owner_pid={meta.get('owner_pid')}). Use omp_status(job_id='{job_id}') to inspect it."
            )
        final_path = job_dir / "final.txt"
        final_text = final_path.read_text(encoding="utf-8") if final_path.is_file() else ""
        if not final_text:
            final_text = _recover_text_from_omp_events(job_dir / "events.jsonl")
        return self._format_terminal_result(meta, final_text, final_path)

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
                try:
                    m = self._load_job_meta(child.name)
                except ValueError:
                    continue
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
        resolve_job_dir(self.state_dir, job_id, "omp")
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

        if job.done_event.is_set() and job.state in TERMINAL_STATES:
            return {
                "job_id": job_id,
                "state": job.state,
                "message": f"Job already finished with state '{job.state}'.",
            }

        if job.state == "running":
            job.state = "cancelled"
            job.error = "Cancelled by caller. Session preserved for omp_resume."
            try:
                job.persist(force=True)
            except OSError:
                pass

        term_task = self._ensure_terminate_task(job)
        await asyncio.shield(term_task)
        await job.done_event.wait()
        return {
            "job_id": job.job_id,
            "session_id": job.session_id,
            "state": job.state,
            "elapsed_sec": round(max(0.0, (job.finished_at or time.time()) - job.started_at), 1),
        }

    async def shutdown(self) -> None:
        """Terminate any still-running or terminating child process groups when the MCP server exits."""
        active = [
            j
            for j in self._jobs.values()
            if (j.supervisor_task is not None and not j.supervisor_task.done())
            or (j.terminate_task is not None and not j.terminate_task.done())
        ]
        if not active:
            return
        term_tasks: list[asyncio.Task[None]] = []
        for job in active:
            if job.state == "running":
                job.state = "cancelled"
                job.error = "MCP server shut down while job was running. Session preserved for omp_resume."
                try:
                    job.persist(force=True)
                except OSError:
                    pass
            term_tasks.append(self._ensure_terminate_task(job))

        await asyncio.gather(*term_tasks, return_exceptions=True)
        await asyncio.gather(
            *(j.supervisor_task for j in active if j.supervisor_task is not None),
            return_exceptions=True,
        )
