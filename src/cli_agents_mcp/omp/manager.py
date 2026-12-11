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
from typing import IO, Any

from ..runtime import (
    DEFAULT_IDLE_TIMEOUT_SEC,
    DEFAULT_STREAM_LIMIT,
    FINAL_TEXT_INLINE_LIMIT,
    JOB_ENV_VAR,
    JOB_ID_RE,
    MAX_CACHED_TERMINAL_JOBS,
    MAX_REPLAY_MATCH_LINE_BYTES,
    PROGRESS_CALLBACK_TIMEOUT_SEC,
    PROGRESS_QUEUE_MAXSIZE,
    STATE_ENV_VAR,
    STDERR_MAX_LINE_BYTES,
    STDERR_TAIL_LIMIT,
    TERMINAL_STATES,
    CrossProcessReservation,
    ProgressCallback,
    atomic_write_artifact_json,
    atomic_write_artifact_text,
    binary_bin_dirs,
    build_child_env,
    create_private_subdir_at,
    drain_readers_after_exit,
    find_verified_group_pids,
    force_kill_pgid_sync,
    get_proc_start_time,
    is_group_live,
    is_pgid_alive,
    is_same_process,
    is_unverified_legacy_group_live,
    iter_matching_jsonl_file,
    iter_stream_lines,
    open_artifact_append,
    open_job_dir_fd,
    open_regular_read_fd,
    open_state_root_fd,
    read_artifact_text,
    resolve_binary,
    state_id_from_fd,
    supports_proc_self_fd,
    terminate_pgid,
    terminate_verified_orphan_group,
    validate_job_id,
    verify_artifact_path_matches_fd,
    wait_for_leader_exit,
)
from .events import OmpTelemetry, extract_final_text, extract_text_from_content

VALID_THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max", "auto")
READ_ONLY_TOOLS = "read,grep,glob"
DEFAULT_RESTORE_PROMPT = "Continue from where the previous turn was interrupted."
OMP_TEXT_NEEDLES = (b'"agent_end"', b'"message_end"')
ACTIVE_OR_ORPHAN_STATES = ("running", "orphaned", "orphaned_unverified")


def _recover_text_from_omp_events_open_file(fobj: IO[bytes]) -> tuple[str, bool]:
    """Recover final assistant text from an owned events.jsonl file in bounded memory.

    Returns (last_text, skipped_oversized_after_last_text).
    """
    last_text = ""
    skipped_oversized_after_last = False

    def on_oversized_match() -> None:
        nonlocal skipped_oversized_after_last
        skipped_oversized_after_last = True

    for ev in iter_matching_jsonl_file(
        fobj,
        OMP_TEXT_NEEDLES,
        max_line_bytes=MAX_REPLAY_MATCH_LINE_BYTES,
        on_oversized_match=on_oversized_match,
    ):
        ev_type = ev.get("type")
        if ev_type == "agent_end":
            txt = extract_final_text(ev.get("messages"))
            if txt:
                last_text = txt
                skipped_oversized_after_last = False
        elif ev_type == "message_end":
            msg = ev.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                txt = extract_text_from_content(msg.get("content"))
                if txt:
                    last_text = txt
                    skipped_oversized_after_last = False
    return last_text, skipped_oversized_after_last


async def _recover_text_from_omp_events_async(state_root: int | Path, job_id: str) -> tuple[str, bool]:
    with open_job_dir_fd(state_root, job_id, "omp") as dir_fd:
        ev_fd = open_regular_read_fd(dir_fd, "events.jsonl") if dir_fd is not None else None
    if ev_fd is None:
        return "", False
    try:
        fobj = os.fdopen(ev_fd, "rb")
    except BaseException:
        try:
            os.close(ev_fd)
        except OSError:
            pass
        raise
    # Ownership of ev_fd now belongs strictly to fobj; worker's `with fobj:` closes it exactly once.
    return await asyncio.to_thread(_recover_text_from_omp_events_open_file, fobj)


@dataclass
class OmpJob:
    job_id: str
    session_id: str
    state_root: int | Path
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
    add_dirs: list[str] | None
    idle_timeout_sec: int
    parent_job_id: str | None = None
    owner_pid: int = field(default_factory=os.getpid)
    owner_start_time: int | None = field(default_factory=lambda: get_proc_start_time(os.getpid()))
    state: str = "running"
    terminated: bool = False
    pid: int | None = None
    proc_start_time: int | None = None
    exit_code: int | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    last_activity_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    persisted_terminal: bool = False
    final_text_saved: bool = False
    spool_complete: bool = True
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
    def events_path(self) -> Path:
        return self.job_dir / "events.jsonl"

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
            "owner_start_time": self.owner_start_time,
            "session_id": self.telemetry.session_id or self.session_id,
            "session_dir": str(self.session_dir),
            "state": self.state,
            "terminated": self.terminated,
            "pid": self.pid,
            "proc_start_time": self.proc_start_time,
            "launch_provenance": "env",
            "cwd": self.cwd,
            "requested_model": self.requested_model,
            "requested_thinking": self.requested_thinking,
            "preset": self.preset,
            "read_only": self.read_only,
            "tools": self.tools,
            "service_tier": self.service_tier,
            "max_cost_usd": self.max_cost_usd,
            "profile": self.profile,
            "add_dirs": self.add_dirs,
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
        with open_job_dir_fd(self.state_root, self.job_id, "omp") as dir_fd:
            if dir_fd is None:
                raise OSError(f"Validated job directory unavailable: {self.job_dir}")
            atomic_write_artifact_json(dir_fd, "meta.json", self.to_meta(now))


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
        self._state_root_fd: int | None = open_state_root_fd(self.state_dir)
        self._state_id: str | None = state_id_from_fd(self._state_root_fd)
        self._explicit_omp_bin = omp_bin
        self.watchdog_interval_sec = watchdog_interval_sec
        self.cancel_grace_sec = cancel_grace_sec
        self.reader_eof_grace_sec = reader_eof_grace_sec
        self._jobs: dict[str, OmpJob] = {}
        try:
            self._reservations = CrossProcessReservation(self._state_root_fd)
        except BaseException:
            self._close_state_root_fd()
            raise
        self._orphan_cancel_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._unpersisted_orphan_meta: dict[str, dict[str, Any]] = {}

    def _close_state_root_fd(self) -> None:
        if self._state_root_fd is not None:
            try:
                os.close(self._state_root_fd)
            except OSError:
                pass
            self._state_root_fd = None

    def __del__(self) -> None:
        try:
            if hasattr(self, "_reservations"):
                self._reservations.close()
            self._close_state_root_fd()
        except Exception:
            pass

    def _root_ref(self) -> int | Path:
        return self._state_root_fd if self._state_root_fd is not None else self.state_dir

    def _iter_disk_job_ids(self) -> list[str]:
        try:
            entries = os.listdir(self._state_root_fd if self._state_root_fd is not None else self.state_dir)
        except OSError:
            return []
        return [name for name in entries if name.startswith("omp-") and JOB_ID_RE.match(name)]

    def _create_job_dirs(
        self, job_id: str, *, create_session: bool
    ) -> tuple[Path, Path, int | None]:
        validate_job_id(job_id, "omp")
        root_fd = self._state_root_fd
        owned_root = False
        if root_fd is None:
            root_fd = open_state_root_fd(self.state_dir)
            owned_root = True
        job_fd: int | None = None
        sess_fd: int | None = None
        try:
            job_fd = create_private_subdir_at(root_fd, job_id)
            if create_session:
                sess_fd = create_private_subdir_at(job_fd, "session")
            job_dir = self.state_dir / job_id
            ret_sess_fd = sess_fd
            sess_fd = None  # Ownership transferred to caller
            return job_dir, job_dir / "session", ret_sess_fd
        finally:
            if sess_fd is not None:
                try:
                    os.close(sess_fd)
                except OSError:
                    pass
            if job_fd is not None:
                try:
                    os.close(job_fd)
                except OSError:
                    pass
            if owned_root:
                try:
                    os.close(root_fd)
                except OSError:
                    pass

    def _open_pinned_session_dir_fd(self, raw_session_dir: str) -> tuple[Path, int]:
        """Validate session_dir layout and open its pinned O_DIRECTORY|O_NOFOLLOW fd via _state_root_fd."""
        raw_path = Path(raw_session_dir)
        if ".." in raw_path.parts:
            raise ValueError(f"Session directory escapes state_dir: {raw_session_dir}")
        norm_path = Path(os.path.abspath(str(raw_path)))
        try:
            rel_parts = norm_path.relative_to(self.state_dir).parts
        except ValueError as exc:
            raise ValueError(f"Session directory escapes state_dir: {raw_session_dir}") from exc
        if len(rel_parts) != 2 or rel_parts[1] != "session":
            raise ValueError(f"Invalid session directory layout: {raw_session_dir}")
        owner_job_id = validate_job_id(rel_parts[0], "omp")
        with open_job_dir_fd(self._root_ref(), owner_job_id, "omp") as parent_fd:
            if parent_fd is None:
                raise ValueError(f"Session directory no longer exists: {norm_path}")
            try:
                sfd = os.open(
                    "session",
                    os.O_RDONLY
                    | getattr(os, "O_DIRECTORY", 0)
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0),
                    dir_fd=parent_fd,
                )
            except OSError as exc:
                raise ValueError(f"Session directory unavailable or symlinked: {norm_path}") from exc
        if not supports_proc_self_fd():
            try:
                st_pinned = os.fstat(sfd)
                st_path = os.lstat(norm_path)
                if (st_pinned.st_dev, st_pinned.st_ino) != (st_path.st_dev, st_path.st_ino):
                    raise ValueError(f"Session directory no longer matches pinned state root: {norm_path}")
            except OSError as exc:
                os.close(sfd)
                raise ValueError(f"Session directory unavailable or symlinked: {norm_path}") from exc
            except BaseException:
                os.close(sfd)
                raise
        return norm_path, sfd

    def _find_active_job_for_session(self, session_id: str) -> tuple[str, str] | None:
        """Check in-memory and pinned disk jobs for any live or orphaned job sharing session_id."""
        for jid, job in self._jobs.items():
            sid = job.telemetry.session_id or job.session_id
            if sid == session_id and (
                job.state not in TERMINAL_STATES
                or not job.done_event.is_set()
                or (not job.terminated and is_group_live(job.pid or 0))
            ):
                eff_state = "orphaned" if (job.done_event.is_set() and not job.terminated) else job.state
                return jid, eff_state
        for jid in self._iter_disk_job_ids():
            if jid in self._jobs:
                continue
            meta = self._load_job_meta(jid)
            if meta is None:
                continue
            sid = str(meta.get("session_id") or meta.get("telemetry", {}).get("session_id") or "")
            if sid == session_id and meta.get("state") in ACTIVE_OR_ORPHAN_STATES:
                return jid, str(meta.get("state"))
        return None

    def _omp_bin(self) -> str:
        return resolve_binary(
            "omp",
            explicit=self._explicit_omp_bin,
            env_var="OMP_BIN",
            fallback_paths=(Path.home() / ".local" / "bin" / "omp",),
        )

    def _child_env(self, omp_bin: str, *, job_id: str | None = None) -> dict[str, str]:
        extra: dict[str, str] | None = None
        if job_id:
            extra = {JOB_ENV_VAR: job_id}
            if self._state_id:
                extra[STATE_ENV_VAR] = self._state_id
        return build_child_env(binary_bin_dirs(omp_bin), extra_env=extra)

    def _evict_old_terminal_jobs(self) -> None:
        terminal = [
            j
            for j in self._jobs.values()
            if j.persisted_terminal
            and j.terminated
            and (not j.telemetry.final_text or j.final_text_saved)
            and j.state in TERMINAL_STATES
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
            try:
                await asyncio.shield(
                    asyncio.gather(
                        *(terminate_pgid(p.pid, proc=p, grace_sec=1.0) for p in spawned),
                        return_exceptions=True,
                    )
                )
            finally:
                for p in spawned:
                    if p.returncode is None or is_pgid_alive(p.pid):
                        force_kill_pgid_sync(p.pid)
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
        session_dir: str | Path,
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
        is_resume: bool = False,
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

        if is_resume:
            argv.extend(["--resume", session_id])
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
        if not self._reservations.try_acquire(session_id):
            raise ValueError(f"Session '{session_id}' already has an active job.")
        session_fd: int | None = None
        try:
            job_dir, session_dir, session_fd = self._create_job_dirs(job_id, create_session=True)
            norm_add_dirs = list(add_dirs) if add_dirs else None
            pinned_session_arg: str | Path = (
                f"/proc/self/fd/{session_fd}"
                if (session_fd is not None and supports_proc_self_fd())
                else session_dir
            )
            argv = self._build_omp_argv(
                omp_bin=omp_bin,
                cwd_path=cwd_path,
                session_dir=pinned_session_arg,
                session_id=session_id,
                model=model,
                thinking=thinking,
                preset=preset,
                read_only=read_only,
                tools=tools,
                service_tier=service_tier,
                max_cost_usd=max_cost_usd,
                profile=profile,
                add_dirs=norm_add_dirs,
                is_resume=False,
            )
        except BaseException:
            if session_fd is not None:
                try:
                    os.close(session_fd)
                except OSError:
                    pass
            self._reservations.release(session_id)
            raise
        return await self._launch_job(
            omp_bin=omp_bin,
            argv=argv,
            prompt=prompt,
            job_id=job_id,
            session_id=session_id,
            job_dir=job_dir,
            session_dir=session_dir,
            session_fd=session_fd,
            cwd=str(cwd_path),
            model=model,
            thinking=thinking,
            preset=preset,
            read_only=read_only,
            tools=tools,
            service_tier=service_tier,
            max_cost_usd=max_cost_usd,
            profile=profile,
            add_dirs=norm_add_dirs,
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
        """Continue or recover a prior omp session via non-interactive `--resume`."""
        if mode not in ("continue", "restore"):
            raise ValueError("mode must be 'continue' or 'restore'.")
        if mode == "continue" and (not prompt or not prompt.strip()):
            raise ValueError("mode='continue' requires a non-empty prompt.")
        eff_prompt = prompt if (prompt and prompt.strip()) else DEFAULT_RESTORE_PROMPT

        prior = self._load_job_meta(job_id)
        if prior is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if prior.get("state") in ACTIVE_OR_ORPHAN_STATES:
            raise ValueError(
                f"Job '{job_id}' is '{prior.get('state')}'; wait or cancel before resuming."
            )

        session_id = str(prior["session_id"])
        raw_session_dir = str(prior["session_dir"])

        eff_cwd = str(prior["cwd"])
        eff_model = model if model is not None else prior.get("requested_model")
        eff_thinking = thinking if thinking is not None else prior.get("requested_thinking")
        eff_preset = prior.get("preset")
        eff_read_only = bool(prior.get("read_only", False))
        eff_tools = prior.get("tools")
        eff_service_tier = prior.get("service_tier")
        eff_profile = prior.get("profile")
        raw_add_dirs = prior.get("add_dirs")
        eff_add_dirs = (
            [str(d) for d in raw_add_dirs] if isinstance(raw_add_dirs, list) and raw_add_dirs else None
        )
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

        # Acquire cross-process flock BEFORE any await so neither same-server nor multi-server calls can race.
        if not self._reservations.try_acquire(session_id):
            raise ValueError(
                f"Session '{session_id}' already has an active job; wait or cancel it first."
            )

        session_fd: int | None = None
        try:
            conflict = self._find_active_job_for_session(session_id)
            if conflict is not None:
                raise ValueError(
                    f"Session '{session_id}' already has an active or orphaned job "
                    f"'{conflict[0]}' (state='{conflict[1]}'); wait or cancel it first."
                )
            session_dir, session_fd = self._open_pinned_session_dir_fd(raw_session_dir)
            omp_bin = self._omp_bin()
            new_job_id = f"omp-{uuid.uuid4().hex[:10]}"
            new_job_dir, _, _ = self._create_job_dirs(new_job_id, create_session=False)
            pinned_session_arg: str | Path = (
                f"/proc/self/fd/{session_fd}" if supports_proc_self_fd() else session_dir
            )
            argv = self._build_omp_argv(
                omp_bin=omp_bin,
                cwd_path=cwd_path,
                session_dir=pinned_session_arg,
                session_id=session_id,
                model=eff_model,
                thinking=eff_thinking,
                preset=eff_preset,
                read_only=eff_read_only,
                tools=eff_tools,
                service_tier=eff_service_tier,
                max_cost_usd=eff_max_cost,
                profile=eff_profile,
                add_dirs=eff_add_dirs,
                is_resume=True,
            )
        except BaseException:
            if session_fd is not None:
                try:
                    os.close(session_fd)
                except OSError:
                    pass
            self._reservations.release(session_id)
            raise

        return await self._launch_job(
            omp_bin=omp_bin,
            argv=argv,
            prompt=eff_prompt,
            job_id=new_job_id,
            session_id=session_id,
            job_dir=new_job_dir,
            session_dir=session_dir,
            session_fd=session_fd,
            cwd=str(cwd_path),
            model=eff_model,
            thinking=eff_thinking,
            preset=eff_preset,
            read_only=eff_read_only,
            tools=eff_tools,
            service_tier=eff_service_tier,
            max_cost_usd=eff_max_cost,
            profile=eff_profile,
            add_dirs=eff_add_dirs,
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
        session_fd: int | None = None,
        cwd: str,
        model: str | None,
        thinking: str | None,
        preset: str | None,
        read_only: bool,
        tools: str | None,
        service_tier: str | None,
        max_cost_usd: float | None,
        profile: str | None,
        add_dirs: list[str] | None,
        idle_timeout_sec: int,
        parent_job_id: str | None = None,
    ) -> dict[str, Any]:
        proc: asyncio.subprocess.Process | None = None
        try:
            pass_fds: tuple[int, ...] = (
                (session_fd,) if (session_fd is not None and supports_proc_self_fd()) else ()
            )
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=cwd,
                    stdin=asyncio.subprocess.PIPE if prompt is not None else asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=self._child_env(omp_bin, job_id=job_id),
                    start_new_session=True,
                    pass_fds=pass_fds,
                    limit=DEFAULT_STREAM_LIMIT,
                )
            finally:
                if session_fd is not None:
                    try:
                        os.close(session_fd)
                    except OSError:
                        pass
                    session_fd = None
            now = time.time()
            job = OmpJob(
                job_id=job_id,
                parent_job_id=parent_job_id,
                session_id=session_id,
                state_root=self._root_ref(),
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
                add_dirs=add_dirs,
                idle_timeout_sec=idle_timeout_sec,
                pid=proc.pid,
                proc_start_time=get_proc_start_time(proc.pid),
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
            self._reservations.release(session_id)
            if proc is not None:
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

    async def _supervise_job(self, job: OmpJob, *, prompt: str | None) -> None:
        proc = job.proc
        assert proc is not None and proc.stdout is not None and proc.stderr is not None
        pgid = proc.pid
        progress_q: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue(
            maxsize=PROGRESS_QUEUE_MAXSIZE
        )
        progress_stopping = False
        oversized_after_final_text = False

        def touch_activity() -> None:
            job.last_activity_at = time.time()

        def mark_oversized(prefix: bytes) -> None:
            nonlocal oversized_after_final_text
            if any(needle in prefix for needle in OMP_TEXT_NEEDLES):
                oversized_after_final_text = True

        def mark_spool_error(_exc: OSError) -> None:
            job.spool_complete = False

        def enqueue_progress(message: str) -> None:
            if progress_stopping:
                return
            job.progress_seq += 1
            item = (job.progress_seq, message)
            if progress_q.full():
                try:
                    progress_q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                progress_q.put_nowait(item)
            except asyncio.QueueFull:
                pass

        def stop_progress_queue() -> None:
            nonlocal progress_stopping
            progress_stopping = True
            while progress_q.full():
                try:
                    progress_q.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                progress_q.put_nowait(None)
            except asyncio.QueueFull:
                pass

        async def pump_progress() -> None:
            while not progress_stopping:
                item = await progress_q.get()
                if item is None or progress_stopping:
                    break
                seq, message = item
                for cb in list(job.progress_callbacks):
                    if progress_stopping:
                        break
                    try:
                        await asyncio.wait_for(cb(seq, message), timeout=PROGRESS_CALLBACK_TIMEOUT_SEC)
                    except Exception:
                        pass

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
            nonlocal oversized_after_final_text
            with open_job_dir_fd(self._root_ref(), job.job_id, "omp") as dir_fd:
                raw_f = open_artifact_append(dir_fd, "events.jsonl") if dir_fd is not None else None
                if raw_f is None:
                    job.spool_complete = False
                try:
                    async for line in iter_stream_lines(
                        proc.stdout,
                        raw_file=raw_f,
                        on_activity=touch_activity,
                        on_oversized_line=mark_oversized,
                        on_write_error=mark_spool_error,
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

                        ev_type = ev.get("type")
                        milestone = job.telemetry.apply_event(
                            ev, now=time.time(), started_at=job.started_at
                        )
                        if ev_type == "agent_end" and extract_final_text(ev.get("messages")):
                            oversized_after_final_text = False
                        elif ev_type == "message_end":
                            msg = ev.get("message")
                            if (
                                isinstance(msg, dict)
                                and msg.get("role") == "assistant"
                                and extract_text_from_content(msg.get("content"))
                            ):
                                oversized_after_final_text = False
                        if milestone:
                            try:
                                job.persist(force=False)
                            except OSError:
                                pass
                            enqueue_progress(milestone)
                finally:
                    if raw_f is not None:
                        raw_f.close()

        async def read_stderr() -> None:
            with open_job_dir_fd(self._root_ref(), job.job_id, "omp") as dir_fd:
                err_f = open_artifact_append(dir_fd, "stderr.log") if dir_fd is not None else None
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
                    enqueue_progress(f"stalled after {idle_sec:.0f}s idle")
                    term_task = self._ensure_terminate_task(job)
                    await asyncio.shield(term_task)
                    return

        progress_task = asyncio.create_task(pump_progress())
        stdin_task = asyncio.create_task(feed_stdin())
        stdout_task = asyncio.create_task(read_stdout())
        stderr_task = asyncio.create_task(read_stderr())
        watchdog_task = asyncio.create_task(idle_watchdog())

        try:
            try:
                exit_code = await wait_for_leader_exit(proc)
                group_gone = await drain_readers_after_exit(
                    pgid,
                    proc,
                    [stdout_task, stderr_task],
                    eof_grace_sec=self.reader_eof_grace_sec,
                    kill_grace_sec=min(1.0, self.cancel_grace_sec),
                )
            finally:
                watchdog_task.cancel()
                stdin_task.cancel()
                stop_progress_queue()
                progress_task.cancel()
                await asyncio.gather(watchdog_task, stdin_task, progress_task, return_exceptions=True)

            job.exit_code = exit_code
            job.finished_at = time.time()
            job.terminated = group_gone

            # Only replay spool when live answer is missing, OR a later assistant/agent_end
            # line overflowed AND the spool is complete (never let partial spool overwrite live answer).
            unrecovered_oversized = False
            need_replay = (not job.telemetry.final_text) or (
                oversized_after_final_text and job.spool_complete
            )
            if exit_code == 0 and need_replay:
                recovered, skipped_oversized = await _recover_text_from_omp_events_async(
                    self._root_ref(), job.job_id
                )
                if oversized_after_final_text and skipped_oversized:
                    unrecovered_oversized = True
                    job.telemetry.final_text = ""
                elif recovered:
                    job.telemetry.final_text = recovered
            elif exit_code == 0 and oversized_after_final_text and not job.spool_complete:
                unrecovered_oversized = True
                job.telemetry.final_text = ""

            if job.telemetry.final_text and not unrecovered_oversized:
                try:
                    with open_job_dir_fd(self._root_ref(), job.job_id, "omp") as dir_fd:
                        if dir_fd is None:
                            raise OSError(f"Validated job directory unavailable: {job.job_dir}")
                        atomic_write_artifact_text(dir_fd, "final.txt", job.telemetry.final_text)
                    job.final_text_saved = True
                except OSError as exc:
                    job.error = job.error or f"Warning: failed to write final.txt ({exc})"

            if job.state == "running":
                if unrecovered_oversized:
                    job.state = "failed"
                    job.error = (
                        f"Final assistant response exceeded replay limit ({MAX_REPLAY_MATCH_LINE_BYTES} bytes) "
                        f"or spool was incomplete; inspect raw log at {job.events_path}."
                    )
                elif exit_code == 0 and (job.telemetry.is_terminal or bool(job.telemetry.final_text)):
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
                job.persisted_terminal = True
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
                job.terminated = not is_group_live(pgid)
            raise
        finally:
            self._reservations.release(job.session_id)
            if job.telemetry.session_id and job.telemetry.session_id != job.session_id:
                self._reservations.release(job.telemetry.session_id)
            job.done_event.set()
            self._evict_old_terminal_jobs()

    def _load_job_meta(self, job_id: str) -> dict[str, Any] | None:
        """Read-only lookup of job metadata (in-memory first, then pinned dir_fd without mutating files)."""
        if job_id in self._jobs:
            return self._jobs[job_id].to_meta()
        retained = self._unpersisted_orphan_meta.get(job_id)
        if retained is not None:
            # Retry persisting any previously failed orphan-cancel metadata write when volume recovers
            try:
                with open_job_dir_fd(self._root_ref(), job_id, "omp") as dir_fd:
                    if dir_fd is not None:
                        atomic_write_artifact_json(dir_fd, "meta.json", retained)
                        self._unpersisted_orphan_meta.pop(job_id, None)
            except OSError:
                pass
            return dict(retained)

        with open_job_dir_fd(self._root_ref(), job_id, "omp") as dir_fd:
            if dir_fd is None:
                return None
            raw = read_artifact_text(dir_fd, "meta.json")
        if not raw:
            return None
        try:
            meta = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(meta, dict):
            return None

        # Reconcile jobs that had not completed termination when persisted (running, or mid-cancel/stall crash)
        terminated = meta.get("terminated")
        state = meta.get("state")
        is_unterminated = (terminated is False) or (
            terminated is None
            and (
                state == "running"
                or (state in ("cancelled", "stalled") and meta.get("finished_at") is None)
            )
        )
        if is_unterminated:
            owner_alive = is_same_process(meta.get("owner_pid"), meta.get("owner_start_time"))
            if owner_alive:
                if meta.get("state") != "running":
                    meta["state"] = "running"
            else:
                pgid = int(meta.get("pid") or 0)
                verified_pids = find_verified_group_pids(
                    pgid, meta.get("proc_start_time"), job_id=job_id, state_id=self._state_id
                )
                if verified_pids:
                    meta["state"] = "orphaned"
                    meta["error"] = (
                        meta.get("error")
                        or f"Owner MCP server exited while verified child group pid={pgid} is still alive. "
                        f"Call omp_cancel(job_id='{job_id}') to terminate it."
                    )
                elif is_unverified_legacy_group_live(
                    pgid, meta.get("proc_start_time"), meta.get("launch_provenance")
                ):
                    meta["state"] = "orphaned_unverified"
                    meta["error"] = (
                        meta.get("error")
                        or f"Owner MCP server exited while unverified/legacy process group pid={pgid} is still alive "
                        f"without launch provenance; blocking resume without sending automatic signals."
                    )
                else:
                    if meta.get("state") == "running":
                        meta["state"] = "failed"
                        meta["error"] = (
                            meta.get("error")
                            or "Process is no longer alive (server may have restarted). Use omp_resume(mode='restore')."
                        )
                    meta["idle_sec"] = 0.0
        return meta

    def _format_terminal_result(
        self, meta: dict[str, Any], final_text: str, source_path: Path | None
    ) -> dict[str, Any]:
        truncated = False
        inline_text = final_text
        # Only truncate when a complete durable copy is actually saved on disk
        if source_path is not None and len(final_text) > FINAL_TEXT_INLINE_LIMIT:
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
        if truncated and source_path is not None:
            result["final_text_truncated"] = True
            result["final_text_path"] = str(source_path)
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
        validate_job_id(job_id, "omp")
        job_dir = self.state_dir / job_id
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
            source: Path | None = None
            with open_job_dir_fd(self._root_ref(), job_id, "omp") as dir_fd:
                if dir_fd is not None:
                    if job.final_text_saved:
                        source = verify_artifact_path_matches_fd(dir_fd, "final.txt", job.final_text_path)
                    elif job.spool_complete:
                        source = verify_artifact_path_matches_fd(dir_fd, "events.jsonl", job.events_path)
            return self._format_terminal_result(job.to_meta(), job.telemetry.final_text, source)

        meta = self._load_job_meta(job_id)
        if meta is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if meta.get("state") == "running":
            raise RuntimeError(
                f"Job '{job_id}' is still running under another server instance "
                f"(owner_pid={meta.get('owner_pid')}). Use omp_status(job_id='{job_id}') to inspect it."
            )
        if meta.get("state") == "orphaned":
            raise RuntimeError(
                f"Job '{job_id}' is orphaned (owner server exited while child group pid={meta.get('pid')} is alive). "
                f"Call omp_cancel(job_id='{job_id}') to terminate it."
            )
        if meta.get("state") == "orphaned_unverified":
            raise RuntimeError(
                f"Job '{job_id}' may still be running under legacy/unverified process group pid={meta.get('pid')} "
                f"without launch provenance. Wait for it to exit or stop it manually."
            )

        final_text = ""
        source_path: Path | None = None
        with open_job_dir_fd(self._root_ref(), job_id, "omp") as dir_fd:
            if dir_fd is not None:
                final_text = read_artifact_text(dir_fd, "final.txt")
                if final_text:
                    source_path = verify_artifact_path_matches_fd(dir_fd, "final.txt", job_dir / "final.txt")
        if not final_text:
            recovered, skipped_oversized = await _recover_text_from_omp_events_async(self._root_ref(), job_id)
            if skipped_oversized:
                meta = dict(meta)
                meta["state"] = "failed"
                meta["error"] = (
                    meta.get("error")
                    or f"Final assistant response exceeded replay limit ({MAX_REPLAY_MATCH_LINE_BYTES} bytes); "
                    f"inspect raw log at {meta.get('events_path') or (job_dir / 'events.jsonl')}."
                )
                final_text = ""
                source_path = None
            elif recovered:
                final_text = recovered
                with open_job_dir_fd(self._root_ref(), job_id, "omp") as dir_fd:
                    if dir_fd is not None:
                        source_path = verify_artifact_path_matches_fd(
                            dir_fd, "events.jsonl", job_dir / "events.jsonl"
                        )
        return self._format_terminal_result(meta, final_text, source_path)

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
        for jid in self._iter_disk_job_ids():
            if jid in seen:
                continue
            try:
                m = self._load_job_meta(jid)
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

    async def _terminate_orphan_job(self, job_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        pgid = int(meta.get("pid") or 0)
        outcome, remaining = await terminate_verified_orphan_group(
            pgid,
            meta.get("proc_start_time"),
            job_id=job_id,
            state_id=self._state_id,
            grace_sec=self.cancel_grace_sec,
        )
        if outcome == "still_alive":
            return {
                "job_id": job_id,
                "session_id": meta.get("session_id"),
                "state": "orphaned",
                "terminated": False,
                "remaining_pids": remaining,
                "error": f"Failed to terminate verified orphaned PIDs: {remaining}",
            }
        if outcome in ("unverified_remaining", "pidfd_unavailable"):
            reason = (
                f"Verified orphaned processes exited, but unverified group members remain alive in pgid={pgid}: {remaining}; refusing automatic signals."
                if outcome == "unverified_remaining"
                else f"pidfd_open/pidfd_send_signal unavailable; refusing automatic signals for pgid={pgid} ({remaining})."
            )
            return {
                "job_id": job_id,
                "session_id": meta.get("session_id"),
                "state": "orphaned_unverified",
                "terminated": False,
                "remaining_pids": remaining,
                "error": reason,
            }

        if is_same_process(meta.get("owner_pid"), meta.get("owner_start_time")):
            return {
                "job_id": job_id,
                "session_id": meta.get("session_id"),
                "state": "running",
                "terminated": False,
                "persisted": False,
                "error": "Owner process is still alive; skipped orphan state overwrite.",
            }

        persisted = False
        persist_error: str | None = None
        meta["state"] = "cancelled"
        meta["terminated"] = True
        meta["finished_at"] = time.time()
        meta["idle_sec"] = 0.0
        meta["error"] = "Orphaned job cancelled by caller. Session preserved for omp_resume."
        try:
            with open_job_dir_fd(self._root_ref(), job_id, "omp") as dir_fd:
                if dir_fd is None:
                    raise OSError(f"Validated job directory unavailable: {job_id}")
                atomic_write_artifact_json(dir_fd, "meta.json", meta)
            persisted = True
            self._unpersisted_orphan_meta.pop(job_id, None)
        except OSError as exc:
            persist_error = str(exc)
            self._unpersisted_orphan_meta[job_id] = dict(meta)

        resp: dict[str, Any] = {
            "job_id": job_id,
            "session_id": meta.get("session_id"),
            "state": "cancelled",
            "terminated": True,
            "persisted": persisted,
            "message": (
                "Terminated verified orphaned child process group."
                if outcome == "terminated"
                else "Orphaned child process group had already exited."
            ),
        }
        if persist_error is not None:
            resp["error"] = (
                f"Terminated orphaned process group, but failed to persist meta.json ({persist_error}); "
                "outcome retained in memory for retry."
            )
        return resp

    async def cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel a running or verified orphaned job cleanly while keeping its session for resume."""
        validate_job_id(job_id, "omp")
        job = self._jobs.get(job_id)
        if job is None:
            existing_orphan_task = self._orphan_cancel_tasks.get(job_id)
            if existing_orphan_task is not None and not existing_orphan_task.done():
                return await asyncio.shield(existing_orphan_task)

            meta = self._load_job_meta(job_id)
            if meta is None:
                raise ValueError(f"Unknown job_id: {job_id}")
            if meta.get("state") == "orphaned_unverified":
                return {
                    "job_id": job_id,
                    "state": "orphaned_unverified",
                    "terminated": False,
                    "message": (
                        "Refusing to signal unverified/legacy process group without launch provenance; "
                        "stop manually if still running."
                    ),
                }
            if meta.get("state") == "orphaned" and meta.get("pid"):
                task = asyncio.create_task(self._terminate_orphan_job(job_id, meta))
                self._orphan_cancel_tasks[job_id] = task
                try:
                    return await asyncio.shield(task)
                finally:
                    if task.done():
                        self._orphan_cancel_tasks.pop(job_id, None)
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
        """Terminate any still-running, terminating, or orphan-cancel tasks when the MCP server exits."""
        active = [
            j
            for j in self._jobs.values()
            if (j.supervisor_task is not None and not j.supervisor_task.done())
            or (j.terminate_task is not None and not j.terminate_task.done())
        ]
        term_tasks: list[asyncio.Task[Any]] = []
        for job in active:
            if job.state == "running":
                job.state = "cancelled"
                job.error = "MCP server shut down while job was running. Session preserved for omp_resume."
                try:
                    job.persist(force=True)
                except OSError:
                    pass
            term_tasks.append(self._ensure_terminate_task(job))

        orphan_tasks = [t for t in self._orphan_cancel_tasks.values() if not t.done()]
        if term_tasks or orphan_tasks:
            await asyncio.gather(*term_tasks, *orphan_tasks, return_exceptions=True)
        if active:
            await asyncio.gather(
                *(j.supervisor_task for j in active if j.supervisor_task is not None),
                return_exceptions=True,
            )
        self._reservations.close()
        self._close_state_root_fd()
