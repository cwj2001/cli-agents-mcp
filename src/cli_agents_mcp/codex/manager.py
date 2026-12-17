"""Async subprocess lifecycle, idle-liveness watchdog, and durable job state for Codex CLI."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import time
import tomllib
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
    close_subprocess_read_pipes,
    create_private_subdir_at,
    drain_readers_after_exit,
    find_live_group_pids,
    find_verified_group_pids,
    force_kill_pgid_sync,
    get_proc_start_time,
    guard_call_chain_env,
    has_linux_proc,
    has_live_group_members,
    is_same_process,
    is_unverified_legacy_group_live,
    iter_matching_jsonl_file,
    iter_stream_lines,
    open_artifact_append,
    open_job_dir_fd,
    open_regular_read_fd,
    open_state_root_fd,
    parse_events_ident,
    read_artifact_bytes,
    read_artifact_text,
    resolve_add_dirs,
    resolve_binary,
    sanitize_utf8_text,
    stat_regular_ident_at,
    state_id_from_fd,
    terminate_pgid,
    terminate_stray_job_processes,
    terminate_verified_orphan_group,
    validate_job_id,
    verify_artifact_path_matches_fd,
    verify_path_matches_ident,
    wait_for_leader_exit,
)
from .events import CodexTelemetry

VALID_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
VALID_SANDBOX_MODES = ("read-only", "workspace-write", "danger-full-access")
CODEX_THREAD_NEEDLES = (b'"thread.started"',)
CODEX_TEXT_NEEDLES = (b'"item.completed"', b'"turn.started"')
CODEX_AGENT_MESSAGE_NEEDLES = (
    b'"type":"agent_message"',
    b'"type": "agent_message"',
)
CODEX_NON_AGENT_ITEM_NEEDLES = (
    b'"type":"command_execution"',
    b'"type": "command_execution"',
    b'"type":"mcp_tool_call"',
    b'"type": "mcp_tool_call"',
    b'"type":"file_change"',
    b'"type": "file_change"',
    b'"type":"web_search"',
    b'"type": "web_search"',
    b'"type":"reasoning"',
    b'"type": "reasoning"',
)
CODEX_PAYLOAD_STOP_KEYS = (
    b'"result"',
    b'"arguments"',
    b'"aggregated_output"',
    b'"text"',
)
ACTIVE_OR_ORPHAN_STATES = ("running", "orphaned", "orphaned_unverified")


def _codex_header_is_agent_message(header: bytes) -> bool:
    """Return True iff header declares item.type='agent_message' before payload keys."""
    cut = len(header)
    for stop in CODEX_PAYLOAD_STOP_KEYS:
        idx = header.find(stop)
        if idx != -1 and idx < cut:
            cut = idx
    scope = header[:cut]
    return any(n in scope for n in CODEX_AGENT_MESSAGE_NEEDLES)


def _codex_replay_header_matches(header: bytes) -> bool:
    """Match item.completed records while excluding non-agent item types before payload keys."""
    if not any(n in header for n in CODEX_TEXT_NEEDLES):
        return False
    cut = len(header)
    for stop in CODEX_PAYLOAD_STOP_KEYS:
        idx = header.find(stop)
        if idx != -1 and idx < cut:
            cut = idx
    scope = header[:cut]
    return not any(ex in scope for ex in CODEX_NON_AGENT_ITEM_NEEDLES)


def _parse_events_ident(meta: dict[str, Any]) -> tuple[int, int] | None:
    return parse_events_ident(meta.get("events_ident"))


def _recover_thread_id_from_events_fd(
    dir_fd: int,
    *,
    expected_ident: tuple[int, int] | None = None,
) -> str | None:
    """Recover thread_id from events.jsonl inside a validated job dir_fd in bounded memory."""
    fd = open_regular_read_fd(dir_fd, "events.jsonl")
    if fd is None:
        return None
    if expected_ident is not None:
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != expected_ident:
                os.close(fd)
                return None
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            return None
    try:
        fobj = os.fdopen(fd, "rb")
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    with fobj:
        for ev in iter_matching_jsonl_file(
            fobj, CODEX_THREAD_NEEDLES, max_line_bytes=MAX_REPLAY_MATCH_LINE_BYTES
        ):
            if ev.get("type") == "thread.started":
                tid = ev.get("thread_id")
                if isinstance(tid, str) and tid:
                    return tid
    return None


def _recover_text_from_codex_events_open_file(fobj: IO[bytes]) -> tuple[str, bool, bool]:
    """Recover final agent_message text from an owned events.jsonl file in bounded memory.

    Returns (last_text, skipped_oversized_after_last_text, read_error).
    """
    last_text = ""
    skipped_oversized_after_last = False
    read_error = False

    def on_oversized_match(_prefix: bytes) -> None:
        nonlocal skipped_oversized_after_last
        skipped_oversized_after_last = True

    def on_read_error(_exc: OSError) -> None:
        nonlocal read_error
        read_error = True

    for ev in iter_matching_jsonl_file(
        fobj,
        CODEX_TEXT_NEEDLES,
        max_line_bytes=MAX_REPLAY_MATCH_LINE_BYTES,
        header_filter=_codex_replay_header_matches,
        oversized_match_needles=CODEX_AGENT_MESSAGE_NEEDLES,
        oversized_exclude_needles=CODEX_NON_AGENT_ITEM_NEEDLES,
        oversized_exclude_header_guard=_codex_header_is_agent_message,
        on_oversized_match=on_oversized_match,
        on_read_error=on_read_error,
    ):
        if ev.get("type") == "turn.started":
            last_text = ""
            skipped_oversized_after_last = False
        elif ev.get("type") == "item.completed":
            item = ev.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message":
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    last_text = txt.strip()
                    skipped_oversized_after_last = False
    if read_error:
        return "", skipped_oversized_after_last, True
    return last_text, skipped_oversized_after_last, False


_PERMANENT_OPEN_ERRNOS = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EISDIR, errno.ENXIO)


def _open_events_for_replay(
    state_root: int | Path,
    job_id: str,
    pinned_dir_fd: int | None,
) -> tuple[int | None, bool]:
    """Open events.jsonl for replay; returns (ev_fd, is_transient_error)."""
    file_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )

    def _open_in(dfd: int) -> tuple[int | None, bool]:
        try:
            fd = os.open("events.jsonl", file_flags, dir_fd=dfd)
        except OSError as exc:
            return None, exc.errno not in _PERMANENT_OPEN_ERRNOS
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                os.close(fd)
                return None, False
            return fd, False
        except OSError as exc:
            try:
                os.close(fd)
            except OSError:
                pass
            return None, exc.errno not in _PERMANENT_OPEN_ERRNOS

    if pinned_dir_fd is not None:
        return _open_in(pinned_dir_fd)

    validate_job_id(job_id, "codex")
    owned_root: int | None = None
    job_fd: int | None = None
    try:
        if isinstance(state_root, int):
            root_fd = state_root
        else:
            try:
                owned_root = os.open(state_root.resolve(), dir_flags)
            except OSError as exc:
                return None, exc.errno not in _PERMANENT_OPEN_ERRNOS
            root_fd = owned_root
        try:
            job_fd = os.open(job_id, dir_flags, dir_fd=root_fd)
        except OSError as exc:
            return None, exc.errno not in _PERMANENT_OPEN_ERRNOS
        return _open_in(job_fd)
    finally:
        if job_fd is not None:
            try:
                os.close(job_fd)
            except OSError:
                pass
        if owned_root is not None:
            try:
                os.close(owned_root)
            except OSError:
                pass


def _parse_events_size(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return -1


def _recover_text_from_codex_events_worker(
    state_root: int | Path,
    job_id: str,
    cancelled: list[bool],
    pinned_dir_fd: int | None = None,
    expected_ident: tuple[int, int] | None = None,
    min_size: int | None = None,
) -> tuple[str, bool, bool, bool, tuple[int, int] | None]:
    """Open events.jsonl only once executing in the worker thread (zero FDs held while queued).

    Returns (text, skipped_oversized, read_err, transient_err, read_ident).
    """
    if cancelled[0]:
        return "", False, False, False, None
    ev_fd, open_transient = _open_events_for_replay(state_root, job_id, pinned_dir_fd)
    if ev_fd is None:
        if open_transient:
            return "", False, True, True, None
        expected_present = expected_ident is not None or (min_size is not None and min_size != 0)
        return "", False, expected_present, False, None
    read_ident: tuple[int, int] | None = None
    try:
        st = os.fstat(ev_fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(ev_fd)
            return "", False, True, False, None
        read_ident = (st.st_dev, st.st_ino)
        if expected_ident is not None and read_ident != expected_ident:
            os.close(ev_fd)
            return "", False, True, False, None
        if min_size is not None and (min_size < 0 or st.st_size < min_size):
            os.close(ev_fd)
            return "", False, True, False, None
    except OSError as exc:
        try:
            os.close(ev_fd)
        except OSError:
            pass
        is_transient = exc.errno not in _PERMANENT_OPEN_ERRNOS
        return "", False, True, is_transient, None
    try:
        fobj = os.fdopen(ev_fd, "rb")
    except BaseException:
        try:
            os.close(ev_fd)
        except OSError:
            pass
        raise
    text, skipped, read_err = _recover_text_from_codex_events_open_file(fobj)
    return text, skipped, read_err, read_err, read_ident


async def _recover_text_from_codex_events_async(
    state_root: int | Path,
    job_id: str,
    *,
    pinned_dir_fd: int | None = None,
    expected_ident: tuple[int, int] | None = None,
    min_size: int | None = None,
) -> tuple[str, bool, bool, bool, tuple[int, int] | None]:
    cancelled = [False]
    try:
        return await asyncio.to_thread(
            _recover_text_from_codex_events_worker,
            state_root,
            job_id,
            cancelled,
            pinned_dir_fd,
            expected_ident,
            min_size,
        )
    except BaseException:
        cancelled[0] = True
        raise


@dataclass
class CodexJob:
    job_id: str
    state_root: int | Path
    job_dir: Path
    cwd: str
    kind: str  # "exec" | "review" | "resume"
    requested_model: str | None
    requested_effort: str | None
    sandbox: str
    profile: str | None
    idle_timeout_sec: int
    add_dirs: list[str] | None = None
    skip_git_repo_check: bool = True
    parent_job_id: str | None = None
    owner_pid: int = field(default_factory=os.getpid)
    owner_start_time: int | None = field(default_factory=lambda: get_proc_start_time(os.getpid()))
    thread_id: str | None = None
    state: str = "running"
    terminated: bool = False
    pid: int | None = None
    proc_start_time: int | None = None
    exit_code: int | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    last_activity_at: float = field(default_factory=time.time)
    last_activity_mono: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    persisted_terminal: bool = False
    final_text_saved: bool = False
    final_text_ident: tuple[int, int] | None = None
    events_ident: tuple[int, int] | None = None
    events_size: int | None = None
    spool_complete: bool = True
    answer_unrecoverable: bool = False
    replay_read_failed: bool = False
    active_replays: int = 0
    job_dir_fd: int | None = field(default=None, repr=False)
    telemetry: CodexTelemetry = field(default_factory=CodexTelemetry)
    stderr_tail: deque[str] = field(default_factory=lambda: deque(maxlen=STDERR_TAIL_LIMIT))
    proc: asyncio.subprocess.Process | None = field(default=None, repr=False)
    supervisor_task: asyncio.Task[None] | None = field(default=None, repr=False)
    terminate_task: asyncio.Task[None] | None = field(default=None, repr=False)
    done_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    progress_callbacks: list[ProgressCallback] = field(default_factory=list, repr=False)
    progress_seq: int = 0
    _last_persist_at: float = 0.0

    def close_dir_fd(self) -> None:
        if self.job_dir_fd is not None:
            try:
                os.close(self.job_dir_fd)
            except OSError:
                pass
            self.job_dir_fd = None

    def __del__(self) -> None:
        try:
            self.close_dir_fd()
        except Exception:
            pass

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
            "thread_id": self.telemetry.thread_id or self.thread_id,
            "kind": self.kind,
            "state": self.state,
            "terminated": self.terminated,
            "pid": self.pid,
            "proc_start_time": self.proc_start_time,
            "launch_provenance": "env",
            "cwd": self.cwd,
            "requested_model": self.requested_model,
            "requested_effort": self.requested_effort,
            "sandbox": self.sandbox,
            "profile": self.profile,
            "add_dirs": self.add_dirs,
            "skip_git_repo_check": self.skip_git_repo_check,
            "idle_timeout_sec": self.idle_timeout_sec,
            "started_at": self.started_at,
            "last_activity_at": self.last_activity_at,
            "finished_at": self.finished_at,
            "elapsed_sec": round(max(0.0, end_ts - self.started_at), 1),
            "idle_sec": round(max(0.0, time.monotonic() - self.last_activity_mono), 1)
            if self.state == "running"
            else 0.0,
            "exit_code": self.exit_code,
            "error": sanitize_utf8_text(self.error) if self.error is not None else None,
            "stderr_tail": list(self.stderr_tail),
            "telemetry": snap,
            "events_path": str(self.events_path),
            "events_ident": list(self.events_ident) if self.events_ident is not None else None,
            "events_size": self.events_size,
            "answer_unrecoverable": self.answer_unrecoverable,
            "replay_read_failed": self.replay_read_failed,
            "final_text_path": str(self.final_text_path),
        }

    def persist(self, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_persist_at) < 2.0:
            return
        self._last_persist_at = now
        if self.job_dir_fd is not None:
            atomic_write_artifact_json(self.job_dir_fd, "meta.json", self.to_meta(now))
            return
        with open_job_dir_fd(self.state_root, self.job_id, "codex") as dir_fd:
            if dir_fd is None:
                raise OSError(f"Validated job directory unavailable: {self.job_dir}")
            atomic_write_artifact_json(dir_fd, "meta.json", self.to_meta(now))


class CodexJobManager:
    """Manages async `codex exec --json` subprocesses, live telemetry, idle watchdogs, and persistence."""

    def __init__(
        self,
        state_dir: Path | str | None = None,
        codex_bin: str | None = None,
        codex_home: Path | str | None = None,
        watchdog_interval_sec: float = 2.0,
        cancel_grace_sec: float = 5.0,
        reader_eof_grace_sec: float = 2.0,
    ) -> None:
        default_dir = Path(
            os.environ.get(
                "CODEX_MCP_STATE_DIR",
                Path.home() / ".cache" / "cli-agents-mcp" / "codex",
            )
        )
        self.state_dir = (Path(state_dir) if state_dir is not None else default_dir).expanduser().resolve()
        self._state_root_fd: int | None = open_state_root_fd(self.state_dir)
        self._state_id: str | None = state_id_from_fd(self._state_root_fd)
        self._explicit_codex_bin = codex_bin
        self._codex_home = (
            Path(codex_home).expanduser().resolve()
            if codex_home is not None
            else Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).expanduser().resolve()
        )
        self.watchdog_interval_sec = watchdog_interval_sec
        self.cancel_grace_sec = cancel_grace_sec
        self.reader_eof_grace_sec = reader_eof_grace_sec
        self._jobs: dict[str, CodexJob] = {}
        try:
            self._reservations = CrossProcessReservation(self._state_root_fd)
        except BaseException:
            self._close_state_root_fd()
            raise
        self._orphan_cancel_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._unpersisted_orphan_meta: dict[str, dict[str, Any]] = {}
        self._shutting_down = False
        self._inflight_launches = 0
        self._launches_drained = asyncio.Event()
        self._launches_drained.set()
        self._active_replay_threads: set[asyncio.Future[None]] = set()

    def _close_state_root_fd(self) -> None:
        if self._state_root_fd is not None:
            try:
                os.close(self._state_root_fd)
            except OSError:
                pass
            self._state_root_fd = None

    def __del__(self) -> None:
        try:
            for job in getattr(self, "_jobs", {}).values():
                job.close_dir_fd()
            if hasattr(self, "_reservations"):
                self._reservations.close()
            self._close_state_root_fd()
        except Exception:
            pass

    def _root_ref(self) -> int | Path:
        return self._state_root_fd if self._state_root_fd is not None else self.state_dir

    async def _recover_events_async(
        self,
        job_id: str,
        *,
        job: CodexJob | None = None,
        pinned_dir_fd: int | None = None,
        expected_ident: tuple[int, int] | None = None,
        min_size: int | None = None,
        allow_during_shutdown: bool = False,
    ) -> tuple[str, bool, bool, bool, tuple[int, int] | None]:
        if self._shutting_down and not allow_during_shutdown:
            raise RuntimeError("CodexJobManager is shutting down; refusing new replay.")
        tracked_job = job
        if tracked_job is None and pinned_dir_fd is not None:
            cand = self._jobs.get(job_id)
            if cand is not None and cand.job_dir_fd == pinned_dir_fd:
                tracked_job = cand
        elif tracked_job is not None and pinned_dir_fd is None:
            pinned_dir_fd = tracked_job.job_dir_fd
        loop = asyncio.get_running_loop()
        cancelled = [False]
        started = [False]
        done_marked = [False]
        thread_done: asyncio.Future[None] = loop.create_future()
        self._active_replay_threads.add(thread_done)
        if tracked_job is not None:
            tracked_job.active_replays += 1

        def _mark_thread_done() -> None:
            if done_marked[0]:
                return
            done_marked[0] = True
            if not thread_done.done():
                thread_done.set_result(None)
            self._active_replay_threads.discard(thread_done)
            if tracked_job is not None:
                tracked_job.active_replays = max(0, tracked_job.active_replays - 1)
                if (
                    tracked_job.active_replays == 0
                    and tracked_job.state in TERMINAL_STATES
                    and tracked_job.persisted_terminal
                    and tracked_job.terminated
                    and (not tracked_job.telemetry.final_text or tracked_job.final_text_saved)
                ):
                    tracked_job.close_dir_fd()
                    self._evict_old_terminal_jobs()

        def _run_worker() -> tuple[str, bool, bool, bool, tuple[int, int] | None]:
            started[0] = True
            try:
                return _recover_text_from_codex_events_worker(
                    self._root_ref(),
                    job_id,
                    cancelled,
                    pinned_dir_fd,
                    expected_ident,
                    min_size,
                )
            finally:
                try:
                    loop.call_soon_threadsafe(_mark_thread_done)
                except RuntimeError:
                    if not done_marked[0]:
                        done_marked[0] = True
                        if tracked_job is not None:
                            tracked_job.active_replays = max(0, tracked_job.active_replays - 1)
                    self._active_replay_threads.discard(thread_done)

        task: asyncio.Task[tuple[str, bool, bool, bool, tuple[int, int] | None]] = (
            asyncio.create_task(asyncio.to_thread(_run_worker))
        )

        def _on_task_done(
            t: asyncio.Task[tuple[str, bool, bool, bool, tuple[int, int] | None]],
        ) -> None:
            if not t.cancelled():
                t.exception()
            if not started[0]:
                _mark_thread_done()

        task.add_done_callback(_on_task_done)
        try:
            return await asyncio.shield(task)
        except BaseException:
            cancelled[0] = True
            raise

    def _maybe_retry_terminal_persist(self, job: CodexJob) -> None:
        if job.state not in TERMINAL_STATES or not job.done_event.is_set():
            return
        need_final = bool(job.telemetry.final_text) and not job.final_text_saved
        if not need_final and job.persisted_terminal:
            return
        if need_final:
            try:
                if job.job_dir_fd is not None:
                    atomic_write_artifact_text(job.job_dir_fd, "final.txt", job.telemetry.final_text)
                    job.final_text_ident = stat_regular_ident_at(job.job_dir_fd, "final.txt")
                else:
                    with open_job_dir_fd(self._root_ref(), job.job_id, "codex") as dir_fd:
                        if dir_fd is None:
                            raise OSError(f"Validated job directory unavailable: {job.job_dir}")
                        atomic_write_artifact_text(dir_fd, "final.txt", job.telemetry.final_text)
                        job.final_text_ident = stat_regular_ident_at(dir_fd, "final.txt")
                job.final_text_saved = True
            except OSError:
                pass
        if not job.persisted_terminal:
            try:
                job.persist(force=True)
                job.persisted_terminal = True
            except OSError:
                pass
        if (
            job.persisted_terminal
            and job.terminated
            and job.active_replays == 0
            and (not job.telemetry.final_text or job.final_text_saved)
        ):
            job.close_dir_fd()
            self._evict_old_terminal_jobs()

    def _iter_disk_job_ids(self) -> list[str]:
        try:
            entries = os.listdir(self._state_root_fd if self._state_root_fd is not None else self.state_dir)
        except OSError:
            return []
        return [name for name in entries if name.startswith("codex-") and JOB_ID_RE.match(name)]

    def _create_job_dir(self, job_id: str) -> tuple[Path, int]:
        validate_job_id(job_id, "codex")
        root_fd = self._state_root_fd
        owned_root = False
        if root_fd is None:
            root_fd = open_state_root_fd(self.state_dir)
            owned_root = True
        job_fd: int | None = None
        try:
            job_fd = create_private_subdir_at(root_fd, job_id, exist_ok=False)
            ret_fd = job_fd
            job_fd = None  # Ownership transferred to caller
            return self.state_dir / job_id, ret_fd
        finally:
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

    def _find_active_job_for_thread(self, thread_id: str) -> tuple[str, str] | None:
        """Check in-memory and pinned disk jobs for any live or orphaned job sharing thread_id."""
        for jid, job in self._jobs.items():
            tid = job.telemetry.thread_id or job.thread_id
            if tid == thread_id and (
                job.state not in TERMINAL_STATES
                or not job.done_event.is_set()
                or (not job.terminated and has_live_group_members(job.pid or 0))
            ):
                eff_state = "orphaned" if (job.done_event.is_set() and not job.terminated) else job.state
                return jid, eff_state
        for jid in self._iter_disk_job_ids():
            if jid in self._jobs:
                continue
            meta = self._load_job_meta(jid)
            if meta is None or meta.get("state") not in ACTIVE_OR_ORPHAN_STATES:
                continue
            tid = meta.get("thread_id") or meta.get("telemetry", {}).get("thread_id")
            if not tid:
                with open_job_dir_fd(self._root_ref(), jid, "codex") as dir_fd:
                    if dir_fd is not None:
                        tid = _recover_thread_id_from_events_fd(
                            dir_fd, expected_ident=_parse_events_ident(meta)
                        )
            if str(tid or "") == thread_id:
                return jid, str(meta.get("state"))
        return None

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

    def _child_env(
        self,
        codex_bin: str,
        *,
        job_id: str | None = None,
        call_chain_env: dict[str, str] | None = None,
    ) -> dict[str, str]:
        extra: dict[str, str] = {}
        if job_id:
            extra[JOB_ENV_VAR] = job_id
            if self._state_id:
                extra[STATE_ENV_VAR] = self._state_id
        if call_chain_env:
            extra.update(call_chain_env)
        return build_child_env(binary_bin_dirs(codex_bin), extra_env=extra or None)

    def _evict_old_terminal_jobs(self) -> None:
        terminal = [
            j
            for j in self._jobs.values()
            if j.persisted_terminal
            and j.terminated
            and j.active_replays == 0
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
            old.close_dir_fd()
            self._jobs.pop(old.job_id, None)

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
    ) -> tuple[Path, Path | None]:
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
        resolved_schema: Path | None = None
        if output_schema is not None:
            raw_schema = Path(output_schema).expanduser()
            resolved_schema = (
                raw_schema.resolve() if raw_schema.is_absolute() else (cwd_path / raw_schema).resolve()
            )
            if not resolved_schema.is_file():
                raise ValueError(f"output_schema file does not exist: {resolved_schema}")
        return cwd_path, resolved_schema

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
        if self._shutting_down:
            raise RuntimeError("CodexJobManager is shutting down; refusing new jobs.")
        call_chain_env = guard_call_chain_env("codex")
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty.")
        cwd_path, resolved_schema = self._validate_common(
            cwd=cwd,
            reasoning_effort=reasoning_effort,
            sandbox=sandbox,
            idle_timeout_sec=idle_timeout_sec,
            output_schema=output_schema,
        )
        resolved_dirs = resolve_add_dirs(cwd_path, add_dirs)

        codex_bin = self._codex_bin()
        job_id = f"codex-{uuid.uuid4().hex[:16]}"
        job_dir_fd: int | None = None
        try:
            job_dir, job_dir_fd = self._create_job_dir(job_id)

            argv = [
                codex_bin,
                "exec",
                "--json",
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
            for directory in resolved_dirs or ():
                argv.extend(["--add-dir", directory])
            if resolved_schema is not None:
                argv.extend(["--output-schema", str(resolved_schema)])
            argv.append("-")
        except BaseException:
            if job_dir_fd is not None:
                try:
                    os.close(job_dir_fd)
                except OSError:
                    pass
            raise

        return await self._launch_job(
            codex_bin=codex_bin,
            argv=argv,
            prompt=prompt,
            job_id=job_id,
            job_dir=job_dir,
            job_dir_fd=job_dir_fd,
            cwd=str(cwd_path),
            kind="exec",
            model=model,
            add_dirs=resolved_dirs,
            skip_git_repo_check=skip_git_repo_check,
            effort=reasoning_effort,
            sandbox=sandbox,
            profile=profile,
            idle_timeout_sec=idle_timeout_sec,
            call_chain_env=call_chain_env,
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
        if self._shutting_down:
            raise RuntimeError("CodexJobManager is shutting down; refusing new jobs.")
        call_chain_env = guard_call_chain_env("codex")
        cwd_path, _ = self._validate_common(
            cwd=cwd,
            reasoning_effort=reasoning_effort,
            sandbox="read-only",
            idle_timeout_sec=idle_timeout_sec,
        )
        has_prompt = bool(prompt and prompt.strip())
        selectors = int(bool(uncommitted)) + int(bool(base)) + int(bool(commit)) + int(has_prompt)
        if selectors > 1:
            raise ValueError(
                "Codex review accepts at most one of uncommitted, base, commit, or custom prompt."
            )
        if selectors == 0:
            uncommitted = True

        codex_bin = self._codex_bin()
        job_id = f"codex-{uuid.uuid4().hex[:16]}"
        job_dir_fd: int | None = None
        try:
            job_dir, job_dir_fd = self._create_job_dir(job_id)

            argv = [
                codex_bin,
                "exec",
                "--json",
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
            elif has_prompt:
                argv.append("-")
        except BaseException:
            if job_dir_fd is not None:
                try:
                    os.close(job_dir_fd)
                except OSError:
                    pass
            raise

        return await self._launch_job(
            codex_bin=codex_bin,
            argv=argv,
            prompt=prompt if has_prompt else None,
            job_id=job_id,
            job_dir=job_dir,
            job_dir_fd=job_dir_fd,
            cwd=str(cwd_path),
            kind="review",
            model=model,
            skip_git_repo_check=False,
            effort=reasoning_effort,
            sandbox="read-only",
            profile=profile,
            idle_timeout_sec=idle_timeout_sec,
            call_chain_env=call_chain_env,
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
        if self._shutting_down:
            raise RuntimeError("CodexJobManager is shutting down; refusing resume.")
        call_chain_env = guard_call_chain_env("codex")
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty for codex_resume.")
        validate_job_id(job_id, "codex")
        prior = self._load_job_meta(job_id)
        if prior is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if prior.get("state") in ACTIVE_OR_ORPHAN_STATES:
            raise ValueError(
                f"Job '{job_id}' is '{prior.get('state')}'; wait or cancel before resuming."
            )

        thread_id = prior.get("thread_id") or prior.get("telemetry", {}).get("thread_id")
        if not thread_id:
            with open_job_dir_fd(self._root_ref(), job_id, "codex") as dir_fd:
                if dir_fd is not None:
                    thread_id = _recover_thread_id_from_events_fd(
                        dir_fd, expected_ident=_parse_events_ident(prior)
                    )
        if not thread_id:
            raise ValueError(f"Job '{job_id}' has no recorded Codex thread_id to resume.")
        tid_str = str(thread_id)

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
        cwd_path, _ = self._validate_common(
            cwd=eff_cwd,
            reasoning_effort=eff_effort,
            sandbox=eff_sandbox,
            idle_timeout_sec=eff_idle,
        )
        eff_add_dirs = resolve_add_dirs(cwd_path, prior.get("add_dirs"))
        eff_skip_check = prior.get("skip_git_repo_check", True)

        # Acquire cross-process flock BEFORE any await so neither same-server nor multi-server calls can race.
        if not self._reservations.try_acquire(tid_str):
            raise ValueError(
                f"Thread '{tid_str}' already has an active job; wait or cancel it first."
            )

        job_dir_fd: int | None = None
        try:
            conflict = self._find_active_job_for_thread(tid_str)
            if conflict is not None:
                raise ValueError(
                    f"Thread '{tid_str}' already has an active or orphaned job "
                    f"'{conflict[0]}' (state='{conflict[1]}'); wait or cancel it first."
                )
            codex_bin = self._codex_bin()
            new_job_id = f"codex-{uuid.uuid4().hex[:16]}"
            new_job_dir, job_dir_fd = self._create_job_dir(new_job_id)

            argv = [codex_bin, "exec"]
            if eff_profile:
                argv.extend(["-p", eff_profile])
            # --add-dir belongs to exec, not the resume subcommand.
            for directory in eff_add_dirs or ():
                argv.extend(["--add-dir", directory])
            argv.extend(["resume", "--json"])
            if eff_skip_check:
                argv.append("--skip-git-repo-check")
            argv.extend(
                [
                    "-c",
                    'approval_policy="never"',
                    "-c",
                    f'sandbox_mode="{eff_sandbox}"',
                ]
            )
            if eff_model:
                argv.extend(["-m", eff_model])
            if eff_effort:
                argv.extend(["-c", f'model_reasoning_effort="{eff_effort}"'])
            argv.extend([tid_str, "-"])
        except BaseException:
            if job_dir_fd is not None:
                try:
                    os.close(job_dir_fd)
                except OSError:
                    pass
            self._reservations.release(tid_str)
            raise

        return await self._launch_job(
            codex_bin=codex_bin,
            argv=argv,
            prompt=prompt,
            job_id=new_job_id,
            job_dir=new_job_dir,
            job_dir_fd=job_dir_fd,
            cwd=str(cwd_path),
            kind="resume",
            model=eff_model,
            add_dirs=eff_add_dirs,
            skip_git_repo_check=eff_skip_check,
            effort=eff_effort,
            sandbox=eff_sandbox,
            profile=eff_profile,
            idle_timeout_sec=eff_idle,
            parent_job_id=job_id,
            thread_id=tid_str,
            call_chain_env=call_chain_env,
        )

    async def _launch_job(
        self,
        *,
        codex_bin: str,
        argv: list[str],
        prompt: str | None,
        job_id: str,
        job_dir: Path,
        job_dir_fd: int | None = None,
        cwd: str,
        kind: str,
        model: str | None,
        effort: str | None,
        sandbox: str,
        profile: str | None,
        idle_timeout_sec: int,
        add_dirs: list[str] | None = None,
        skip_git_repo_check: bool = True,
        parent_job_id: str | None = None,
        thread_id: str | None = None,
        call_chain_env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self._inflight_launches += 1
        self._launches_drained.clear()
        proc: asyncio.subprocess.Process | None = None
        proc_start_time: int | None = None
        job: CodexJob | None = None
        try:
            if self._shutting_down:
                raise RuntimeError("CodexJobManager is shutting down; refusing launch.")
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                stdin=asyncio.subprocess.PIPE if prompt is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._child_env(codex_bin, job_id=job_id, call_chain_env=call_chain_env),
                start_new_session=True,
                limit=DEFAULT_STREAM_LIMIT,
            )
            proc_start_time = get_proc_start_time(proc.pid)
            if self._shutting_down:
                raise RuntimeError("CodexJobManager is shutting down; terminating newly spawned job.")
            now = time.time()
            now_mono = time.monotonic()
            job = CodexJob(
                job_id=job_id,
                parent_job_id=parent_job_id,
                thread_id=thread_id,
                state_root=self._root_ref(),
                job_dir=job_dir,
                job_dir_fd=job_dir_fd,
                cwd=cwd,
                kind=kind,
                requested_model=model,
                requested_effort=effort,
                sandbox=sandbox,
                profile=profile,
                add_dirs=add_dirs,
                skip_git_repo_check=skip_git_repo_check,
                idle_timeout_sec=idle_timeout_sec,
                pid=proc.pid,
                proc_start_time=proc_start_time,
                started_at=now,
                last_activity_at=now,
                last_activity_mono=now_mono,
                proc=proc,
            )
            job_dir_fd = None  # Ownership transferred to CodexJob
            if thread_id:
                job.telemetry.thread_id = thread_id
            self._jobs[job_id] = job
            job.persist(force=True)
            job.supervisor_task = asyncio.create_task(self._supervise_job(job, prompt=prompt))

            def _on_supervisor_done(_t: asyncio.Task[None], j: CodexJob = job) -> None:
                if j.done_event.is_set():
                    return
                if j.proc is not None:
                    force_kill_pgid_sync(
                        j.proc.pid,
                        proc=j.proc,
                        leader_start_time=j.proc_start_time,
                        job_id=j.job_id,
                        state_id=self._state_id,
                    )
                if j.proc_start_time is not None and has_linux_proc():
                    j.terminated = not bool(find_live_group_pids(j.pid or 0, j.proc_start_time))
                else:
                    j.terminated = not has_live_group_members(j.pid or 0)
                if j.state == "running":
                    j.state = "failed"
                    j.error = "Supervisor cancelled before starting."
                    j.finished_at = time.time()
                try:
                    j.persist(force=True)
                    j.persisted_terminal = True
                except OSError:
                    pass
                if j.active_replays == 0:
                    j.close_dir_fd()
                if j.thread_id:
                    self._reservations.release(j.thread_id)
                j.done_event.set()

            job.supervisor_task.add_done_callback(_on_supervisor_done)
        except BaseException:
            self._jobs.pop(job_id, None)
            # Terminate child FIRST before releasing reservation!
            if proc is not None:
                try:
                    await asyncio.shield(
                        terminate_pgid(
                            proc.pid,
                            proc=proc,
                            leader_start_time=proc_start_time,
                            job_id=job_id,
                            state_id=self._state_id,
                            grace_sec=1.0,
                        )
                    )
                except BaseException:
                    pass
                finally:
                    force_kill_pgid_sync(
                        proc.pid,
                        proc=proc,
                        leader_start_time=proc_start_time,
                        job_id=job_id,
                        state_id=self._state_id,
                    )
            else:
                try:
                    await asyncio.shield(
                        terminate_stray_job_processes(job_id, self._state_id, grace_sec=1.0)
                    )
                except BaseException:
                    pass
            if job is not None:
                job.close_dir_fd()
            if job_dir_fd is not None:
                try:
                    os.close(job_dir_fd)
                except OSError:
                    pass
            if thread_id:
                self._reservations.release(thread_id)
            raise
        finally:
            self._inflight_launches -= 1
            if self._inflight_launches == 0:
                self._launches_drained.set()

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

    def _ensure_terminate_task(self, job: CodexJob) -> asyncio.Task[None]:
        if job.terminated:
            async def _noop() -> None:
                return None

            return asyncio.create_task(_noop())
        if job.terminate_task is None or job.terminate_task.done():
            pgid = job.pid or 0
            if job.proc is not None and job.proc.returncode is None:
                job.terminate_task = asyncio.create_task(
                    terminate_pgid(
                        pgid,
                        proc=job.proc,
                        leader_start_time=job.proc_start_time,
                        job_id=job.job_id,
                        state_id=self._state_id,
                        grace_sec=self.cancel_grace_sec,
                    )
                )
            else:
                async def _verified_cleanup() -> None:
                    await terminate_verified_orphan_group(
                        pgid,
                        job.proc_start_time,
                        job_id=job.job_id,
                        state_id=self._state_id,
                        grace_sec=self.cancel_grace_sec,
                    )

                job.terminate_task = asyncio.create_task(_verified_cleanup())
        return job.terminate_task

    async def _supervise_job(self, job: CodexJob, *, prompt: str | None) -> None:
        proc = job.proc
        assert proc is not None and proc.stdout is not None and proc.stderr is not None
        pgid = proc.pid
        progress_q: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue(
            maxsize=PROGRESS_QUEUE_MAXSIZE
        )
        progress_stopping = False
        oversized_after_final_text = False
        reserved_threads: set[str] = set()
        if job.thread_id:
            reserved_threads.add(job.thread_id)

        def touch_activity() -> None:
            job.last_activity_at = time.time()
            job.last_activity_mono = time.monotonic()

        def mark_oversized(prefix: bytes) -> None:
            nonlocal oversized_after_final_text
            if _codex_replay_header_matches(prefix):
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
            raw_f = None
            if job.job_dir_fd is not None:
                raw_f = open_artifact_append(job.job_dir_fd, "events.jsonl")
            else:
                with open_job_dir_fd(self._root_ref(), job.job_id, "codex") as dir_fd:
                    raw_f = open_artifact_append(dir_fd, "events.jsonl") if dir_fd is not None else None
            if raw_f is None:
                job.spool_complete = False
            else:
                try:
                    st = os.fstat(raw_f.fileno())
                    if stat.S_ISREG(st.st_mode):
                        job.events_ident = (st.st_dev, st.st_ino)
                        try:
                            job.persist(force=True)
                        except OSError:
                            pass
                except (OSError, ValueError):
                    pass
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
                    except (json.JSONDecodeError, ValueError, RecursionError):
                        continue
                    if not isinstance(ev, dict):
                        continue

                    milestone = job.telemetry.apply_event(
                        ev, now=time.time(), started_at=job.started_at
                    )
                    if ev.get("type") == "turn.started":
                        oversized_after_final_text = False
                    elif ev.get("type") == "item.completed":
                        item = ev.get("item")
                        if (
                            isinstance(item, dict)
                            and item.get("type") == "agent_message"
                            and isinstance(item.get("text"), str)
                            and item["text"].strip()
                        ):
                            oversized_after_final_text = False
                    first_thread = bool(job.telemetry.thread_id and not job.thread_id)
                    if first_thread:
                        job.thread_id = job.telemetry.thread_id
                        assert job.thread_id is not None
                        if self._reservations.try_acquire(job.thread_id):
                            reserved_threads.add(job.thread_id)
                    if first_thread or milestone:
                        try:
                            job.persist(force=first_thread)
                        except OSError:
                            pass
                    if milestone:
                        enqueue_progress(milestone)
            finally:
                if raw_f is not None:
                    try:
                        raw_f.flush()
                    except (OSError, ValueError):
                        job.spool_complete = False
                    try:
                        st = os.fstat(raw_f.fileno())
                        if stat.S_ISREG(st.st_mode):
                            job.events_ident = (st.st_dev, st.st_ino)
                            job.events_size = st.st_size
                    except (OSError, ValueError):
                        pass
                    try:
                        raw_f.close()
                    except OSError:
                        job.spool_complete = False

        async def read_stderr() -> None:
            err_f = None
            if job.job_dir_fd is not None:
                err_f = open_artifact_append(job.job_dir_fd, "stderr.log")
            else:
                with open_job_dir_fd(self._root_ref(), job.job_id, "codex") as dir_fd:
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
                        job.stderr_tail.append(sanitize_utf8_text(decoded[:300]))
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
                idle_sec = time.monotonic() - job.last_activity_mono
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
                job.exit_code = exit_code
                group_gone = await drain_readers_after_exit(
                    pgid,
                    proc,
                    [stdout_task, stderr_task],
                    leader_start_time=job.proc_start_time,
                    job_id=job.job_id,
                    state_id=self._state_id,
                    eof_grace_sec=self.reader_eof_grace_sec,
                    kill_grace_sec=min(1.0, self.cancel_grace_sec),
                )
            finally:
                watchdog_task.cancel()
                stdin_task.cancel()
                stop_progress_queue()
                progress_task.cancel()
                await asyncio.gather(watchdog_task, stdin_task, progress_task, return_exceptions=True)

            job.finished_at = time.time()
            job.terminated = group_gone

            unrecovered_oversized = False
            permanently_unrecoverable = False
            streamed = job.telemetry.final_text
            if not job.spool_complete and (oversized_after_final_text or not streamed):
                unrecovered_oversized = True
                permanently_unrecoverable = True
                job.telemetry.final_text = ""
            else:
                need_replay = (not streamed) or (oversized_after_final_text and job.spool_complete)
                if need_replay:
                    if job.events_ident is not None:
                        (
                            recovered,
                            skipped_oversized,
                            replay_read_err,
                            replay_transient_err,
                            _,
                        ) = await self._recover_events_async(
                            job.job_id,
                            job=job,
                            expected_ident=job.events_ident,
                            min_size=job.events_size,
                            allow_during_shutdown=True,
                        )
                    else:
                        (
                            recovered,
                            skipped_oversized,
                            replay_read_err,
                            replay_transient_err,
                        ) = (
                            "",
                            False,
                            oversized_after_final_text,
                            False,
                        )
                    if oversized_after_final_text and (
                        replay_read_err or skipped_oversized or not recovered
                    ):
                        unrecovered_oversized = True
                        if replay_transient_err:
                            job.replay_read_failed = True
                        else:
                            permanently_unrecoverable = True
                        job.telemetry.final_text = ""
                    elif replay_read_err and not streamed:
                        unrecovered_oversized = True
                        if replay_transient_err:
                            job.replay_read_failed = True
                        else:
                            permanently_unrecoverable = True
                        job.telemetry.final_text = ""
                    elif recovered and not replay_read_err:
                        job.telemetry.final_text = recovered

            if permanently_unrecoverable:
                job.answer_unrecoverable = True

            if job.telemetry.final_text and not unrecovered_oversized:
                job.telemetry.final_text = sanitize_utf8_text(job.telemetry.final_text).strip()
                if job.telemetry.final_text:
                    try:
                        if job.job_dir_fd is not None:
                            atomic_write_artifact_text(
                                job.job_dir_fd, "final.txt", job.telemetry.final_text
                            )
                            job.final_text_ident = stat_regular_ident_at(job.job_dir_fd, "final.txt")
                        else:
                            with open_job_dir_fd(self._root_ref(), job.job_id, "codex") as dir_fd:
                                if dir_fd is None:
                                    raise OSError(f"Validated job directory unavailable: {job.job_dir}")
                                atomic_write_artifact_text(
                                    dir_fd, "final.txt", job.telemetry.final_text
                                )
                                job.final_text_ident = stat_regular_ident_at(dir_fd, "final.txt")
                        job.final_text_saved = True
                    except OSError as exc:
                        job.error = job.error or f"Warning: failed to write final.txt ({exc})"

            if job.state == "running":
                if unrecovered_oversized and exit_code == 0 and job.telemetry.phase != "failed":
                    job.state = "failed"
                    job.error = (
                        f"Final assistant response exceeded replay limit ({MAX_REPLAY_MATCH_LINE_BYTES} bytes) "
                        f"or spool was incomplete/unreadable; inspect raw log at {job.events_path}."
                    )
                elif exit_code == 0 and job.telemetry.phase != "failed":
                    if job.telemetry.turn_completed and job.telemetry.final_text:
                        job.state = "done"
                    else:
                        job.state = "failed"
                        job.error = job.telemetry.error_message or "Codex exited without a complete assistant response."
                else:
                    job.state = "failed"
                    reason = job.telemetry.error_message or " | ".join(list(job.stderr_tail)[-3:])
                    job.error = f"codex exited with code {exit_code}" + (f": {reason}" if reason else "")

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
            stop_progress_queue()
            close_subprocess_read_pipes(proc)
            for t in (watchdog_task, stdin_task, stdout_task, stderr_task, progress_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(
                watchdog_task, stdin_task, stdout_task, stderr_task, progress_task, return_exceptions=True
            )
            if proc.returncode is None:
                try:
                    await asyncio.shield(
                        terminate_pgid(
                            pgid,
                            proc=proc,
                            leader_start_time=job.proc_start_time,
                            job_id=job.job_id,
                            state_id=self._state_id,
                            grace_sec=min(1.0, self.cancel_grace_sec),
                        )
                    )
                except BaseException:
                    pass
                finally:
                    force_kill_pgid_sync(
                        pgid,
                        proc=proc,
                        leader_start_time=job.proc_start_time,
                        job_id=job.job_id,
                        state_id=self._state_id,
                    )
            elif not job.terminated:
                try:
                    await asyncio.shield(
                        terminate_verified_orphan_group(
                            pgid,
                            job.proc_start_time,
                            job_id=job.job_id,
                            state_id=self._state_id,
                            grace_sec=min(1.0, self.cancel_grace_sec),
                        )
                    )
                except BaseException:
                    pass
            if job.proc_start_time is not None and has_linux_proc():
                job.terminated = not bool(find_live_group_pids(pgid, job.proc_start_time))
            else:
                job.terminated = not has_live_group_members(pgid)
            if job.state == "running":
                job.state = "failed"
                job.error = f"Supervisor aborted: {exc}"
                job.finished_at = time.time()
            try:
                job.persist(force=True)
                job.persisted_terminal = True
            except OSError:
                pass
            raise
        finally:
            if (
                job.persisted_terminal
                and job.terminated
                and job.active_replays == 0
                and (not job.telemetry.final_text or job.final_text_saved)
            ):
                job.close_dir_fd()
            for tid in reserved_threads:
                self._reservations.release(tid)
            job.done_event.set()
            self._evict_old_terminal_jobs()

    def _load_job_meta(self, job_id: str) -> dict[str, Any] | None:
        """Read-only lookup of job metadata (in-memory first, then pinned dir_fd without mutating files)."""
        if job_id in self._jobs:
            job = self._jobs[job_id]
            self._maybe_retry_terminal_persist(job)
            return job.to_meta()
        retained = self._unpersisted_orphan_meta.get(job_id)
        if retained is not None:
            try:
                with open_job_dir_fd(self._root_ref(), job_id, "codex") as dir_fd:
                    if dir_fd is not None:
                        atomic_write_artifact_json(dir_fd, "meta.json", retained)
                        self._unpersisted_orphan_meta.pop(job_id, None)
            except OSError:
                pass
            return dict(retained)

        with open_job_dir_fd(self._root_ref(), job_id, "codex") as dir_fd:
            if dir_fd is None:
                return None
            raw = read_artifact_text(dir_fd, "meta.json")
        if not raw:
            return None
        try:
            meta = json.loads(raw)
        except (json.JSONDecodeError, ValueError, RecursionError):
            return None
        if not isinstance(meta, dict):
            return None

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
            pgid = int(meta.get("pid") or 0)
            if owner_alive:
                if state == "running":
                    pass
                elif state in TERMINAL_STATES and meta.get("finished_at") is not None:
                    verified_pids = find_verified_group_pids(
                        pgid, meta.get("proc_start_time"), job_id=job_id, state_id=self._state_id
                    )
                    if verified_pids:
                        meta["state"] = "orphaned"
                        meta["error"] = (
                            meta.get("error")
                            or f"Surviving verified child group pid={pgid} is still alive after job finished. "
                            f"Call codex_cancel(job_id='{job_id}') to terminate it."
                        )
                    elif is_unverified_legacy_group_live(
                        pgid, meta.get("proc_start_time"), meta.get("launch_provenance")
                    ):
                        meta["state"] = "orphaned_unverified"
                        meta["error"] = (
                            meta.get("error")
                            or f"Unverified child group pid={pgid} is still alive after job finished; "
                            f"blocking resume without sending automatic signals."
                        )
                    else:
                        meta["terminated"] = True
                else:
                    meta["state"] = "running"
            else:
                verified_pids = find_verified_group_pids(
                    pgid, meta.get("proc_start_time"), job_id=job_id, state_id=self._state_id
                )
                if verified_pids:
                    meta["state"] = "orphaned"
                    meta["error"] = (
                        meta.get("error")
                        or f"Owner MCP server exited while verified child group pid={pgid} is still alive. "
                        f"Call codex_cancel(job_id='{job_id}') to terminate it."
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
                            or "Process is no longer alive (server may have restarted). Use codex_resume if thread_id exists."
                        )
                    meta["terminated"] = True
                    meta["idle_sec"] = 0.0
        return meta

    def _format_terminal_result(
        self, meta: dict[str, Any], final_text: str, source_path: Path | None
    ) -> dict[str, Any]:
        final_text = sanitize_utf8_text(final_text)
        truncated = False
        inline_text = final_text
        if source_path is not None and len(final_text) > FINAL_TEXT_INLINE_LIMIT:
            inline_text = final_text[:FINAL_TEXT_INLINE_LIMIT] + "\n...[truncated; see final_text_path]"
            truncated = True

        tel = meta.get("telemetry", {})
        result: dict[str, Any] = {
            "job_id": meta["job_id"],
            "thread_id": meta.get("thread_id") or tel.get("thread_id"),
            "kind": meta.get("kind"),
            "state": meta["state"],
            "terminated": meta.get("terminated"),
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
        validate_job_id(job_id, "codex")
        job_dir = self.state_dir / job_id
        job = self._jobs.get(job_id)
        if job is not None:
            if idle_timeout_sec is not None:
                if idle_timeout_sec < 0:
                    raise ValueError("idle_timeout_sec must be >= 0.")
                if not job.done_event.is_set():
                    job.idle_timeout_sec = idle_timeout_sec
            if progress_cb is not None and not job.done_event.is_set():
                job.progress_callbacks.append(progress_cb)
            try:
                await job.done_event.wait()
            finally:
                if progress_cb is not None and progress_cb in job.progress_callbacks:
                    job.progress_callbacks.remove(progress_cb)
            self._maybe_retry_terminal_persist(job)
            meta = job.to_meta()
            final_text = job.telemetry.final_text
            source: Path | None = None
            if job.final_text_saved:
                source = verify_path_matches_ident(job.final_text_ident, job.final_text_path)
            elif job.spool_complete:
                source = verify_path_matches_ident(job.events_ident, job.events_path)
            if (
                job.replay_read_failed
                and not final_text
                and not job.answer_unrecoverable
                and job.events_ident is not None
            ):
                rec, sk_ov, r_err, r_transient, r_ident = await self._recover_events_async(
                    job.job_id,
                    job=job,
                    expected_ident=job.events_ident,
                    min_size=job.events_size,
                )
                if not r_transient and not r_err and not sk_ov and r_ident is not None and rec:
                    cleaned = sanitize_utf8_text(rec).strip()
                    if cleaned:
                        final_text = cleaned
                        source = verify_path_matches_ident(r_ident, job.events_path)
            return self._format_terminal_result(meta, final_text, source)

        meta = self._load_job_meta(job_id)
        if meta is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if meta.get("state") == "running":
            raise RuntimeError(
                f"Job '{job_id}' is still running under another server instance "
                f"(owner_pid={meta.get('owner_pid')}). Use codex_status(job_id='{job_id}') to inspect it."
            )
        if meta.get("state") == "orphaned":
            raise RuntimeError(
                f"Job '{job_id}' is orphaned (owner server exited while child group pid={meta.get('pid')} is alive). "
                f"Call codex_cancel(job_id='{job_id}') to terminate it."
            )
        if meta.get("state") == "orphaned_unverified":
            raise RuntimeError(
                f"Job '{job_id}' may still be running under legacy/unverified process group pid={meta.get('pid')} "
                f"without launch provenance. Wait for it to exit or stop it manually."
            )

        final_text = ""
        source_path: Path | None = None
        with open_job_dir_fd(self._root_ref(), job_id, "codex") as dir_fd:
            if dir_fd is not None:
                final_text = read_artifact_text(dir_fd, "final.txt")
                if final_text:
                    source_path = verify_artifact_path_matches_fd(dir_fd, "final.txt", job_dir / "final.txt")
        if not final_text and not meta.get("answer_unrecoverable"):
            expected_ev_ident = _parse_events_ident(meta)
            expected_ev_size = _parse_events_size(meta.get("events_size"))
            ev_text, skipped_oversized, replay_read_err, replay_transient_err, read_ident = (
                await self._recover_events_async(
                    job_id, expected_ident=expected_ev_ident, min_size=expected_ev_size
                )
            )
            if replay_transient_err or replay_read_err or skipped_oversized:
                meta = dict(meta)
                if meta.get("state") == "done":
                    meta["state"] = "failed"
                meta["error"] = (
                    meta.get("error")
                    or f"Failed to replay final assistant response from events.jsonl (exceeded {MAX_REPLAY_MATCH_LINE_BYTES} bytes, I/O error, or rotated log); "
                    f"inspect raw log at {meta.get('events_path') or (job_dir / 'events.jsonl')}."
                )
                final_text = ""
                source_path = None
            elif ev_text:
                final_text = sanitize_utf8_text(ev_text).strip()
                source_path = verify_path_matches_ident(read_ident, job_dir / "events.jsonl")
            elif not meta.get("replay_read_failed"):
                # Minimal read-only fallback for legacy job directories containing last_message.txt
                with open_job_dir_fd(self._root_ref(), job_id, "codex") as dir_fd:
                    if dir_fd is not None:
                        raw_last = read_artifact_bytes(dir_fd, "last_message.txt")
                        if raw_last:
                            final_text = sanitize_utf8_text(
                                raw_last.decode("utf-8", errors="replace")
                            ).strip()
                            if final_text:
                                source_path = verify_artifact_path_matches_fd(
                                    dir_fd, "last_message.txt", job_dir / "last_message.txt"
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
                "thread_id": meta.get("thread_id") or tel.get("thread_id"),
                "kind": meta.get("kind"),
                "state": meta["state"],
                "terminated": meta.get("terminated"),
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
        for jid, job in list(self._jobs.items()):
            self._maybe_retry_terminal_persist(job)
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
                "thread_id": meta.get("thread_id"),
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
                "thread_id": meta.get("thread_id"),
                "state": "orphaned_unverified",
                "terminated": False,
                "remaining_pids": remaining,
                "error": reason,
            }

        owner_alive = is_same_process(meta.get("owner_pid"), meta.get("owner_start_time"))
        if owner_alive and meta.get("finished_at") is None:
            return {
                "job_id": job_id,
                "thread_id": meta.get("thread_id"),
                "state": "running",
                "terminated": False,
                "persisted": False,
                "error": "Owner process is still alive; skipped orphan state overwrite.",
            }

        persisted = False
        persist_error: str | None = None
        if meta.get("finished_at") is not None:
            disk_meta: dict[str, Any] | None = None
            try:
                with open_job_dir_fd(self._root_ref(), job_id, "codex") as dir_fd:
                    if dir_fd is not None:
                        raw_disk = read_artifact_text(dir_fd, "meta.json")
                        if raw_disk:
                            parsed = json.loads(raw_disk)
                            if isinstance(parsed, dict):
                                disk_meta = parsed
            except (OSError, json.JSONDecodeError, ValueError, RecursionError):
                pass
            if disk_meta is not None:
                meta = disk_meta
                if meta.get("state") not in TERMINAL_STATES:
                    meta["state"] = "cancelled"
            else:
                meta = dict(meta)
                meta["state"] = "cancelled"
                meta["error"] = None
            meta["terminated"] = True
            meta["idle_sec"] = 0.0
        else:
            meta["state"] = "cancelled"
            meta["terminated"] = True
            meta["finished_at"] = time.time()
            meta["idle_sec"] = 0.0
            meta["error"] = "Orphaned job cancelled by caller. Thread preserved if thread_id was recorded."
        try:
            with open_job_dir_fd(self._root_ref(), job_id, "codex") as dir_fd:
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
            "thread_id": meta.get("thread_id"),
            "state": meta["state"],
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
        """Cancel a running or verified orphaned job cleanly while preserving its thread_id."""
        validate_job_id(job_id, "codex")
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
            term_val = meta.get("terminated")
            is_terminated = (
                bool(term_val)
                if term_val is not None
                else (meta.get("state") in TERMINAL_STATES)
            )
            return {
                "job_id": job_id,
                "state": meta["state"],
                "terminated": is_terminated,
                "message": "Job is not running in this server instance.",
            }

        if job.done_event.is_set() and job.state in TERMINAL_STATES:
            if job.terminated:
                self._maybe_retry_terminal_persist(job)
                return {
                    "job_id": job_id,
                    "state": job.state,
                    "terminated": True,
                    "message": f"Job already finished with state '{job.state}'.",
                }
            # Surviving descendant left terminated=False: retry pidfd-verified group cleanup
            pgid = job.pid or 0
            outcome, remaining = await terminate_verified_orphan_group(
                pgid,
                job.proc_start_time,
                job_id=job.job_id,
                state_id=self._state_id,
                grace_sec=self.cancel_grace_sec,
            )
            if outcome in ("terminated", "already_exited"):
                job.terminated = True
                try:
                    job.persist(force=True)
                    job.persisted_terminal = True
                    if job.active_replays == 0 and (
                        not job.telemetry.final_text or job.final_text_saved
                    ):
                        job.close_dir_fd()
                except OSError:
                    job.persisted_terminal = False
                self._evict_old_terminal_jobs()
                return {
                    "job_id": job.job_id,
                    "thread_id": job.thread_id,
                    "state": job.state,
                    "terminated": True,
                    "message": "Cleaned up surviving child process group.",
                }
            if outcome == "still_alive":
                return {
                    "job_id": job.job_id,
                    "thread_id": job.thread_id,
                    "state": "orphaned",
                    "terminated": False,
                    "remaining_pids": remaining,
                    "error": f"Failed to terminate verified surviving PIDs: {remaining}",
                }
            return {
                "job_id": job.job_id,
                "thread_id": job.thread_id,
                "state": "orphaned_unverified",
                "terminated": False,
                "remaining_pids": remaining,
                "error": f"Unverified group members remain alive in pgid={pgid}: {remaining}; refusing automatic signals.",
            }

        # If process group already exited & drained (e.g. post-exit replay in flight), never
        # signal the retired PGID and never clobber an exit_code==0 run to "cancelled".
        if job.terminated:
            await job.done_event.wait()
            return {
                "job_id": job.job_id,
                "thread_id": job.thread_id,
                "state": job.state,
                "terminated": job.terminated,
                "elapsed_sec": round(max(0.0, (job.finished_at or time.time()) - job.started_at), 1),
            }

        if job.state == "running" and job.exit_code is None:
            job.state = "cancelled"
            job.error = "Cancelled by caller. Thread preserved if thread_id was recorded."
            try:
                job.persist(force=True)
            except OSError:
                pass

        term_task = self._ensure_terminate_task(job)
        await asyncio.shield(term_task)
        await job.done_event.wait()
        return {
            "job_id": job.job_id,
            "thread_id": job.thread_id,
            "state": job.state,
            "terminated": job.terminated,
            "elapsed_sec": round(max(0.0, (job.finished_at or time.time()) - job.started_at), 1),
        }

    async def shutdown(self) -> None:
        """Terminate all active/unterminated jobs, drain launches & replays, and release resources."""
        self._shutting_down = True
        await self._launches_drained.wait()

        for _ in range(3):
            active = [
                j
                for j in self._jobs.values()
                if (j.supervisor_task is not None and not j.supervisor_task.done())
                or (j.terminate_task is not None and not j.terminate_task.done())
                or (not j.terminated)
            ]
            orphan_tasks = [t for t in self._orphan_cancel_tasks.values() if not t.done()]
            if not active and not orphan_tasks:
                break
            term_tasks: list[asyncio.Task[Any]] = []
            for job in active:
                if job.state == "running" and not job.terminated and job.exit_code is None:
                    job.state = "cancelled"
                    job.error = "MCP server shut down while job was running."
                    try:
                        job.persist(force=True)
                    except OSError:
                        pass
                if not job.terminated:
                    term_tasks.append(self._ensure_terminate_task(job))

            if term_tasks or orphan_tasks:
                await asyncio.gather(*term_tasks, *orphan_tasks, return_exceptions=True)
            sup_tasks = [
                j.supervisor_task
                for j in active
                if j.supervisor_task is not None and not j.supervisor_task.done()
            ]
            if sup_tasks:
                await asyncio.gather(*sup_tasks, return_exceptions=True)
            for job in active:
                if not job.terminated and job.done_event.is_set() and job.pid:
                    alive = (
                        bool(find_live_group_pids(job.pid, job.proc_start_time))
                        if (job.proc_start_time is not None and has_linux_proc())
                        else has_live_group_members(job.pid)
                    )
                    if not alive:
                        job.terminated = True
                        try:
                            job.persist(force=True)
                            job.persisted_terminal = True
                        except OSError:
                            pass
            if not any(
                (j.supervisor_task is not None and not j.supervisor_task.done())
                or (j.terminate_task is not None and not j.terminate_task.done())
                for j in self._jobs.values()
            ) and not any(not t.done() for t in self._orphan_cancel_tasks.values()):
                break

        while self._active_replay_threads:
            pending_threads = list(self._active_replay_threads)
            await asyncio.gather(
                *(asyncio.shield(f) for f in pending_threads), return_exceptions=True
            )
        for job in list(self._jobs.values()):
            self._maybe_retry_terminal_persist(job)
        for job in list(self._jobs.values()):
            job.close_dir_fd()
        self._reservations.close()
        self._close_state_root_fd()
