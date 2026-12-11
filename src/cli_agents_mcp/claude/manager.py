"""Async subprocess lifecycle, idle-liveness watchdog, and durable job state for Claude Code CLI."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import sys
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
    read_artifact_text,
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
from .events import ClaudeTelemetry, extract_text_from_content

VALID_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
VALID_PERMISSION_MODES = ("plan", "dontAsk", "acceptEdits", "auto", "bypassPermissions", "manual")
VALID_RESUME_MODES = ("continue", "restore", "fork")
READ_ONLY_TOOLS = "Read,Grep,Glob"
READ_ONLY_SETTINGS_JSON = '{"disableAllHooks":true}'
MANAGED_NO_MCP_DISALLOWED_TOOLS = "mcp__*,ReadMcpResourceTool,ListMcpResourcesTool"
MANAGED_MCP_CONFIG_PATHS = (
    Path("/etc/claude-code/managed-mcp.json"),
    Path("/Library/Application Support/ClaudeCode/managed-mcp.json"),
)
DEFAULT_RESTORE_PROMPT = "Continue from where the previous turn was interrupted."
SAFE_ENV_MODEL_KEYS = (
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
)
CLAUDE_SESSION_NEEDLES = (b'"session_id"',)
CLAUDE_RESULT_NEEDLES = (b'"type":"result"', b'"type": "result"')
CLAUDE_ASSISTANT_NEEDLES = (b'"type":"assistant"', b'"type": "assistant"')
CLAUDE_TEXT_NEEDLES = CLAUDE_RESULT_NEEDLES + CLAUDE_ASSISTANT_NEEDLES
CLAUDE_SUBAGENT_NEEDLES = (b'"parent_tool_use_id":"', b'"parent_tool_use_id": "')
ACTIVE_OR_ORPHAN_STATES = ("running", "orphaned", "orphaned_unverified")
_PERMANENT_OPEN_ERRNOS = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EISDIR, errno.ENXIO)


def _has_managed_mcp_config() -> bool:
    """Return True when an enterprise managed-mcp.json exists (where --strict-mcp-config errors)."""
    paths = MANAGED_MCP_CONFIG_PATHS if sys.platform == "darwin" else MANAGED_MCP_CONFIG_PATHS[:1]
    for p in paths:
        try:
            if p.is_file():
                return True
        except OSError:
            continue
    return False


def _classify_claude_oversized_prefix(prefix: bytes) -> str | None:
    """Classify an oversized Claude JSONL header as 'result', top-level 'assistant', or None."""
    if any(n in prefix for n in CLAUDE_RESULT_NEEDLES):
        return "result"
    if any(n in prefix for n in CLAUDE_ASSISTANT_NEEDLES):
        if any(s in prefix for s in CLAUDE_SUBAGENT_NEEDLES):
            return None
        return "assistant"
    return None


def _claude_replay_header_matches(header: bytes) -> bool:
    """Match result and top-level assistant JSONL records while skipping stream_event/user/system."""
    if any(n in header for n in CLAUDE_RESULT_NEEDLES):
        return True
    if any(n in header for n in CLAUDE_ASSISTANT_NEEDLES):
        return not any(s in header for s in CLAUDE_SUBAGENT_NEEDLES)
    return False


def _recover_session_id_from_events_fd(
    dir_fd: int,
    *,
    expected_ident: tuple[int, int] | None = None,
) -> str | None:
    """Recover session_id from events.jsonl inside a validated job dir_fd in bounded memory."""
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
    last_sid: str | None = None
    with fobj:
        for ev in iter_matching_jsonl_file(
            fobj, CLAUDE_SESSION_NEEDLES, max_line_bytes=MAX_REPLAY_MATCH_LINE_BYTES
        ):
            sid = ev.get("session_id")
            if isinstance(sid, str) and sid and (
                last_sid is None or ev.get("type") in ("system", "result")
            ):
                last_sid = sanitize_utf8_text(sid)
    return last_sid


def _recover_text_from_claude_events_open_file(fobj: IO[bytes]) -> tuple[str, bool, bool, bool]:
    """Recover final assistant/result text from an owned events.jsonl file in bounded memory.

    Returns (last_text, skipped_result_after_last, skipped_assistant_after_last, read_error).
    """
    last_text = ""
    skipped_result_after_last = False
    skipped_assistant_after_last = False
    read_error = False

    def on_oversized_match(prefix: bytes) -> None:
        nonlocal skipped_result_after_last, skipped_assistant_after_last
        kind = _classify_claude_oversized_prefix(prefix)
        if kind == "result":
            skipped_result_after_last = True
        elif kind == "assistant":
            skipped_assistant_after_last = True

    def on_read_error(_exc: OSError) -> None:
        nonlocal read_error
        read_error = True

    for ev in iter_matching_jsonl_file(
        fobj,
        CLAUDE_TEXT_NEEDLES,
        max_line_bytes=MAX_REPLAY_MATCH_LINE_BYTES,
        header_filter=_claude_replay_header_matches,
        oversized_match_needles=CLAUDE_TEXT_NEEDLES,
        oversized_exclude_needles=CLAUDE_SUBAGENT_NEEDLES,
        oversized_exclude_header_guard=lambda p: any(n in p for n in CLAUDE_RESULT_NEEDLES),
        on_oversized_match=on_oversized_match,
        on_read_error=on_read_error,
    ):
        ev_type = ev.get("type")
        if ev_type == "result":
            subtype = str(ev.get("subtype") or "")
            is_err = bool(ev.get("is_error")) or subtype.startswith("error_")
            res_text = ev.get("result")
            if not is_err and isinstance(res_text, str) and res_text.strip():
                last_text = sanitize_utf8_text(res_text).strip()
                skipped_result_after_last = False
                skipped_assistant_after_last = False
        elif ev_type == "assistant" and ev.get("parent_tool_use_id") is None:
            msg = ev.get("message")
            if isinstance(msg, dict):
                txt = extract_text_from_content(msg.get("content"))
                if txt:
                    last_text = txt
                    skipped_assistant_after_last = False
    if read_error:
        return "", skipped_result_after_last, skipped_assistant_after_last, True
    return last_text, skipped_result_after_last, skipped_assistant_after_last, False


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

    validate_job_id(job_id, "claude")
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


def _recover_text_from_claude_events_worker(
    state_root: int | Path,
    job_id: str,
    cancelled: list[bool],
    pinned_dir_fd: int | None = None,
    expected_ident: tuple[int, int] | None = None,
    min_size: int | None = None,
) -> tuple[str, bool, bool, bool, bool, tuple[int, int] | None]:
    """Open events.jsonl only once executing in the worker thread (zero FDs held while queued).

    Returns (text, skipped_result, skipped_assistant, read_err, transient_err, read_ident).
    """
    if cancelled[0]:
        return "", False, False, False, False, None
    ev_fd, open_transient = _open_events_for_replay(state_root, job_id, pinned_dir_fd)
    if ev_fd is None:
        if open_transient:
            return "", False, False, True, True, None
        expected_present = expected_ident is not None or (min_size is not None and min_size != 0)
        return "", False, False, expected_present, False, None
    read_ident: tuple[int, int] | None = None
    try:
        st = os.fstat(ev_fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(ev_fd)
            return "", False, False, True, False, None
        read_ident = (st.st_dev, st.st_ino)
        if expected_ident is not None and read_ident != expected_ident:
            os.close(ev_fd)
            return "", False, False, True, False, None
        if min_size is not None and (min_size < 0 or st.st_size < min_size):
            os.close(ev_fd)
            return "", False, False, True, False, None
    except OSError as exc:
        try:
            os.close(ev_fd)
        except OSError:
            pass
        is_transient = exc.errno not in _PERMANENT_OPEN_ERRNOS
        return "", False, False, True, is_transient, None
    try:
        fobj = os.fdopen(ev_fd, "rb")
    except BaseException:
        try:
            os.close(ev_fd)
        except OSError:
            pass
        raise
    text, skipped_res, skipped_asst, read_err = _recover_text_from_claude_events_open_file(fobj)
    return text, skipped_res, skipped_asst, read_err, read_err, read_ident


@dataclass
class ClaudeJob:
    job_id: str
    state_root: int | Path
    job_dir: Path
    cwd: str
    requested_model: str | None
    requested_effort: str | None
    read_only: bool
    permission_mode: str
    tools: str | None
    allowed_tools: str | None
    no_mcp: bool
    max_budget_usd: float | None
    add_dirs: list[str] | None
    idle_timeout_sec: int
    worktree: bool | str = False
    session_id: str | None = None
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
    telemetry: ClaudeTelemetry = field(default_factory=ClaudeTelemetry)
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
            "session_id": self.session_id or self.telemetry.session_id,
            "state": self.state,
            "terminated": self.terminated,
            "pid": self.pid,
            "proc_start_time": self.proc_start_time,
            "launch_provenance": "env",
            "cwd": self.cwd,
            "requested_model": self.requested_model,
            "requested_effort": self.requested_effort,
            "read_only": self.read_only,
            "permission_mode": self.permission_mode,
            "tools": self.tools,
            "allowed_tools": self.allowed_tools,
            "no_mcp": self.no_mcp,
            "max_budget_usd": self.max_budget_usd,
            "add_dirs": self.add_dirs,
            "worktree": self.worktree,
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
        with open_job_dir_fd(self.state_root, self.job_id, "claude") as dir_fd:
            if dir_fd is None:
                raise OSError(f"Validated job directory unavailable: {self.job_dir}")
            atomic_write_artifact_json(dir_fd, "meta.json", self.to_meta(now))


class ClaudeJobManager:
    """Manages async `claude -p --output-format stream-json` subprocesses and durable job state."""

    def __init__(
        self,
        state_dir: Path | str | None = None,
        claude_bin: str | None = None,
        claude_config_dir: Path | str | None = None,
        watchdog_interval_sec: float = 2.0,
        cancel_grace_sec: float = 5.0,
        reader_eof_grace_sec: float = 2.0,
    ) -> None:
        default_dir = Path(
            os.environ.get(
                "CLAUDE_MCP_STATE_DIR",
                Path.home() / ".cache" / "cli-agents-mcp" / "claude",
            )
        )
        self.state_dir = (Path(state_dir) if state_dir is not None else default_dir).expanduser().resolve()
        self._state_root_fd: int | None = open_state_root_fd(self.state_dir)
        self._state_id: str | None = state_id_from_fd(self._state_root_fd)
        self._explicit_claude_bin = claude_bin
        self._claude_config_dir = (
            Path(claude_config_dir).expanduser().resolve()
            if claude_config_dir is not None
            else Path(
                os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")
            ).expanduser().resolve()
        )
        self.watchdog_interval_sec = watchdog_interval_sec
        self.cancel_grace_sec = cancel_grace_sec
        self.reader_eof_grace_sec = reader_eof_grace_sec
        self._jobs: dict[str, ClaudeJob] = {}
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
        job: ClaudeJob | None = None,
        pinned_dir_fd: int | None = None,
        expected_ident: tuple[int, int] | None = None,
        min_size: int | None = None,
        allow_during_shutdown: bool = False,
    ) -> tuple[str, bool, bool, bool, bool, tuple[int, int] | None]:
        if self._shutting_down and not allow_during_shutdown:
            raise RuntimeError("ClaudeJobManager is shutting down; refusing new replay.")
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

        def _run_worker() -> tuple[str, bool, bool, bool, bool, tuple[int, int] | None]:
            started[0] = True
            try:
                return _recover_text_from_claude_events_worker(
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

        task: asyncio.Task[tuple[str, bool, bool, bool, bool, tuple[int, int] | None]] = (
            asyncio.create_task(asyncio.to_thread(_run_worker))
        )

        def _on_task_done(
            t: asyncio.Task[tuple[str, bool, bool, bool, bool, tuple[int, int] | None]],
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

    def _maybe_retry_terminal_persist(self, job: ClaudeJob) -> None:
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
                    with open_job_dir_fd(self._root_ref(), job.job_id, "claude") as dir_fd:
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
        return [name for name in entries if name.startswith("claude-") and JOB_ID_RE.match(name)]

    def _create_job_dir(self, job_id: str) -> tuple[Path, int]:
        validate_job_id(job_id, "claude")
        root_fd = self._state_root_fd
        owned_root = False
        if root_fd is None:
            root_fd = open_state_root_fd(self.state_dir)
            owned_root = True
        job_fd: int | None = None
        try:
            job_fd = create_private_subdir_at(root_fd, job_id, exist_ok=False)
            ret_fd = job_fd
            job_fd = None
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

    def _find_active_job_for_session(self, session_id: str) -> tuple[str, str] | None:
        """Check in-memory and pinned disk jobs for any live or orphaned job sharing session_id."""
        for jid, job in self._jobs.items():
            sid = job.session_id or job.telemetry.session_id
            if sid == session_id and (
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
            sid = meta.get("session_id") or meta.get("telemetry", {}).get("session_id")
            if not sid:
                with open_job_dir_fd(self._root_ref(), jid, "claude") as dir_fd:
                    if dir_fd is not None:
                        sid = _recover_session_id_from_events_fd(
                            dir_fd,
                            expected_ident=parse_events_ident(meta.get("events_ident")),
                        )
            if str(sid or "") == session_id:
                return jid, str(meta.get("state"))
        return None

    def _claude_bin(self) -> str:
        return resolve_binary(
            "claude",
            explicit=self._explicit_claude_bin,
            env_var="CLAUDE_BIN",
            fallback_paths=(
                Path.home() / ".local" / "share" / "mise" / "installs" / "node" / "latest" / "bin" / "claude",
                Path.home() / ".local" / "bin" / "claude",
            ),
        )

    def _child_env(
        self,
        claude_bin: str,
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
        env = build_child_env(binary_bin_dirs(claude_bin), extra_env=extra or None)
        # Only called after guard_call_chain_env("claude") succeeded; strip Claude's own nested
        # markers so authorized non-cyclic callers (e.g. omp -> claude) are not falsely blocked.
        env.pop("CLAUDECODE", None)
        env.pop("CLAUDE_CODE_ENTRYPOINT", None)
        return env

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

    def list_models(self) -> dict[str, Any]:
        """Return safe non-secret Claude model defaults/aliases, effort levels, and permission modes."""
        configured: dict[str, Any] = {}
        settings_path = self._claude_config_dir / "settings.json"
        if settings_path.is_file():
            try:
                data = json.loads(settings_path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError, ValueError, RecursionError):
                data = None
            if isinstance(data, dict):
                if isinstance(data.get("model"), str) and data["model"].strip():
                    configured["model"] = data["model"].strip()
                raw_env = data.get("env")
                if isinstance(raw_env, dict):
                    for key in SAFE_ENV_MODEL_KEYS:
                        val = raw_env.get(key)
                        if isinstance(val, str) and val.strip():
                            configured[key] = val.strip()
        for key in SAFE_ENV_MODEL_KEYS:
            if key not in configured:
                val = os.environ.get(key)
                if val and val.strip():
                    configured[key] = val.strip()

        return {
            "configured": configured,
            "aliases": ["sonnet", "opus", "haiku"],
            "valid_effort_levels": list(VALID_EFFORT_LEVELS),
            "valid_permission_modes": list(VALID_PERMISSION_MODES),
        }

    def _validate_common(
        self,
        *,
        cwd: str,
        effort: str | None,
        read_only: bool,
        permission_mode: str,
        tools: str | None,
        allowed_tools: str | None,
        max_budget_usd: float | None,
        add_dirs: list[str] | None,
        worktree: bool | str,
        idle_timeout_sec: int,
    ) -> tuple[Path, list[str] | None, bool | str]:
        cwd_path = Path(cwd).expanduser().resolve()
        if not cwd_path.is_dir():
            raise ValueError(f"cwd does not exist or is not a directory: {cwd}")
        if effort is not None and effort not in VALID_EFFORT_LEVELS:
            raise ValueError(
                f"Invalid effort '{effort}'. Valid: {', '.join(VALID_EFFORT_LEVELS)}"
            )
        if permission_mode not in VALID_PERMISSION_MODES:
            raise ValueError(
                f"Invalid permission_mode '{permission_mode}'. Valid: {', '.join(VALID_PERMISSION_MODES)}"
            )
        if read_only:
            if tools is not None:
                raise ValueError("Specify either read_only=True or explicit tools, not both.")
            if allowed_tools:
                raise ValueError("Specify either read_only=True or allowed_tools, not both.")
            if permission_mode not in ("acceptEdits", "plan"):
                raise ValueError(
                    "read_only=True enforces permission_mode='plan'; omit permission_mode or set 'plan'."
                )
        if max_budget_usd is not None and max_budget_usd <= 0:
            raise ValueError("max_budget_usd must be > 0.")
        if idle_timeout_sec < 0:
            raise ValueError("idle_timeout_sec must be >= 0 (0 disables idle kill).")

        norm_add_dirs: list[str] | None = None
        if add_dirs:
            norm_add_dirs = []
            for raw_dir in add_dirs:
                if not isinstance(raw_dir, str) or not raw_dir.strip():
                    raise ValueError("add_dirs entries must be non-empty directory paths.")
                raw_p = Path(raw_dir.strip()).expanduser()
                resolved = raw_p.resolve() if raw_p.is_absolute() else (cwd_path / raw_p).resolve()
                if not resolved.is_dir():
                    raise ValueError(f"add_dir does not exist or is not a directory: {raw_dir}")
                norm_add_dirs.append(str(resolved))

        norm_worktree: bool | str = False
        if isinstance(worktree, bool):
            norm_worktree = worktree
        elif isinstance(worktree, str):
            wt = worktree.strip()
            if not wt or wt.startswith("-"):
                raise ValueError("worktree name must be non-empty and must not start with '-'.")
            norm_worktree = wt
        else:
            raise ValueError("worktree must be a bool or non-empty string.")

        return cwd_path, norm_add_dirs, norm_worktree

    def _build_claude_argv(
        self,
        *,
        claude_bin: str,
        session_id: str | None = None,
        resume_mode: str | None = None,
        model: str | None = None,
        effort: str | None = None,
        read_only: bool = False,
        permission_mode: str = "acceptEdits",
        tools: str | None = None,
        allowed_tools: str | None = None,
        no_mcp: bool = False,
        max_budget_usd: float | None = None,
        add_dirs: list[str] | None = None,
        worktree: bool | str = False,
    ) -> list[str]:
        argv = [
            claude_bin,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--permission-prompts",
            "none",
        ]
        if resume_mode in ("continue", "restore") and session_id:
            argv.extend(["--resume", session_id])
        elif resume_mode == "fork" and session_id:
            argv.extend(["--resume", session_id, "--fork-session"])

        if model:
            argv.extend(["--model", model])
        if effort:
            argv.extend(["--effort", effort])
        if max_budget_usd is not None:
            argv.extend(["--max-budget-usd", str(max_budget_usd)])

        if read_only:
            argv.extend(
                [
                    "--permission-mode",
                    "plan",
                    "--tools",
                    READ_ONLY_TOOLS,
                    "--settings",
                    READ_ONLY_SETTINGS_JSON,
                ]
            )
            if _has_managed_mcp_config():
                argv.extend(["--disallowed-tools", MANAGED_NO_MCP_DISALLOWED_TOOLS])
            else:
                argv.append("--strict-mcp-config")
        else:
            argv.extend(["--permission-mode", permission_mode])
            if tools is not None:
                argv.extend(["--tools", tools])
            if allowed_tools:
                argv.extend(["--allowedTools", allowed_tools])
            if no_mcp:
                if _has_managed_mcp_config():
                    argv.extend(["--disallowed-tools", MANAGED_NO_MCP_DISALLOWED_TOOLS])
                else:
                    argv.append("--strict-mcp-config")

        if add_dirs:
            for d in add_dirs:
                argv.extend(["--add-dir", d])

        if isinstance(worktree, str):
            argv.extend(["--worktree", worktree])
        elif worktree is True:
            argv.append("--worktree")
        return argv

    async def start(
        self,
        *,
        prompt: str,
        cwd: str,
        model: str | None = None,
        effort: str | None = None,
        read_only: bool = False,
        permission_mode: str = "acceptEdits",
        tools: str | None = None,
        allowed_tools: str | None = None,
        no_mcp: bool = False,
        max_budget_usd: float | None = None,
        add_dirs: list[str] | None = None,
        worktree: bool | str = False,
        idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        """Spawn a non-blocking `claude -p --output-format stream-json` job and return its handle."""
        if self._shutting_down:
            raise RuntimeError("ClaudeJobManager is shutting down; refusing new jobs.")
        call_chain_env = guard_call_chain_env("claude")
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty.")
        cwd_path, norm_add_dirs, norm_worktree = self._validate_common(
            cwd=cwd,
            effort=effort,
            read_only=read_only,
            permission_mode=permission_mode,
            tools=tools,
            allowed_tools=allowed_tools,
            max_budget_usd=max_budget_usd,
            add_dirs=add_dirs,
            worktree=worktree,
            idle_timeout_sec=idle_timeout_sec,
        )

        eff_perm = "plan" if read_only else permission_mode
        claude_bin = self._claude_bin()
        job_id = f"claude-{uuid.uuid4().hex[:16]}"
        job_dir_fd: int | None = None
        try:
            job_dir, job_dir_fd = self._create_job_dir(job_id)
            argv = self._build_claude_argv(
                claude_bin=claude_bin,
                model=model,
                effort=effort,
                read_only=read_only,
                permission_mode=eff_perm,
                tools=tools,
                allowed_tools=allowed_tools,
                no_mcp=no_mcp,
                max_budget_usd=max_budget_usd,
                add_dirs=norm_add_dirs,
                worktree=norm_worktree,
            )
        except BaseException:
            if job_dir_fd is not None:
                try:
                    os.close(job_dir_fd)
                except OSError:
                    pass
            raise

        return await self._launch_job(
            claude_bin=claude_bin,
            argv=argv,
            prompt=prompt,
            job_id=job_id,
            session_id=None,
            job_dir=job_dir,
            job_dir_fd=job_dir_fd,
            cwd=str(cwd_path),
            model=model,
            effort=effort,
            read_only=read_only,
            permission_mode=eff_perm,
            tools=tools,
            allowed_tools=allowed_tools,
            no_mcp=no_mcp,
            max_budget_usd=max_budget_usd,
            add_dirs=norm_add_dirs,
            worktree=norm_worktree,
            idle_timeout_sec=idle_timeout_sec,
            call_chain_env=call_chain_env,
        )

    async def resume(
        self,
        *,
        job_id: str,
        prompt: str | None = None,
        mode: str = "continue",
        model: str | None = None,
        effort: str | None = None,
        max_budget_usd: float | None = None,
        idle_timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        """Continue, restore, or fork a prior Claude Code session via `--resume`."""
        if self._shutting_down:
            raise RuntimeError("ClaudeJobManager is shutting down; refusing resume.")
        call_chain_env = guard_call_chain_env("claude")
        if mode not in VALID_RESUME_MODES:
            raise ValueError(f"mode must be one of {', '.join(VALID_RESUME_MODES)}.")
        if mode in ("continue", "fork") and (not prompt or not prompt.strip()):
            raise ValueError(f"mode='{mode}' requires a non-empty prompt.")
        eff_prompt = prompt if (prompt and prompt.strip()) else DEFAULT_RESTORE_PROMPT

        prior = self._load_job_meta(job_id)
        if prior is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if prior.get("state") in ACTIVE_OR_ORPHAN_STATES:
            raise ValueError(
                f"Job '{job_id}' is '{prior.get('state')}'; wait or cancel before resuming."
            )

        prior_session_id = prior.get("session_id") or prior.get("telemetry", {}).get("session_id")
        if not prior_session_id:
            with open_job_dir_fd(self._root_ref(), job_id, "claude") as dir_fd:
                if dir_fd is not None:
                    prior_session_id = _recover_session_id_from_events_fd(
                        dir_fd,
                        expected_ident=parse_events_ident(prior.get("events_ident")),
                    )
        if not prior_session_id or not isinstance(prior_session_id, str):
            raise ValueError(f"Job '{job_id}' has no recorded session_id to resume.")

        eff_cwd = str(prior["cwd"])
        eff_model = model if model is not None else prior.get("requested_model")
        eff_effort = effort if effort is not None else prior.get("requested_effort")
        eff_read_only = bool(prior.get("read_only", False))
        eff_perm = "plan" if eff_read_only else str(prior.get("permission_mode") or "acceptEdits")
        eff_tools = prior.get("tools")
        eff_allowed_tools = prior.get("allowed_tools")
        eff_no_mcp = bool(prior.get("no_mcp", False))
        eff_budget = max_budget_usd if max_budget_usd is not None else prior.get("max_budget_usd")
        raw_add_dirs = prior.get("add_dirs")
        eff_add_dirs = (
            [str(d) for d in raw_add_dirs] if isinstance(raw_add_dirs, list) and raw_add_dirs else None
        )
        prior_worktree = prior.get("worktree", False)
        fork_worktree = bool(mode == "fork" and prior_worktree)
        stored_worktree: bool | str = True if fork_worktree else (
            prior_worktree if isinstance(prior_worktree, (bool, str)) else False
        )
        eff_idle = (
            idle_timeout_sec
            if idle_timeout_sec is not None
            else int(prior.get("idle_timeout_sec", DEFAULT_IDLE_TIMEOUT_SEC))
        )

        cwd_path, norm_add_dirs, _ = self._validate_common(
            cwd=eff_cwd,
            effort=eff_effort,
            read_only=eff_read_only,
            permission_mode=eff_perm,
            tools=eff_tools,
            allowed_tools=eff_allowed_tools,
            max_budget_usd=eff_budget,
            add_dirs=eff_add_dirs,
            worktree=fork_worktree,
            idle_timeout_sec=eff_idle,
        )

        # Acquire cross-process flock BEFORE any await so neither same-server nor multi-server calls can race.
        if not self._reservations.try_acquire(prior_session_id):
            raise ValueError(
                f"Session '{prior_session_id}' already has an active job; wait or cancel it first."
            )

        job_dir_fd: int | None = None
        try:
            conflict = self._find_active_job_for_session(prior_session_id)
            if conflict is not None:
                raise ValueError(
                    f"Session '{prior_session_id}' already has an active or orphaned job "
                    f"'{conflict[0]}' (state='{conflict[1]}'); wait or cancel it first."
                )
            claude_bin = self._claude_bin()
            new_job_id = f"claude-{uuid.uuid4().hex[:16]}"
            new_job_dir, job_dir_fd = self._create_job_dir(new_job_id)
            argv = self._build_claude_argv(
                claude_bin=claude_bin,
                session_id=prior_session_id,
                resume_mode=mode,
                model=eff_model,
                effort=eff_effort,
                read_only=eff_read_only,
                permission_mode=eff_perm,
                tools=eff_tools,
                allowed_tools=eff_allowed_tools,
                no_mcp=eff_no_mcp,
                max_budget_usd=eff_budget,
                add_dirs=norm_add_dirs,
                worktree=fork_worktree,
            )
        except BaseException:
            if job_dir_fd is not None:
                try:
                    os.close(job_dir_fd)
                except OSError:
                    pass
            self._reservations.release(prior_session_id)
            raise

        is_fork = mode == "fork"
        return await self._launch_job(
            claude_bin=claude_bin,
            argv=argv,
            prompt=eff_prompt,
            job_id=new_job_id,
            session_id=None if is_fork else prior_session_id,
            job_dir=new_job_dir,
            job_dir_fd=job_dir_fd,
            cwd=str(cwd_path),
            model=eff_model,
            effort=eff_effort,
            read_only=eff_read_only,
            permission_mode=eff_perm,
            tools=eff_tools,
            allowed_tools=eff_allowed_tools,
            no_mcp=eff_no_mcp,
            max_budget_usd=eff_budget,
            add_dirs=norm_add_dirs,
            worktree=stored_worktree,
            idle_timeout_sec=eff_idle,
            parent_job_id=job_id,
            call_chain_env=call_chain_env,
            initial_reservation_key=prior_session_id,
            release_initial_on_new_session=is_fork,
        )

    async def _launch_job(
        self,
        *,
        claude_bin: str,
        argv: list[str],
        prompt: str | None,
        job_id: str,
        session_id: str | None,
        job_dir: Path,
        job_dir_fd: int | None = None,
        cwd: str,
        model: str | None,
        effort: str | None,
        read_only: bool,
        permission_mode: str,
        tools: str | None,
        allowed_tools: str | None,
        no_mcp: bool,
        max_budget_usd: float | None,
        add_dirs: list[str] | None,
        idle_timeout_sec: int,
        worktree: bool | str = False,
        parent_job_id: str | None = None,
        call_chain_env: dict[str, str] | None = None,
        initial_reservation_key: str | None = None,
        release_initial_on_new_session: bool = False,
    ) -> dict[str, Any]:
        self._inflight_launches += 1
        self._launches_drained.clear()
        proc: asyncio.subprocess.Process | None = None
        proc_start_time: int | None = None
        job: ClaudeJob | None = None
        try:
            if self._shutting_down:
                raise RuntimeError("ClaudeJobManager is shutting down; refusing launch.")
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                stdin=asyncio.subprocess.PIPE if prompt is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._child_env(claude_bin, job_id=job_id, call_chain_env=call_chain_env),
                start_new_session=True,
                limit=DEFAULT_STREAM_LIMIT,
            )
            proc_start_time = get_proc_start_time(proc.pid)
            if self._shutting_down:
                raise RuntimeError("ClaudeJobManager is shutting down; terminating newly spawned job.")
            now = time.time()
            now_mono = time.monotonic()
            job = ClaudeJob(
                job_id=job_id,
                parent_job_id=parent_job_id,
                session_id=session_id,
                state_root=self._root_ref(),
                job_dir=job_dir,
                job_dir_fd=job_dir_fd,
                cwd=cwd,
                requested_model=model,
                requested_effort=effort,
                read_only=read_only,
                permission_mode=permission_mode,
                tools=tools,
                allowed_tools=allowed_tools,
                no_mcp=no_mcp,
                max_budget_usd=max_budget_usd,
                add_dirs=add_dirs,
                worktree=worktree,
                idle_timeout_sec=idle_timeout_sec,
                pid=proc.pid,
                proc_start_time=proc_start_time,
                started_at=now,
                last_activity_at=now,
                last_activity_mono=now_mono,
                proc=proc,
            )
            job_dir_fd = None  # Ownership transferred to ClaudeJob
            if session_id:
                job.telemetry.session_id = session_id
            self._jobs[job_id] = job
            job.persist(force=True)
            job.supervisor_task = asyncio.create_task(
                self._supervise_job(
                    job,
                    prompt=prompt,
                    initial_reservation_key=initial_reservation_key,
                    release_initial_on_new_session=release_initial_on_new_session,
                )
            )

            def _on_supervisor_done(
                _t: asyncio.Task[None],
                j: ClaudeJob = job,
                init_key: str | None = initial_reservation_key,
            ) -> None:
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
                if init_key:
                    self._reservations.release(init_key)
                if j.session_id:
                    self._reservations.release(j.session_id)
                if j.telemetry.session_id:
                    self._reservations.release(j.telemetry.session_id)
                j.done_event.set()

            job.supervisor_task.add_done_callback(_on_supervisor_done)
        except BaseException:
            self._jobs.pop(job_id, None)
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
            if initial_reservation_key:
                self._reservations.release(initial_reservation_key)
            raise
        finally:
            self._inflight_launches -= 1
            if self._inflight_launches == 0:
                self._launches_drained.set()

        return {
            "job_id": job.job_id,
            "parent_job_id": job.parent_job_id,
            "session_id": job.session_id,
            "state": job.state,
            "pid": job.pid,
            "cwd": job.cwd,
            "model": job.requested_model or "(claude default)",
            "effort": job.requested_effort or "(claude default)",
            "permission_mode": job.permission_mode,
            "read_only": job.read_only,
            "idle_timeout_sec": job.idle_timeout_sec,
            "next_step": f"Call claude_wait(job_id='{job.job_id}') to wait for completion without polling.",
        }

    def _ensure_terminate_task(self, job: ClaudeJob) -> asyncio.Task[None]:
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

    async def _supervise_job(
        self,
        job: ClaudeJob,
        *,
        prompt: str | None,
        initial_reservation_key: str | None = None,
        release_initial_on_new_session: bool = False,
    ) -> None:
        proc = job.proc
        assert proc is not None and proc.stdout is not None and proc.stderr is not None
        pgid = proc.pid
        progress_q: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue(
            maxsize=PROGRESS_QUEUE_MAXSIZE
        )
        progress_stopping = False
        oversized_result_after_final_text = False
        oversized_assistant_after_final_text = False
        reserved_sessions: set[str] = set()
        if initial_reservation_key:
            reserved_sessions.add(initial_reservation_key)

        def touch_activity() -> None:
            job.last_activity_at = time.time()
            job.last_activity_mono = time.monotonic()

        def mark_oversized(prefix: bytes) -> None:
            nonlocal oversized_result_after_final_text, oversized_assistant_after_final_text
            kind = _classify_claude_oversized_prefix(prefix)
            if kind == "result":
                oversized_result_after_final_text = True
            elif kind == "assistant":
                oversized_assistant_after_final_text = True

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
            nonlocal oversized_result_after_final_text, oversized_assistant_after_final_text
            raw_f = None
            if job.job_dir_fd is not None:
                raw_f = open_artifact_append(job.job_dir_fd, "events.jsonl")
            else:
                with open_job_dir_fd(self._root_ref(), job.job_id, "claude") as dir_fd:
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

                    ev_type = ev.get("type")
                    milestone = job.telemetry.apply_event(
                        ev, now=time.time(), started_at=job.started_at
                    )
                    if ev_type == "result":
                        subtype = str(ev.get("subtype") or "")
                        is_err = bool(ev.get("is_error")) or subtype.startswith("error_")
                        if not is_err and isinstance(ev.get("result"), str) and ev["result"].strip():
                            oversized_result_after_final_text = False
                            oversized_assistant_after_final_text = False
                    elif ev_type == "assistant" and ev.get("parent_tool_use_id") is None:
                        msg = ev.get("message")
                        if isinstance(msg, dict) and extract_text_from_content(msg.get("content")):
                            oversized_assistant_after_final_text = False

                    discovered_sid = job.telemetry.session_id
                    is_bound_sid = (
                        not release_initial_on_new_session
                        or not initial_reservation_key
                        or discovered_sid != initial_reservation_key
                    )
                    session_changed = bool(
                        discovered_sid and discovered_sid != job.session_id and is_bound_sid
                    )
                    if session_changed and discovered_sid is not None:
                        old_sid = job.session_id
                        job.session_id = discovered_sid
                        if discovered_sid not in reserved_sessions:
                            if self._reservations.try_acquire(discovered_sid):
                                reserved_sessions.add(discovered_sid)
                        if (
                            old_sid
                            and old_sid != discovered_sid
                            and old_sid in reserved_sessions
                        ):
                            self._reservations.release(old_sid)
                            reserved_sessions.discard(old_sid)
                        if (
                            release_initial_on_new_session
                            and initial_reservation_key
                            and discovered_sid != initial_reservation_key
                            and initial_reservation_key in reserved_sessions
                        ):
                            self._reservations.release(initial_reservation_key)
                            reserved_sessions.discard(initial_reservation_key)
                    if session_changed or milestone:
                        try:
                            job.persist(force=session_changed)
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
                with open_job_dir_fd(self._root_ref(), job.job_id, "claude") as dir_fd:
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
                    job.error = (
                        f"No activity for {idle_sec:.0f}s (idle_timeout_sec={job.idle_timeout_sec}). "
                        f"Session preserved; call claude_resume(job_id='{job.job_id}', mode='restore') to continue."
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
            has_live_text = bool(job.telemetry.final_text)
            if not job.spool_complete and (
                oversized_result_after_final_text
                or (oversized_assistant_after_final_text and not has_live_text)
            ):
                unrecovered_oversized = True
                permanently_unrecoverable = True
                job.telemetry.final_text = ""
            else:
                need_replay = (not has_live_text) or (
                    (oversized_result_after_final_text or oversized_assistant_after_final_text)
                    and job.spool_complete
                )
                if need_replay:
                    if job.events_ident is not None:
                        (
                            recovered,
                            skipped_res,
                            skipped_asst,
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
                            skipped_res,
                            skipped_asst,
                            replay_read_err,
                            replay_transient_err,
                        ) = (
                            "",
                            False,
                            False,
                            oversized_result_after_final_text
                            or (oversized_assistant_after_final_text and not has_live_text),
                            False,
                        )
                    if oversized_result_after_final_text and (
                        replay_read_err or skipped_res or not recovered
                    ):
                        unrecovered_oversized = True
                        if replay_transient_err:
                            job.replay_read_failed = True
                        else:
                            permanently_unrecoverable = True
                        job.telemetry.final_text = ""
                    elif oversized_assistant_after_final_text and not has_live_text and (
                        replay_read_err or skipped_asst or not recovered
                    ):
                        unrecovered_oversized = True
                        if replay_transient_err:
                            job.replay_read_failed = True
                        else:
                            permanently_unrecoverable = True
                        job.telemetry.final_text = ""
                    elif replay_read_err and not has_live_text:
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
                job.telemetry.final_text = sanitize_utf8_text(job.telemetry.final_text)
                try:
                    if job.job_dir_fd is not None:
                        atomic_write_artifact_text(job.job_dir_fd, "final.txt", job.telemetry.final_text)
                        job.final_text_ident = stat_regular_ident_at(job.job_dir_fd, "final.txt")
                    else:
                        with open_job_dir_fd(self._root_ref(), job.job_id, "claude") as dir_fd:
                            if dir_fd is None:
                                raise OSError(f"Validated job directory unavailable: {job.job_dir}")
                            atomic_write_artifact_text(dir_fd, "final.txt", job.telemetry.final_text)
                            job.final_text_ident = stat_regular_ident_at(dir_fd, "final.txt")
                    job.final_text_saved = True
                except OSError as exc:
                    job.error = job.error or f"Warning: failed to write final.txt ({exc})"

            if job.state == "running":
                subtype = job.telemetry.result_subtype or ""
                if unrecovered_oversized and exit_code == 0:
                    job.state = "failed"
                    job.error = (
                        f"Final assistant response exceeded replay limit ({MAX_REPLAY_MATCH_LINE_BYTES} bytes) "
                        f"or spool was incomplete/unreadable; inspect raw log at {job.events_path}."
                    )
                elif subtype == "error_max_budget_usd":
                    job.state = "cost_limit"
                    job.error = job.telemetry.error_message or (
                        f"Stopped by claude --max-budget-usd={job.max_budget_usd} USD."
                    )
                elif job.telemetry.is_error or subtype.startswith("error_"):
                    job.state = "failed"
                    detail = job.telemetry.error_message or (
                        " | ".join(list(job.stderr_tail)[-3:]) if job.stderr_tail else ""
                    )
                    tag = subtype or "is_error"
                    job.error = f"claude run failed ({tag})" + (f": {detail}" if detail else "")
                elif exit_code == 0:
                    job.state = "done"
                else:
                    job.state = "failed"
                    tail = " | ".join(list(job.stderr_tail)[-3:])
                    detail = job.telemetry.error_message or tail
                    job.error = f"claude exited with code {exit_code}" + (f": {detail}" if detail else "")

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
            for sid in list(reserved_sessions):
                self._reservations.release(sid)
            if job.session_id:
                self._reservations.release(job.session_id)
            if job.telemetry.session_id:
                self._reservations.release(job.telemetry.session_id)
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
                with open_job_dir_fd(self._root_ref(), job_id, "claude") as dir_fd:
                    if dir_fd is not None:
                        atomic_write_artifact_json(dir_fd, "meta.json", retained)
                        self._unpersisted_orphan_meta.pop(job_id, None)
            except OSError:
                pass
            return dict(retained)

        with open_job_dir_fd(self._root_ref(), job_id, "claude") as dir_fd:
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
                            f"Call claude_cancel(job_id='{job_id}') to terminate it."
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
                        f"Call claude_cancel(job_id='{job_id}') to terminate it."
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
                            or "Process is no longer alive (server may have restarted). Use claude_resume(mode='restore')."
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
            "session_id": meta.get("session_id"),
            "state": meta["state"],
            "exit_code": meta.get("exit_code"),
            "model": tel.get("model") or meta.get("requested_model"),
            "effort": meta.get("requested_effort"),
            "permission_mode": tel.get("permission_mode") or meta.get("permission_mode"),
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
        validate_job_id(job_id, "claude")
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
                rec, sk_res, sk_asst, r_err, r_transient, r_ident = await self._recover_events_async(
                    job.job_id,
                    job=job,
                    expected_ident=job.events_ident,
                    min_size=job.events_size,
                )
                if (
                    not r_transient
                    and not r_err
                    and not sk_res
                    and not sk_asst
                    and r_ident is not None
                    and rec
                ):
                    final_text = sanitize_utf8_text(rec)
                    source = verify_path_matches_ident(r_ident, job.events_path)
            return self._format_terminal_result(meta, final_text, source)

        meta = self._load_job_meta(job_id)
        if meta is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if meta.get("state") == "running":
            raise RuntimeError(
                f"Job '{job_id}' is still running under another server instance "
                f"(owner_pid={meta.get('owner_pid')}). Use claude_status(job_id='{job_id}') to inspect it."
            )
        if meta.get("state") == "orphaned":
            raise RuntimeError(
                f"Job '{job_id}' is orphaned (owner server exited while child group pid={meta.get('pid')} is alive). "
                f"Call claude_cancel(job_id='{job_id}') to terminate it."
            )
        if meta.get("state") == "orphaned_unverified":
            raise RuntimeError(
                f"Job '{job_id}' may still be running under legacy/unverified process group pid={meta.get('pid')} "
                f"without launch provenance. Wait for it to exit or stop it manually."
            )

        final_text = ""
        source_path: Path | None = None
        with open_job_dir_fd(self._root_ref(), job_id, "claude") as dir_fd:
            if dir_fd is not None:
                final_text = read_artifact_text(dir_fd, "final.txt")
                if final_text:
                    source_path = verify_artifact_path_matches_fd(dir_fd, "final.txt", job_dir / "final.txt")
        if not final_text and not meta.get("answer_unrecoverable"):
            expected_ev_ident = parse_events_ident(meta.get("events_ident"))
            expected_ev_size = _parse_events_size(meta.get("events_size"))
            recovered, skipped_res, skipped_asst, replay_read_err, replay_transient_err, read_ident = (
                await self._recover_events_async(
                    job_id, expected_ident=expected_ev_ident, min_size=expected_ev_size
                )
            )
            reject_skipped_asst = skipped_asst and (
                not recovered or bool(meta.get("replay_read_failed"))
            )
            if replay_transient_err or replay_read_err or skipped_res or reject_skipped_asst:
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
            elif recovered:
                final_text = sanitize_utf8_text(recovered)
                source_path = verify_path_matches_ident(read_ident, job_dir / "events.jsonl")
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
                "session_id": meta.get("session_id"),
                "state": meta["state"],
                "cwd": meta.get("cwd"),
                "model": tel.get("model") or meta.get("requested_model"),
                "effort": meta.get("requested_effort"),
                "permission_mode": tel.get("permission_mode") or meta.get("permission_mode"),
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
                "stop_reason": tel.get("stop_reason"),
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

        owner_alive = is_same_process(meta.get("owner_pid"), meta.get("owner_start_time"))
        if owner_alive and meta.get("finished_at") is None:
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
        if meta.get("finished_at") is not None:
            disk_meta: dict[str, Any] | None = None
            try:
                with open_job_dir_fd(self._root_ref(), job_id, "claude") as dir_fd:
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
            meta["error"] = "Orphaned job cancelled by caller. Session preserved for claude_resume."
        try:
            with open_job_dir_fd(self._root_ref(), job_id, "claude") as dir_fd:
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
        """Cancel a running or verified orphaned job cleanly while keeping its session for resume."""
        validate_job_id(job_id, "claude")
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
                    "session_id": job.session_id,
                    "state": job.state,
                    "terminated": True,
                    "message": "Cleaned up surviving child process group.",
                }
            if outcome == "still_alive":
                return {
                    "job_id": job.job_id,
                    "session_id": job.session_id,
                    "state": "orphaned",
                    "terminated": False,
                    "remaining_pids": remaining,
                    "error": f"Failed to terminate verified surviving PIDs: {remaining}",
                }
            return {
                "job_id": job.job_id,
                "session_id": job.session_id,
                "state": "orphaned_unverified",
                "terminated": False,
                "remaining_pids": remaining,
                "error": f"Unverified group members remain alive in pgid={pgid}: {remaining}; refusing automatic signals.",
            }

        if job.terminated:
            await job.done_event.wait()
            return {
                "job_id": job.job_id,
                "session_id": job.session_id,
                "state": job.state,
                "terminated": job.terminated,
                "elapsed_sec": round(max(0.0, (job.finished_at or time.time()) - job.started_at), 1),
            }

        if job.state == "running" and job.exit_code is None:
            job.state = "cancelled"
            job.error = "Cancelled by caller. Session preserved for claude_resume."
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
                    job.error = "MCP server shut down while job was running. Session preserved for claude_resume."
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
