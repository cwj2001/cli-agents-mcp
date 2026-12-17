"""Async subprocess lifecycle, idle-liveness watchdog, and durable job state for OpenCode CLI."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import sqlite3
import stat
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
    wait_for_models,
)
from .events import OpencodeTelemetry

VALID_RESUME_MODES = ("continue", "fork")
READ_ONLY_ALLOWED_TOOLS = ("read", "grep", "glob", "list", "ls")
READ_ONLY_PERMISSION_MAP: dict[str, Any] = {
    "*": "deny",
    "read": {
        "*": "allow",
        "*.env": "deny",
        "*.env.*": "deny",
        "*.env.example": "allow",
    },
    "grep": "allow",
    "glob": "allow",
    "list": "allow",
    "ls": "allow",
}
ACTIVE_OR_ORPHAN_STATES = ("running", "orphaned", "orphaned_unverified")
OPENCODE_SESSION_NEEDLES = (b'"sessionID"',)
OPENCODE_TEXT_NEEDLES = (b'"type":"text"', b'"type": "text"')
_STEP_START_NEEDLES = (b'"type":"step_start"', b'"type": "step_start"')
OPENCODE_NON_TEXT_NEEDLES = (
    b'"type":"tool_use"',
    b'"type": "tool_use"',
    b'"type":"reasoning"',
    b'"type": "reasoning"',
    b'"type":"step_start"',
    b'"type": "step_start"',
    b'"type":"step_finish"',
    b'"type": "step_finish"',
    b'"type":"retry"',
    b'"type": "retry"',
    b'"type":"background_wait"',
    b'"type": "background_wait"',
    b'"type":"error"',
    b'"type": "error"',
)
_PERMANENT_OPEN_ERRNOS = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EISDIR, errno.ENXIO)


def _copy_permission_map(perm_map: dict[str, Any]) -> dict[str, Any]:
    return {k: dict(v) if isinstance(v, dict) else v for k, v in perm_map.items()}


def _read_only_permission_map(*existing_cfgs: dict[str, Any]) -> dict[str, Any]:
    """Build default-deny read-only permission map while preserving existing user read/search denies."""
    merged = _copy_permission_map(READ_ONLY_PERMISSION_MAP)

    def _apply_deny(tool: str, pattern: str | None) -> None:
        if tool not in READ_ONLY_ALLOWED_TOOLS:
            return
        if pattern is None or pattern == "*":
            merged[tool] = "deny"
            return
        cur = merged.get(tool)
        if cur == "deny":
            return
        if not isinstance(cur, dict):
            cur = {"*": "allow"}
            merged[tool] = cur
        # Re-insert at end so last-match-wins keeps operator denies above earlier allow rules.
        cur.pop(pattern, None)
        cur[pattern] = "deny"

    def _harvest_block(block: Any) -> None:
        if not isinstance(block, dict):
            return
        perm = block.get("permission")
        if isinstance(perm, dict):
            for tool in READ_ONLY_ALLOWED_TOOLS:
                rule = perm.get(tool)
                if isinstance(rule, str) and rule.strip().lower() == "deny":
                    _apply_deny(tool, None)
                elif isinstance(rule, dict):
                    for pat, decision in rule.items():
                        if (
                            isinstance(pat, str)
                            and pat.strip()
                            and isinstance(decision, str)
                            and decision.strip().lower() == "deny"
                        ):
                            _apply_deny(tool, pat.strip())
        legacy = block.get("permissions")
        if isinstance(legacy, list):
            for item in legacy:
                if not isinstance(item, dict):
                    continue
                if str(item.get("effect") or "").strip().lower() != "deny":
                    continue
                tool = str(item.get("action") or "").strip().lower()
                res = item.get("resource")
                pat = res.strip() if isinstance(res, str) and res.strip() else None
                _apply_deny(tool, pat)

    for cfg in existing_cfgs:
        if not isinstance(cfg, dict):
            continue
        _harvest_block(cfg)
        for key in ("agent", "agents"):
            section = cfg.get(key)
            if isinstance(section, dict):
                _harvest_block(section.get("plan"))
    return merged


def _strip_jsonc(raw: str) -> str:
    """Strip // line comments, /* */ block comments, and trailing commas outside JSON strings."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_str = False
    esc = False
    while i < n:
        ch = raw[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
        elif ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    no_comments = "".join(out)
    res: list[str] = []
    in_str = False
    esc = False
    m = len(no_comments)
    i = 0
    while i < m:
        ch = no_comments[i]
        if in_str:
            res.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
        elif ch == '"':
            in_str = True
            res.append(ch)
            i += 1
        elif ch == ",":
            j = i + 1
            while j < m and no_comments[j] in " \t\r\n":
                j += 1
            if j < m and no_comments[j] in "}]":
                i += 1
            else:
                res.append(ch)
                i += 1
        else:
            res.append(ch)
            i += 1
    return "".join(res)


def _opencode_header_is_text(header: bytes) -> bool:
    """Return True iff header declares top-level type='text' before the 'part' object."""
    cut = header.find(b'"part"')
    scope = header[:cut] if cut != -1 else header
    return any(n in scope for n in OPENCODE_TEXT_NEEDLES)


def _opencode_replay_header_matches(header: bytes) -> bool:
    """Keep text and step boundaries; ignore tool output that embeds an event."""
    cut = header.find(b'"part"')
    scope = header[:cut] if cut != -1 else header
    if any(marker in scope for marker in _STEP_START_NEEDLES):
        return True
    if any(ex in scope for ex in OPENCODE_NON_TEXT_NEEDLES):
        return False
    if any(n in scope for n in OPENCODE_TEXT_NEEDLES):
        return True
    # Part-first serialization fallback: allow through only if "type":"text" appears in header
    return cut != -1 and any(n in header for n in OPENCODE_TEXT_NEEDLES)


def _parse_events_size(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return -1


def _recover_session_id_from_events_fd(
    dir_fd: int,
    *,
    expected_ident: tuple[int, int] | None = None,
) -> str | None:
    """Recover sessionID from events.jsonl inside a validated job dir_fd in bounded memory."""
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
            fobj, OPENCODE_SESSION_NEEDLES, max_line_bytes=MAX_REPLAY_MATCH_LINE_BYTES
        ):
            sid = ev.get("sessionID")
            if not (isinstance(sid, str) and sid.strip()):
                part = ev.get("part")
                if isinstance(part, dict):
                    sid = part.get("sessionID")
            if isinstance(sid, str) and sid.strip():
                return sanitize_utf8_text(sid.strip())
    return None


def _recover_text_from_opencode_events_open_file(fobj: IO[bytes]) -> tuple[str, bool, bool]:
    """Recover final assistant text from an owned events.jsonl file in bounded memory.

    Returns (last_text, skipped_oversized_after_last_text, read_error).
    """
    last_text = ""
    last_msg_id: str | None = None
    last_part_id: str | None = None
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
        OPENCODE_TEXT_NEEDLES + _STEP_START_NEEDLES,
        max_line_bytes=MAX_REPLAY_MATCH_LINE_BYTES,
        header_filter=_opencode_replay_header_matches,
        oversized_match_needles=OPENCODE_TEXT_NEEDLES,
        oversized_exclude_needles=OPENCODE_NON_TEXT_NEEDLES,
        oversized_exclude_header_guard=_opencode_header_is_text,
        on_oversized_match=on_oversized_match,
        on_read_error=on_read_error,
    ):
        if ev.get("type") == "step_start":
            last_text = ""
            last_msg_id = last_part_id = None
            skipped_oversized_after_last = False
            continue
        if ev.get("type") != "text":
            continue
        part = ev.get("part")
        if not isinstance(part, dict):
            continue
        txt = part.get("text")
        if not (isinstance(txt, str) and txt):
            continue
        clean = sanitize_utf8_text(txt)
        msg_id = part.get("messageID") if isinstance(part.get("messageID"), str) else None
        part_id = part.get("id") if isinstance(part.get("id"), str) else None
        if msg_id is not None and msg_id == last_msg_id:
            if part_id is not None and part_id == last_part_id:
                last_text += clean
            else:
                last_text = f"{last_text}\n{clean}" if last_text else clean
        else:
            last_text = clean
            last_msg_id = msg_id
        last_part_id = part_id
        skipped_oversized_after_last = False
    if read_error:
        return "", skipped_oversized_after_last, True
    return last_text.strip(), skipped_oversized_after_last, False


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

    validate_job_id(job_id, "opencode")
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


def _recover_text_from_opencode_events_worker(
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
    text, skipped, read_err = _recover_text_from_opencode_events_open_file(fobj)
    return text, skipped, read_err, read_err, read_ident


async def _recover_text_from_opencode_events_async(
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
            _recover_text_from_opencode_events_worker,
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
class OpencodeJob:
    job_id: str
    state_root: int | Path
    job_dir: Path
    cwd: str
    kind: str  # "run" | "continue" | "fork"
    requested_model: str | None
    requested_variant: str | None
    requested_agent: str | None
    read_only: bool
    auto_approve: bool
    idle_timeout_sec: int
    parent_job_id: str | None = None
    parent_session_id: str | None = None
    owner_pid: int = field(default_factory=os.getpid)
    owner_start_time: int | None = field(default_factory=lambda: get_proc_start_time(os.getpid()))
    session_id: str | None = None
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
    telemetry: OpencodeTelemetry = field(default_factory=OpencodeTelemetry)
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
            "parent_session_id": self.parent_session_id,
            "owner_pid": self.owner_pid,
            "owner_start_time": self.owner_start_time,
            "session_id": self.telemetry.session_id or self.session_id,
            "kind": self.kind,
            "state": self.state,
            "terminated": self.terminated,
            "pid": self.pid,
            "proc_start_time": self.proc_start_time,
            "launch_provenance": "env",
            "cwd": self.cwd,
            "requested_model": self.requested_model,
            "requested_variant": self.requested_variant,
            "requested_agent": self.requested_agent,
            "read_only": self.read_only,
            "auto_approve": self.auto_approve,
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
        with open_job_dir_fd(self.state_root, self.job_id, "opencode") as dir_fd:
            if dir_fd is None:
                raise OSError(f"Validated job directory unavailable: {self.job_dir}")
            atomic_write_artifact_json(dir_fd, "meta.json", self.to_meta(now))


class OpencodeJobManager:
    """Manages async `opencode run --standalone --format json` subprocesses and durable job state."""

    def __init__(
        self,
        state_dir: Path | str | None = None,
        opencode_bin: str | None = None,
        config_dir: Path | str | None = None,
        data_dir: Path | str | None = None,
        watchdog_interval_sec: float = 2.0,
        cancel_grace_sec: float = 5.0,
        reader_eof_grace_sec: float = 2.0,
    ) -> None:
        default_dir = Path(
            os.environ.get(
                "OPENCODE_MCP_STATE_DIR",
                Path.home() / ".cache" / "cli-agents-mcp" / "opencode",
            )
        )
        self.state_dir = (Path(state_dir) if state_dir is not None else default_dir).expanduser().resolve()
        self._state_root_fd: int | None = open_state_root_fd(self.state_dir)
        self._state_id: str | None = state_id_from_fd(self._state_root_fd)
        self._explicit_opencode_bin = opencode_bin
        env_cfg_dir = os.environ.get("OPENCODE_CONFIG_DIR")
        if config_dir is not None:
            self._config_dir = Path(config_dir).expanduser().resolve()
        elif env_cfg_dir:
            self._config_dir = Path(env_cfg_dir).expanduser().resolve()
        else:
            self._config_dir = (
                Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
                .expanduser()
                .resolve()
                / "opencode"
            )
        self._explicit_data_dir = data_dir is not None
        self._data_dir = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
            .expanduser()
            .resolve()
            / "opencode"
        )
        self.watchdog_interval_sec = watchdog_interval_sec
        self.cancel_grace_sec = cancel_grace_sec
        self.reader_eof_grace_sec = reader_eof_grace_sec
        self._jobs: dict[str, OpencodeJob] = {}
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
        self._model_tasks: set[asyncio.Task[Any]] = set()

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
        job: OpencodeJob | None = None,
        pinned_dir_fd: int | None = None,
        expected_ident: tuple[int, int] | None = None,
        min_size: int | None = None,
        allow_during_shutdown: bool = False,
    ) -> tuple[str, bool, bool, bool, tuple[int, int] | None]:
        if self._shutting_down and not allow_during_shutdown:
            raise RuntimeError("OpencodeJobManager is shutting down; refusing new replay.")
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
                return _recover_text_from_opencode_events_worker(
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

    def _maybe_retry_terminal_persist(self, job: OpencodeJob) -> None:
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
                    with open_job_dir_fd(self._root_ref(), job.job_id, "opencode") as dir_fd:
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
        return [name for name in entries if name.startswith("opencode-") and JOB_ID_RE.match(name)]

    def _create_job_dir(self, job_id: str) -> tuple[Path, int]:
        validate_job_id(job_id, "opencode")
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

    def _find_active_job_for_session(self, session_id: str) -> tuple[str, str] | None:
        """Check in-memory and pinned disk jobs for any live or orphaned job sharing session_id."""
        for jid, job in self._jobs.items():
            sid = job.telemetry.session_id or job.session_id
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
                with open_job_dir_fd(self._root_ref(), jid, "opencode") as dir_fd:
                    if dir_fd is not None:
                        sid = _recover_session_id_from_events_fd(
                            dir_fd, expected_ident=parse_events_ident(meta.get("events_ident"))
                        )
            if str(sid or "") == session_id:
                return jid, str(meta.get("state"))
        return None

    def _opencode_bin(self) -> str:
        return resolve_binary(
            "opencode",
            explicit=self._explicit_opencode_bin,
            env_var="OPENCODE_BIN",
            fallback_paths=(
                Path.home() / ".opencode" / "bin" / "opencode",
                Path.home() / ".local" / "bin" / "opencode",
            ),
        )

    def _read_disk_config_dicts(self) -> list[dict[str, Any]]:
        """Read existing opencode.json / opencode.jsonc dicts from _config_dir (silently ignoring errors)."""
        found: list[dict[str, Any]] = []
        for name in ("opencode.json", "opencode.jsonc"):
            cfg_path = self._config_dir / name
            if not cfg_path.is_file():
                continue
            try:
                raw = cfg_path.read_text(encoding="utf-8", errors="replace")
                parsed = json.loads(_strip_jsonc(raw))
                if isinstance(parsed, dict):
                    found.append(parsed)
            except (OSError, json.JSONDecodeError, ValueError, RecursionError):
                continue
        return found

    def _child_env(
        self,
        opencode_bin: str,
        *,
        job_id: str | None = None,
        call_chain_env: dict[str, str] | None = None,
        read_only: bool = False,
    ) -> dict[str, str]:
        extra: dict[str, str] = {}
        if job_id:
            extra[JOB_ENV_VAR] = job_id
            if self._state_id:
                extra[STATE_ENV_VAR] = self._state_id
        if call_chain_env:
            extra.update(call_chain_env)
        env = build_child_env(binary_bin_dirs(opencode_bin), extra_env=extra or None)
        if read_only:
            # Enforce default-deny + read-only allowlist across global permission, agent.plan,
            # and (when present) plural agents.plan while preserving user read/search deny rules.
            cfg: dict[str, Any] = {}
            raw_existing = env.get("OPENCODE_CONFIG_CONTENT")
            if raw_existing:
                try:
                    parsed = json.loads(_strip_jsonc(raw_existing))
                    if isinstance(parsed, dict):
                        cfg = parsed
                except (json.JSONDecodeError, ValueError, RecursionError):
                    cfg = {}
            disk_cfgs = self._read_disk_config_dicts()
            ro_perm = _read_only_permission_map(*disk_cfgs, cfg)
            cfg.pop("permissions", None)
            cfg["permission"] = _copy_permission_map(ro_perm)
            raw_agent = cfg.get("agent")
            agent_cfg = dict(raw_agent) if isinstance(raw_agent, dict) else {}
            raw_plan = agent_cfg.get("plan")
            plan_cfg = dict(raw_plan) if isinstance(raw_plan, dict) else {}
            plan_cfg.pop("permissions", None)
            plan_cfg["permission"] = _copy_permission_map(ro_perm)
            agent_cfg["plan"] = plan_cfg
            cfg["agent"] = agent_cfg
            has_plural_agents = isinstance(cfg.get("agents"), dict) or any(
                isinstance(d.get("agents"), dict) for d in disk_cfgs
            )
            if has_plural_agents:
                raw_agents = cfg.get("agents")
                agents_cfg = dict(raw_agents) if isinstance(raw_agents, dict) else {}
                raw_agents_plan = agents_cfg.get("plan")
                agents_plan_cfg = dict(raw_agents_plan) if isinstance(raw_agents_plan, dict) else {}
                agents_plan_cfg.pop("permissions", None)
                agents_plan_cfg["permission"] = _copy_permission_map(ro_perm)
                agents_cfg["plan"] = agents_plan_cfg
                cfg["agents"] = agents_cfg
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(cfg)
        return env

    def _native_session_exists(self, session_id: str) -> bool | None:
        """Fast read-only SQLite check for session existence (session_v2, legacy session fallback)."""
        env_db = (os.environ.get("OPENCODE_DB") or "").strip()
        if env_db:
            if env_db == ":memory:":
                return None
            db_path = self._data_dir / env_db
        else:
            if not self._explicit_data_dir and self._explicit_opencode_bin is not None:
                return None
            db_path = self._data_dir / "opencode.db"
        try:
            if not db_path.is_file():
                return None
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            con = sqlite3.connect(uri, uri=True, timeout=0.5)
            try:
                try:
                    row = con.execute(
                        "SELECT 1 FROM session_v2 WHERE id = ? LIMIT 1", (session_id,)
                    ).fetchone()
                    return row is not None
                except sqlite3.OperationalError as exc:
                    if "no such table" not in str(exc).lower():
                        raise
                row = con.execute(
                    "SELECT 1 FROM session WHERE id = ? LIMIT 1", (session_id,)
                ).fetchone()
                return row is not None
            finally:
                con.close()
        except (sqlite3.Error, OSError):
            return None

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

    def _read_config_defaults(self) -> dict[str, str]:
        """Read ONLY safe non-secret defaults from opencode.json / opencode.jsonc."""
        defaults: dict[str, str] = {}
        for name in ("opencode.jsonc", "opencode.json"):
            cfg_path = self._config_dir / name
            if not cfg_path.is_file():
                continue
            try:
                raw = cfg_path.read_text(encoding="utf-8", errors="replace")
                parsed = json.loads(_strip_jsonc(raw))
                if not isinstance(parsed, dict):
                    continue
                for key in ("model", "small_model", "default_agent"):
                    val = parsed.get(key)
                    if isinstance(val, str) and val.strip():
                        defaults[key] = sanitize_utf8_text(val.strip())
                break
            except (OSError, json.JSONDecodeError, ValueError, RecursionError):
                continue
        return defaults

    async def _run_short_cli(self, argv: list[str], env: dict[str, str]) -> tuple[int, bytes, bytes]:
        """Run a short-lived CLI helper with incremental read buffers and pidfd-verified cleanup."""
        cli_job_id = f"opencode-models-{uuid.uuid4().hex[:12]}"
        run_env = dict(env)
        run_env[JOB_ENV_VAR] = cli_job_id
        if self._state_id:
            run_env[STATE_ENV_VAR] = self._state_id

        proc: asyncio.subprocess.Process | None = None
        leader_start: int | None = None
        out_buf = bytearray()
        err_buf = bytearray()
        out_task: asyncio.Task[None] | None = None
        err_task: asyncio.Task[None] | None = None

        async def _read_into(stream: asyncio.StreamReader, buf: bytearray) -> None:
            while True:
                chunk = await stream.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)

        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=run_env,
                start_new_session=True,
            )
            leader_start = get_proc_start_time(proc.pid)
            assert proc.stdout is not None and proc.stderr is not None
            out_task = asyncio.create_task(_read_into(proc.stdout, out_buf))
            err_task = asyncio.create_task(_read_into(proc.stderr, err_buf))
            rc = await wait_for_leader_exit(proc)
            await drain_readers_after_exit(
                proc.pid,
                proc,
                [out_task, err_task],
                leader_start_time=leader_start,
                job_id=cli_job_id,
                state_id=self._state_id,
                eof_grace_sec=self.reader_eof_grace_sec,
                kill_grace_sec=1.0,
            )
            return rc, bytes(out_buf), bytes(err_buf)
        finally:
            if proc is not None and (
                proc.returncode is None
                or out_task is None
                or err_task is None
                or not out_task.done()
                or not err_task.done()
            ):
                close_subprocess_read_pipes(proc)
            for t in (out_task, err_task):
                if t is not None and not t.done():
                    t.cancel()
            if out_task is not None or err_task is not None:
                await asyncio.gather(
                    *(t for t in (out_task, err_task) if t is not None),
                    return_exceptions=True,
                )
            if proc is not None:
                if proc.returncode is None:
                    try:
                        await asyncio.shield(
                            terminate_pgid(
                                proc.pid,
                                proc=proc,
                                leader_start_time=leader_start,
                                job_id=cli_job_id,
                                state_id=self._state_id,
                                grace_sec=1.0,
                            )
                        )
                    except BaseException:
                        pass
                    finally:
                        if proc.returncode is None:
                            force_kill_pgid_sync(
                                proc.pid,
                                proc=proc,
                                leader_start_time=leader_start,
                                job_id=cli_job_id,
                                state_id=self._state_id,
                            )
                else:
                    try:
                        if leader_start is not None:
                            await asyncio.shield(
                                terminate_verified_orphan_group(
                                    proc.pid,
                                    leader_start,
                                    job_id=cli_job_id,
                                    state_id=self._state_id,
                                    grace_sec=1.0,
                                )
                            )
                        else:
                            await asyncio.shield(
                                terminate_stray_job_processes(cli_job_id, self._state_id, grace_sec=1.0)
                            )
                    except BaseException:
                        pass
            else:
                try:
                    await asyncio.shield(
                        terminate_stray_job_processes(cli_job_id, self._state_id, grace_sec=1.0)
                    )
                except BaseException:
                    pass

    async def list_models(
        self, query: str = "", provider: str = "", limit: int = 30
    ) -> dict[str, Any]:
        """List available OpenCode models via `opencode models --standalone` + non-secret config defaults."""
        if self._shutting_down:
            raise RuntimeError("OpencodeJobManager is shutting down; refusing list_models.")
        opencode_bin = self._opencode_bin()
        env = self._child_env(opencode_bin)
        task = asyncio.create_task(
            self._run_short_cli([opencode_bin, "models", "--standalone"], env)
        )
        self._model_tasks.add(task)
        task.add_done_callback(self._model_tasks.discard)
        try:
            rc, out_b, err_b = await wait_for_models("opencode", task)
        except BaseException:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        if rc != 0:
            raise RuntimeError(
                f"opencode models failed (exit {rc}): {err_b.decode('utf-8', errors='replace').strip()}"
            )

        q = query.strip().lower()
        prov_filter = provider.strip().lower()
        matched: list[dict[str, str]] = []
        seen: set[str] = set()
        for raw_line in out_b.decode("utf-8", errors="replace").splitlines():
            selector = sanitize_utf8_text(raw_line.strip())
            if not selector or "/" not in selector or selector in seen:
                continue
            seen.add(selector)
            prov, model_id = selector.split("/", 1)
            if prov_filter and prov.lower() != prov_filter:
                continue
            if q and q not in selector.lower():
                continue
            matched.append({"selector": selector, "provider": prov, "id": model_id})

        capped_limit = max(1, min(limit, 100))
        return {
            "configured": self._read_config_defaults(),
            "total_matched": len(matched),
            "showing": min(len(matched), capped_limit),
            "models": matched[:capped_limit],
        }

    def _validate_model_and_variant(
        self, model: str | None, variant: str | None
    ) -> tuple[str | None, str | None, str | None]:
        clean_model = model.strip() if isinstance(model, str) else None
        clean_variant = variant.strip() if isinstance(variant, str) else None
        if clean_model == "":
            clean_model = None
        if clean_variant == "":
            clean_variant = None

        if clean_model is not None:
            if clean_model.startswith("-") or "/" not in clean_model:
                raise ValueError("model must use 'provider/model' (or 'provider/model#variant') format.")
        if clean_variant is not None:
            if clean_variant.startswith("-") or "#" in clean_variant:
                raise ValueError(f"Invalid variant: {clean_variant!r}")
            if clean_model is None:
                raise ValueError("variant requires model in 'provider/model' format.")
            if "#" in clean_model:
                raise ValueError(
                    "Specify variant either via model ('provider/model#variant') or variant parameter, not both."
                )

        effective_model = (
            f"{clean_model}#{clean_variant}"
            if (clean_model is not None and clean_variant is not None)
            else clean_model
        )
        return clean_model, clean_variant, effective_model

    def _validate_common(
        self,
        *,
        cwd: str,
        model: str | None,
        variant: str | None,
        agent: str | None,
        read_only: bool,
        worktree: bool | str,
        files: list[str] | None,
        idle_timeout_sec: int,
    ) -> tuple[Path, str | None, str | None, str | None, str | None, bool | str, list[Path]]:
        cwd_path = Path(cwd).expanduser().resolve()
        if not cwd_path.is_dir():
            raise ValueError(f"cwd does not exist or is not a directory: {cwd}")
        if idle_timeout_sec < 0:
            raise ValueError("idle_timeout_sec must be >= 0 (0 disables idle kill).")

        clean_model, clean_variant, effective_model = self._validate_model_and_variant(model, variant)

        clean_agent = agent.strip() if isinstance(agent, str) and agent.strip() else None
        if clean_agent is not None and clean_agent.startswith("-"):
            raise ValueError(f"Invalid agent name: {clean_agent!r}")
        if read_only:
            if clean_agent is not None and clean_agent != "plan":
                raise ValueError(
                    "Cannot combine read_only=True with a non-'plan' agent; omit agent or pass agent='plan'."
                )
            effective_agent: str | None = "plan"
        else:
            effective_agent = clean_agent

        eff_worktree: bool | str = worktree
        if isinstance(worktree, str):
            w = worktree.strip()
            if not w or w.startswith("-"):
                raise ValueError(f"Invalid worktree name: {worktree!r}")
            eff_worktree = w
        elif not isinstance(worktree, bool):
            raise ValueError("worktree must be a bool or non-empty string name.")

        resolved_files: list[Path] = []
        if files is not None:
            for item in files:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("files entries must be non-empty file paths.")
                raw_p = Path(item).expanduser()
                resolved = raw_p.resolve() if raw_p.is_absolute() else (cwd_path / raw_p).resolve()
                if not resolved.is_file():
                    raise ValueError(f"Attached file does not exist or is not a regular file: {resolved}")
                resolved_files.append(resolved)

        return (
            cwd_path,
            clean_model,
            clean_variant,
            effective_model,
            effective_agent,
            eff_worktree,
            resolved_files,
        )

    async def start(
        self,
        *,
        prompt: str,
        cwd: str,
        model: str | None = None,
        variant: str | None = None,
        agent: str | None = None,
        read_only: bool = False,
        auto_approve: bool = True,
        worktree: bool | str = False,
        files: list[str] | None = None,
        idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        """Spawn a non-blocking `opencode run --standalone --format json` job and return immediately."""
        if self._shutting_down:
            raise RuntimeError("OpencodeJobManager is shutting down; refusing new jobs.")
        call_chain_env = guard_call_chain_env("opencode")
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty.")
        (
            cwd_path,
            clean_model,
            clean_variant,
            effective_model,
            effective_agent,
            eff_worktree,
            resolved_files,
        ) = self._validate_common(
            cwd=cwd,
            model=model,
            variant=variant,
            agent=agent,
            read_only=read_only,
            worktree=worktree,
            files=files,
            idle_timeout_sec=idle_timeout_sec,
        )

        effective_auto_approve = False if read_only else auto_approve
        opencode_bin = self._opencode_bin()
        job_id = f"opencode-{uuid.uuid4().hex[:16]}"
        job_dir, job_dir_fd = self._create_job_dir(job_id)

        try:
            argv = [opencode_bin, "run", "--standalone", "--format", "json", "--archived"]
            if effective_auto_approve:
                argv.append("--auto")
            if effective_model:
                argv.extend(["--model", effective_model])
            if effective_agent:
                argv.extend(["--agent", effective_agent])
            if eff_worktree is True:
                argv.append("--worktree")
            elif isinstance(eff_worktree, str):
                argv.extend(["--worktree", eff_worktree])
            for fpath in resolved_files:
                argv.extend(["--file", str(fpath)])
        except BaseException:
            try:
                os.close(job_dir_fd)
            except OSError:
                pass
            raise

        return await self._launch_job(
            opencode_bin=opencode_bin,
            argv=argv,
            prompt=prompt,
            job_id=job_id,
            job_dir=job_dir,
            job_dir_fd=job_dir_fd,
            cwd=str(cwd_path),
            kind="run",
            model=clean_model,
            variant=clean_variant,
            agent=effective_agent,
            read_only=read_only,
            auto_approve=effective_auto_approve,
            idle_timeout_sec=idle_timeout_sec,
            call_chain_env=call_chain_env,
        )

    async def resume(
        self,
        *,
        job_id: str,
        prompt: str,
        mode: str = "continue",
        model: str | None = None,
        variant: str | None = None,
        idle_timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        """Continue or fork a prior OpenCode session (`opencode run --session <sid> [--fork]`)."""
        if self._shutting_down:
            raise RuntimeError("OpencodeJobManager is shutting down; refusing resume.")
        call_chain_env = guard_call_chain_env("opencode")
        if mode not in VALID_RESUME_MODES:
            raise ValueError(f"Invalid mode '{mode}'. Valid: {', '.join(VALID_RESUME_MODES)}")
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty for opencode_resume.")
        validate_job_id(job_id, "opencode")

        prior = self._load_job_meta(job_id)
        if prior is None:
            raise ValueError(f"Unknown job_id: {job_id}")
        if prior.get("state") in ACTIVE_OR_ORPHAN_STATES:
            raise ValueError(
                f"Job '{job_id}' is '{prior.get('state')}'; wait or cancel before resuming."
            )

        session_id = prior.get("session_id") or prior.get("telemetry", {}).get("session_id")
        if not session_id:
            with open_job_dir_fd(self._root_ref(), job_id, "opencode") as dir_fd:
                if dir_fd is not None:
                    session_id = _recover_session_id_from_events_fd(
                        dir_fd, expected_ident=parse_events_ident(prior.get("events_ident"))
                    )
        if not session_id or not isinstance(session_id, str) or session_id.strip().startswith("-"):
            raise ValueError(f"Job '{job_id}' has no valid recorded OpenCode session_id to resume.")
        sid_str = sanitize_utf8_text(session_id.strip())

        eff_cwd = str(prior["cwd"])
        eff_model_in = model if model is not None else prior.get("requested_model")
        if model is not None and variant is None:
            eff_variant_in = None
        elif variant is not None:
            if model is None and isinstance(eff_model_in, str) and "#" in eff_model_in:
                eff_model_in = eff_model_in.split("#", 1)[0]
            eff_variant_in = variant
        else:
            eff_variant_in = prior.get("requested_variant")
        eff_agent_in = prior.get("requested_agent")
        eff_read_only = bool(prior.get("read_only", False))
        eff_auto_approve = False if eff_read_only else bool(prior.get("auto_approve", True))
        eff_idle = (
            idle_timeout_sec
            if idle_timeout_sec is not None
            else int(prior.get("idle_timeout_sec", DEFAULT_IDLE_TIMEOUT_SEC))
        )
        (
            cwd_path,
            clean_model,
            clean_variant,
            effective_model,
            effective_agent,
            _,
            _,
        ) = self._validate_common(
            cwd=eff_cwd,
            model=eff_model_in,
            variant=eff_variant_in,
            agent=eff_agent_in,
            read_only=eff_read_only,
            worktree=False,
            files=None,
            idle_timeout_sec=eff_idle,
        )

        if self._native_session_exists(sid_str) is False:
            raise ValueError(
                f"OpenCode session '{sid_str}' no longer exists in local storage."
            )

        # Acquire cross-process flock BEFORE any await so concurrent resumes cannot race.
        if not self._reservations.try_acquire(sid_str):
            raise ValueError(
                f"Session '{sid_str}' already has an active job; wait or cancel it first."
            )

        job_dir_fd: int | None = None
        try:
            conflict = self._find_active_job_for_session(sid_str)
            if conflict is not None:
                raise ValueError(
                    f"Session '{sid_str}' already has an active or orphaned job "
                    f"'{conflict[0]}' (state='{conflict[1]}'); wait or cancel it first."
                )
            opencode_bin = self._opencode_bin()
            new_job_id = f"opencode-{uuid.uuid4().hex[:16]}"
            new_job_dir, job_dir_fd = self._create_job_dir(new_job_id)

            argv = [opencode_bin, "run", "--standalone", "--format", "json"]
            if mode == "fork":
                argv.append("--archived")
            if eff_auto_approve:
                argv.append("--auto")
            argv.extend(["--session", sid_str])
            if mode == "fork":
                argv.append("--fork")
            if effective_model:
                argv.extend(["--model", effective_model])
            if effective_agent:
                argv.extend(["--agent", effective_agent])
        except BaseException:
            if job_dir_fd is not None:
                try:
                    os.close(job_dir_fd)
                except OSError:
                    pass
            self._reservations.release(sid_str)
            raise

        return await self._launch_job(
            opencode_bin=opencode_bin,
            argv=argv,
            prompt=prompt,
            job_id=new_job_id,
            job_dir=new_job_dir,
            job_dir_fd=job_dir_fd,
            cwd=str(cwd_path),
            kind=mode,
            model=clean_model,
            variant=clean_variant,
            agent=effective_agent,
            read_only=eff_read_only,
            auto_approve=eff_auto_approve,
            idle_timeout_sec=eff_idle,
            parent_job_id=job_id,
            parent_session_id=sid_str,
            session_id=None if mode == "fork" else sid_str,
            reserved_session_id=sid_str,
            release_initial_on_new_session=(mode == "fork"),
            call_chain_env=call_chain_env,
        )

    async def _launch_job(
        self,
        *,
        opencode_bin: str,
        argv: list[str],
        prompt: str,
        job_id: str,
        job_dir: Path,
        job_dir_fd: int | None = None,
        cwd: str,
        kind: str,
        model: str | None,
        variant: str | None,
        agent: str | None,
        read_only: bool,
        auto_approve: bool,
        idle_timeout_sec: int,
        parent_job_id: str | None = None,
        parent_session_id: str | None = None,
        session_id: str | None = None,
        reserved_session_id: str | None = None,
        release_initial_on_new_session: bool = False,
        call_chain_env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self._inflight_launches += 1
        self._launches_drained.clear()
        proc: asyncio.subprocess.Process | None = None
        proc_start_time: int | None = None
        job: OpencodeJob | None = None
        try:
            if self._shutting_down:
                raise RuntimeError("OpencodeJobManager is shutting down; refusing launch.")
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._child_env(
                    opencode_bin,
                    job_id=job_id,
                    call_chain_env=call_chain_env,
                    read_only=read_only,
                ),
                start_new_session=True,
                limit=DEFAULT_STREAM_LIMIT,
            )
            proc_start_time = get_proc_start_time(proc.pid)
            if self._shutting_down:
                raise RuntimeError("OpencodeJobManager is shutting down; terminating newly spawned job.")
            now = time.time()
            now_mono = time.monotonic()
            job = OpencodeJob(
                job_id=job_id,
                parent_job_id=parent_job_id,
                parent_session_id=parent_session_id,
                session_id=session_id,
                state_root=self._root_ref(),
                job_dir=job_dir,
                job_dir_fd=job_dir_fd,
                cwd=cwd,
                kind=kind,
                requested_model=model,
                requested_variant=variant,
                requested_agent=agent,
                read_only=read_only,
                auto_approve=auto_approve,
                idle_timeout_sec=idle_timeout_sec,
                pid=proc.pid,
                proc_start_time=proc_start_time,
                started_at=now,
                last_activity_at=now,
                last_activity_mono=now_mono,
                proc=proc,
            )
            job_dir_fd = None  # Ownership transferred to OpencodeJob
            if session_id:
                job.telemetry.session_id = session_id
            self._jobs[job_id] = job
            job.persist(force=True)
            job.supervisor_task = asyncio.create_task(
                self._supervise_job(
                    job,
                    prompt=prompt,
                    initial_reserved_sid=reserved_session_id,
                    release_initial_on_new_session=release_initial_on_new_session,
                )
            )

            def _on_supervisor_done(
                _t: asyncio.Task[None], j: OpencodeJob = job, rsid: str | None = reserved_session_id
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
                if rsid:
                    self._reservations.release(rsid)
                if j.session_id and j.session_id != rsid:
                    self._reservations.release(j.session_id)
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
            if reserved_session_id:
                self._reservations.release(reserved_session_id)
            raise
        finally:
            self._inflight_launches -= 1
            if self._inflight_launches == 0:
                self._launches_drained.set()

        return {
            "job_id": job.job_id,
            "parent_job_id": job.parent_job_id,
            "session_id": job.session_id,
            "kind": job.kind,
            "state": job.state,
            "pid": job.pid,
            "cwd": job.cwd,
            "model": job.requested_model or "(opencode default)",
            "variant": job.requested_variant,
            "agent": job.requested_agent or "(opencode default)",
            "read_only": job.read_only,
            "idle_timeout_sec": job.idle_timeout_sec,
            "next_step": f"Call opencode_wait(job_id='{job.job_id}') to wait for completion without polling.",
        }

    def _ensure_terminate_task(self, job: OpencodeJob) -> asyncio.Task[None]:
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
        job: OpencodeJob,
        *,
        prompt: str,
        initial_reserved_sid: str | None = None,
        release_initial_on_new_session: bool = False,
    ) -> None:
        proc = job.proc
        assert proc is not None and proc.stdout is not None and proc.stderr is not None
        pgid = proc.pid
        progress_q: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue(
            maxsize=PROGRESS_QUEUE_MAXSIZE
        )
        progress_stopping = False
        oversized_after_final_text = False
        oversized_turn = -1
        reserved_sessions: set[str] = set()
        if initial_reserved_sid:
            reserved_sessions.add(initial_reserved_sid)

        def touch_activity() -> None:
            job.last_activity_at = time.time()
            job.last_activity_mono = time.monotonic()

        def mark_oversized(prefix: bytes) -> None:
            nonlocal oversized_after_final_text, oversized_turn
            if _opencode_replay_header_matches(prefix):
                oversized_after_final_text = True
                oversized_turn = job.telemetry.turns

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
            if proc.stdin is None:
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
                with open_job_dir_fd(self._root_ref(), job.job_id, "opencode") as dir_fd:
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
                    if ev.get("type") == "step_start":
                        oversized_after_final_text = False
                    elif ev.get("type") == "text":
                        part = ev.get("part")
                        if (
                            isinstance(part, dict)
                            and isinstance(part.get("text"), str)
                            and part["text"]
                            and job.telemetry.turns > oversized_turn
                        ):
                            oversized_after_final_text = False
                    discovered_sid = job.telemetry.session_id
                    is_bound_sid = (
                        not release_initial_on_new_session
                        or not initial_reserved_sid
                        or discovered_sid != initial_reserved_sid
                    )
                    first_session = bool(
                        discovered_sid and discovered_sid != job.session_id and is_bound_sid
                    )
                    if first_session and discovered_sid is not None:
                        job.session_id = discovered_sid
                        if discovered_sid not in reserved_sessions and self._reservations.try_acquire(
                            discovered_sid
                        ):
                            reserved_sessions.add(discovered_sid)
                        if (
                            release_initial_on_new_session
                            and initial_reserved_sid
                            and discovered_sid != initial_reserved_sid
                            and initial_reserved_sid in reserved_sessions
                        ):
                            self._reservations.release(initial_reserved_sid)
                            reserved_sessions.discard(initial_reserved_sid)
                    if first_session or milestone:
                        try:
                            job.persist(force=first_session)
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
                with open_job_dir_fd(self._root_ref(), job.job_id, "opencode") as dir_fd:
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
                        f" Call opencode_resume(job_id='{job.job_id}', prompt='Continue') to resume."
                        if job.session_id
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
                            with open_job_dir_fd(self._root_ref(), job.job_id, "opencode") as dir_fd:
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
                    if job.telemetry.phase == "finished" and job.telemetry.final_text:
                        job.state = "done"
                    else:
                        job.state = "failed"
                        job.error = "OpenCode exited without a complete assistant response."
                else:
                    job.state = "failed"
                    reason = job.telemetry.error_message or " | ".join(list(job.stderr_tail)[-3:])
                    job.error = f"opencode exited with code {exit_code}" + (
                        f": {reason}" if reason else ""
                    )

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
            for sid in reserved_sessions:
                self._reservations.release(sid)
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
                with open_job_dir_fd(self._root_ref(), job_id, "opencode") as dir_fd:
                    if dir_fd is not None:
                        atomic_write_artifact_json(dir_fd, "meta.json", retained)
                        self._unpersisted_orphan_meta.pop(job_id, None)
            except OSError:
                pass
            return dict(retained)

        with open_job_dir_fd(self._root_ref(), job_id, "opencode") as dir_fd:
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
                            f"Call opencode_cancel(job_id='{job_id}') to terminate it."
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
                        f"Call opencode_cancel(job_id='{job_id}') to terminate it."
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
                            or "Process is no longer alive (server may have restarted). Use opencode_resume if session_id exists."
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
            "session_id": meta.get("session_id") or tel.get("session_id"),
            "kind": meta.get("kind"),
            "state": meta["state"],
            "terminated": meta.get("terminated"),
            "exit_code": meta.get("exit_code"),
            "model": meta.get("requested_model"),
            "variant": meta.get("requested_variant"),
            "agent": meta.get("requested_agent"),
            "read_only": meta.get("read_only"),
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
        validate_job_id(job_id, "opencode")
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
                f"(owner_pid={meta.get('owner_pid')}). Use opencode_status(job_id='{job_id}') to inspect it."
            )
        if meta.get("state") == "orphaned":
            raise RuntimeError(
                f"Job '{job_id}' is orphaned (owner server exited while child group pid={meta.get('pid')} is alive). "
                f"Call opencode_cancel(job_id='{job_id}') to terminate it."
            )
        if meta.get("state") == "orphaned_unverified":
            raise RuntimeError(
                f"Job '{job_id}' may still be running under legacy/unverified process group pid={meta.get('pid')} "
                f"without launch provenance. Wait for it to exit or stop it manually."
            )

        final_text = ""
        source_path: Path | None = None
        with open_job_dir_fd(self._root_ref(), job_id, "opencode") as dir_fd:
            if dir_fd is not None:
                final_text = read_artifact_text(dir_fd, "final.txt")
                if final_text:
                    source_path = verify_artifact_path_matches_fd(dir_fd, "final.txt", job_dir / "final.txt")
        if not final_text and not meta.get("answer_unrecoverable"):
            expected_ev_ident = parse_events_ident(meta.get("events_ident"))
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
                "session_id": meta.get("session_id") or tel.get("session_id"),
                "kind": meta.get("kind"),
                "state": meta["state"],
                "terminated": meta.get("terminated"),
                "cwd": meta.get("cwd"),
                "model": meta.get("requested_model"),
                "variant": meta.get("requested_variant"),
                "agent": meta.get("requested_agent"),
                "read_only": meta.get("read_only"),
                "elapsed_sec": meta.get("elapsed_sec"),
                "idle_sec": meta.get("idle_sec"),
                "idle_timeout_sec": meta.get("idle_timeout_sec"),
                "phase": tel.get("phase"),
                "turns": tel.get("turns", 0),
                "tool_calls_count": tel.get("tool_calls_count", 0),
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
                    "kind": m["kind"],
                    "state": m["state"],
                    "phase": tel["phase"],
                    "model": m["requested_model"],
                    "agent": m["requested_agent"],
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
                    "agent": m.get("requested_agent"),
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
                with open_job_dir_fd(self._root_ref(), job_id, "opencode") as dir_fd:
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
            meta["error"] = "Orphaned job cancelled by caller. Session preserved if session_id was recorded."
        try:
            with open_job_dir_fd(self._root_ref(), job_id, "opencode") as dir_fd:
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
        """Cancel a running or verified orphaned job cleanly while preserving its session_id."""
        validate_job_id(job_id, "opencode")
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
            job.error = "Cancelled by caller. Session preserved if session_id was recorded."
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
        while self._model_tasks:
            pending_models = list(self._model_tasks)
            for t in pending_models:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*pending_models, return_exceptions=True)

        for _ in range(3):
            active = [
                j
                for j in self._jobs.values()
                if j.state == "running"
                or not j.done_event.is_set()
                or not j.terminated
                or (j.supervisor_task is not None and not j.supervisor_task.done())
            ]
            if not active:
                break
            await asyncio.gather(*(self.cancel(j.job_id) for j in active), return_exceptions=True)

        if self._orphan_cancel_tasks:
            await asyncio.gather(*self._orphan_cancel_tasks.values(), return_exceptions=True)
        while self._active_replay_threads:
            pending = list(self._active_replay_threads)
            await asyncio.gather(*pending, return_exceptions=True)
        for job in self._jobs.values():
            job.close_dir_fd()
        self._reservations.close()
        self._close_state_root_fd()
