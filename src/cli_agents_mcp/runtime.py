"""Shared low-level process, streaming, locking, persistence, and parsing helpers."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import re
import shutil
import signal
import stat
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

DEFAULT_IDLE_TIMEOUT_SEC = 600
DEFAULT_STREAM_LIMIT = 16 * 1024 * 1024  # 16 MiB cap per parsed JSONL line
STDERR_MAX_LINE_BYTES = 16 * 1024
FINAL_TEXT_INLINE_LIMIT = 32_000
STDERR_TAIL_LIMIT = 15
MAX_CACHED_TERMINAL_JOBS = 50
PROGRESS_CALLBACK_TIMEOUT_SEC = 2.0
PROGRESS_QUEUE_MAXSIZE = 64
READER_EOF_GRACE_SEC = 2.0
TERMINAL_STATES = {"done", "failed", "stalled", "cancelled", "cost_limit"}

JOB_ID_RE = re.compile(r"^[a-z]+-[0-9a-f]{6,32}$")
SAFE_LOCK_KEY_RE = re.compile(r"[^A-Za-z0-9_.-]+")

ProgressCallback = Callable[[int, str], Awaitable[None]]


def truncate_text(text: str, limit: int) -> str:
    """Collapse whitespace and truncate text to a single compact line."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 1)] + "…"


def safe_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _abspath_no_symlink(raw: str | Path) -> Path:
    """Return an absolute normalized path WITHOUT resolving the final symlink."""
    return Path(os.path.abspath(os.path.expanduser(str(raw))))


def resolve_binary(
    name: str,
    *,
    explicit: str | None = None,
    env_var: str | None = None,
    fallback_paths: tuple[Path, ...] = (),
) -> str:
    """Resolve an external CLI binary to an absolute launcher path without breaking bin symlinks."""
    candidate_str = explicit or (os.environ.get(env_var) if env_var else None)
    if candidate_str:
        has_sep = os.sep in candidate_str or (os.altsep is not None and os.altsep in candidate_str)
        if has_sep or Path(candidate_str).is_absolute():
            launcher = _abspath_no_symlink(candidate_str)
            if launcher.is_file() and os.access(launcher, os.X_OK):
                return str(launcher)
            raise FileNotFoundError(f"Configured '{name}' binary is not executable: {launcher}")
        found_override = shutil.which(candidate_str)
        if found_override:
            return str(_abspath_no_symlink(found_override))
        for fallback in fallback_paths:
            if fallback.name == candidate_str and fallback.is_file() and os.access(fallback, os.X_OK):
                return str(_abspath_no_symlink(fallback))
        raise FileNotFoundError(f"Could not resolve '{candidate_str}' on server PATH.")

    found = shutil.which(name)
    if found:
        return str(_abspath_no_symlink(found))
    for fallback in fallback_paths:
        if fallback.is_file() and os.access(fallback, os.X_OK):
            return str(_abspath_no_symlink(fallback))
    hint = f" Set {env_var} or ensure it is on PATH." if env_var else ""
    raise FileNotFoundError(f"Could not locate '{name}' binary.{hint}")


def binary_bin_dirs(binary_path: str) -> tuple[str, ...]:
    """Return absolute parent dir(s) of a launcher binary (preserving symlink bin dir first)."""
    launcher = _abspath_no_symlink(binary_path)
    dirs = [str(launcher.parent)]
    try:
        resolved_parent = str(launcher.resolve().parent)
        if resolved_parent not in dirs:
            dirs.append(resolved_parent)
    except OSError:
        pass
    return tuple(dirs)


def build_child_env(extra_bin_dirs: tuple[str, ...] = ()) -> dict[str, str]:
    """Preserve environment while prepending only absolute binary directories to PATH."""
    env = dict(os.environ)
    path_parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    prepend: list[str] = []
    for raw_dir in (*extra_bin_dirs, str(Path.home() / ".local" / "bin")):
        if not raw_dir:
            continue
        p = Path(raw_dir)
        if not p.is_absolute():
            continue
        d = str(p)
        if d not in path_parts and d not in prepend:
            prepend.append(d)
    if prepend:
        env["PATH"] = os.pathsep.join([*prepend, *path_parts]) if path_parts else os.pathsep.join(prepend)
    return env


def ensure_state_root(path: Path) -> Path:
    """Create state root if missing without altering permissions on an already-existing directory."""
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    return path


def ensure_private_dir(path: Path) -> Path:
    """Create a dedicated job/session directory with 0700 permissions (owner-only access)."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def validate_job_id(job_id: str, expected_prefix: str | None = None) -> str:
    if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
        raise ValueError(f"Invalid job_id format: {job_id!r}")
    if expected_prefix and not job_id.startswith(f"{expected_prefix}-"):
        raise ValueError(f"Invalid job_id prefix for {expected_prefix}: {job_id!r}")
    return job_id


def resolve_job_dir(state_dir: Path, job_id: str, expected_prefix: str | None = None) -> Path:
    """Validate job_id strictly and ensure the resulting path stays inside state_dir."""
    validate_job_id(job_id, expected_prefix)
    root = state_dir.resolve()
    raw_candidate = root / job_id
    if raw_candidate.is_symlink():
        raise ValueError(f"job_dir must not be a symlink: {job_id!r}")
    candidate = raw_candidate.resolve()
    if candidate.parent != root:
        raise ValueError(f"job_id escapes state_dir: {job_id!r}")
    return candidate


@contextmanager
def open_job_dir_fd(state_dir: Path, job_id: str, expected_prefix: str | None = None) -> Iterator[int | None]:
    """Open a validated job directory relative to state_dir without following symlinks (prevents TOCTOU)."""
    validate_job_id(job_id, expected_prefix)
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    root_fd: int | None = None
    job_fd: int | None = None
    try:
        try:
            root_fd = os.open(state_dir.resolve(), dir_flags)
        except OSError:
            yield None
            return
        try:
            job_fd = os.open(job_id, dir_flags | nofollow, dir_fd=root_fd)
        except OSError:
            yield None
            return
        yield job_fd
    finally:
        if job_fd is not None:
            try:
                os.close(job_fd)
            except OSError:
                pass
        if root_fd is not None:
            try:
                os.close(root_fd)
            except OSError:
                pass


def open_regular_read_fd(dir_fd: int, filename: str) -> int | None:
    """Open a regular file relative to dir_fd without following symlinks or blocking on FIFOs."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(filename, flags, dir_fd=dir_fd)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None
        return fd
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return None


def read_artifact_text(dir_fd: int, filename: str) -> str:
    """Read UTF-8 text from a verified regular file inside dir_fd (no symlinks, no FIFO hang, no FD leak)."""
    fd = open_regular_read_fd(dir_fd, filename)
    if fd is None:
        return ""
    try:
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def open_artifact_append(dir_fd: int, filename: str) -> IO[bytes] | None:
    """Open a regular binary log file for append inside dir_fd without following symlinks or FIFOs."""
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_APPEND
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(filename, flags, 0o600, dir_fd=dir_fd)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None
        return os.fdopen(fd, "ab")
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return None


def atomic_write_artifact_text(dir_fd: int, filename: str, content: str) -> None:
    """Atomically write UTF-8 text into dir_fd via a unique O_EXCL temp file (refuses symlinks/non-regular)."""
    # Refuse if an existing target is a symlink or non-regular file (e.g. directory / FIFO)
    try:
        existing = os.lstat(filename, dir_fd=dir_fd)
        if not stat.S_ISREG(existing.st_mode):
            raise OSError(f"Refusing to overwrite non-regular artifact: {filename}")
    except FileNotFoundError:
        pass

    tmp_name = f".{filename}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(tmp_name, flags, 0o600, dir_fd=dir_fd)
    try:
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
        os.replace(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise


def atomic_write_artifact_json(dir_fd: int, filename: str, data: dict[str, Any]) -> None:
    atomic_write_artifact_text(dir_fd, filename, json.dumps(data, ensure_ascii=False, indent=2))


class CrossProcessReservation:
    """Non-blocking cross-process flock reservation keyed by session/thread ID (auto-released on crash)."""

    def __init__(self, state_dir: Path) -> None:
        self._locks_dir = ensure_private_dir(state_dir / ".locks")
        self._fds: dict[str, int] = {}

    def _lock_filename(self, key: str) -> str:
        safe = SAFE_LOCK_KEY_RE.sub("_", key)[:120]
        return f"{safe}.lock"

    def try_acquire(self, key: str) -> bool:
        if not key:
            return True
        if key in self._fds:
            return False
        ensure_private_dir(self._locks_dir)
        lock_path = self._locks_dir / self._lock_filename(key)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(lock_path, flags, 0o600)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        except OSError:
            os.close(fd)
            return False
        self._fds[key] = fd
        return True

    def release(self, key: str) -> None:
        fd = self._fds.pop(key, None)
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    def release_all(self) -> None:
        for key in list(self._fds):
            self.release(key)


def _read_linux_proc_stat(pid: int) -> tuple[int, int] | None:
    """Return (pgrp, starttime_ticks) from /proc/<pid>/stat on Linux, or None if unavailable."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen == -1:
        return None
    fields = raw[rparen + 2 :].split()
    # After ')': fields[0]=state (field 3), fields[2]=pgrp (field 5), fields[19]=starttime (field 22)
    if len(fields) <= 19:
        return None
    try:
        return int(fields[2]), int(fields[19])
    except ValueError:
        return None


def get_proc_start_time(pid: int | None) -> int | None:
    if not pid or pid <= 0:
        return None
    info = _read_linux_proc_stat(pid)
    return info[1] if info is not None else None


def is_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def is_same_process(pid: int | None, expected_start_time: int | None) -> bool:
    """Verify pid is alive AND (when recorded on Linux) still has the exact same start time."""
    if not is_pid_alive(pid):
        return False
    if expected_start_time is None:
        return True
    actual = get_proc_start_time(pid)
    if actual is None:
        return False
    return actual == expected_start_time


def find_verified_group_pids(pgid: int, leader_start_time: int | None) -> list[int]:
    """Return PIDs belonging to pgid that match the recorded job launch identity (prevents PID reuse kills)."""
    if pgid <= 0 or not is_pgid_alive(pgid):
        return []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return [pgid] if is_pid_alive(pgid) else []

    if leader_start_time is None:
        # Without recorded start time we refuse to guess on reused PIDs
        return []

    # If a process currently exists with pid == pgid and a DIFFERENT start time, pgid was reused!
    leader_stat = _read_linux_proc_stat(pgid)
    if leader_stat is not None and leader_stat[1] != leader_start_time:
        return []

    matched: list[int] = []
    try:
        for entry in proc_root.iterdir():
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            info = _read_linux_proc_stat(pid)
            if info is None:
                continue
            pgrp, start_ticks = info
            if pgrp != pgid:
                continue
            if pid == pgid:
                if start_ticks == leader_start_time:
                    matched.append(pid)
            elif start_ticks >= leader_start_time:
                matched.append(pid)
    except OSError:
        return []
    return matched


def is_pgid_alive(pgid: int) -> bool:
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def force_kill_pgid_sync(pgid: int) -> None:
    """Best-effort synchronous SIGKILL for cancellation-safe emergency cleanup."""
    if pgid <= 0:
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass


async def terminate_verified_orphan_group(
    pgid: int,
    leader_start_time: int | None,
    *,
    grace_sec: float = 5.0,
) -> bool:
    """Terminate only PIDs verified to belong to the original job's process group (never kills reused PIDs)."""
    pids = find_verified_group_pids(pgid, leader_start_time)
    if not pids:
        return False

    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + max(0.0, grace_sec)
    while time.monotonic() < deadline:
        remaining = find_verified_group_pids(pgid, leader_start_time)
        if not remaining:
            return True
        await asyncio.sleep(min(0.1, max(0.01, deadline - time.monotonic())))

    remaining = find_verified_group_pids(pgid, leader_start_time)
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    kill_deadline = time.monotonic() + 2.0
    while time.monotonic() < kill_deadline:
        if not find_verified_group_pids(pgid, leader_start_time):
            break
        await asyncio.sleep(0.05)
    return True


async def wait_for_leader_exit(
    proc: asyncio.subprocess.Process, poll_interval: float = 0.1
) -> int:
    """Wait until the leader process exits, even on Python 3.11 when descendants hold pipes open."""
    if proc.returncode is not None:
        return proc.returncode
    wait_task = asyncio.create_task(proc.wait())
    try:
        while proc.returncode is None:
            done, _ = await asyncio.wait({wait_task}, timeout=poll_interval)
            if done:
                return wait_task.result()
        return proc.returncode
    finally:
        if not wait_task.done():
            wait_task.cancel()
            await asyncio.gather(wait_task, return_exceptions=True)


def _close_subprocess_read_pipes(proc: asyncio.subprocess.Process) -> None:
    """Explicitly close stdout/stderr pipe transports when abandoning stuck readers."""
    transport = getattr(proc, "_transport", None)
    if transport is None:
        return
    for fd in (1, 2):
        try:
            pipe = transport.get_pipe_transport(fd)
            if pipe is not None:
                pipe.close()
        except Exception:
            pass


async def iter_stream_lines(
    stream: asyncio.StreamReader,
    *,
    raw_file: IO[bytes] | None = None,
    on_activity: Callable[[], None] | None = None,
    on_oversized_line: Callable[[], None] | None = None,
    on_write_error: Callable[[OSError], None] | None = None,
    max_line_bytes: int = DEFAULT_STREAM_LIMIT,
    split_cr: bool = False,
) -> AsyncIterator[bytes]:
    """Stream chunks, update activity on every byte receipt, spool raw bytes, and yield bounded lines."""
    buf = bytearray()
    overflow = False

    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        if on_activity is not None:
            on_activity()
        if raw_file is not None:
            try:
                raw_file.write(chunk)
                raw_file.flush()
            except OSError as exc:
                if on_write_error is not None:
                    on_write_error(exc)

        data = chunk.replace(b"\r", b"\n") if split_cr else chunk
        start = 0
        while True:
            nl = data.find(b"\n", start)
            if nl == -1:
                rem = data[start:]
                if not overflow:
                    if len(buf) + len(rem) > max_line_bytes:
                        overflow = True
                        buf.clear()
                        if on_oversized_line is not None:
                            on_oversized_line()
                    else:
                        buf.extend(rem)
                break
            part = data[start:nl]
            start = nl + 1
            if overflow:
                overflow = False
                buf.clear()
                continue
            if len(buf) + len(part) > max_line_bytes:
                buf.clear()
                if on_oversized_line is not None:
                    on_oversized_line()
                continue
            buf.extend(part)
            yield bytes(buf)
            buf.clear()

    if buf and not overflow:
        yield bytes(buf)


async def terminate_pgid(
    pgid: int,
    *,
    proc: asyncio.subprocess.Process | None = None,
    grace_sec: float = 5.0,
) -> None:
    """Terminate an entire process group (SIGTERM -> grace -> SIGKILL), including surviving children."""
    if pgid <= 0 and (proc is None or proc.returncode is not None):
        return

    sent_sigterm = False
    if pgid > 0:
        try:
            os.killpg(pgid, signal.SIGTERM)
            sent_sigterm = True
        except ProcessLookupError:
            pass
        except PermissionError:
            pass

    if not sent_sigterm and proc is not None and proc.returncode is None:
        try:
            proc.terminate()
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + max(0.0, grace_sec)
    while True:
        proc_done = proc is None or proc.returncode is not None
        group_gone = pgid <= 0 or not is_pgid_alive(pgid)
        if proc_done and group_gone:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if not proc_done and proc is not None:
            try:
                await asyncio.wait_for(
                    wait_for_leader_exit(proc, poll_interval=0.05), timeout=min(0.1, remaining)
                )
            except TimeoutError:
                pass
        else:
            await asyncio.sleep(min(0.1, remaining))

    if pgid > 0:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
    elif proc is not None and proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass

    if proc is not None and proc.returncode is None:
        try:
            await asyncio.wait_for(wait_for_leader_exit(proc, poll_interval=0.05), timeout=3.0)
        except TimeoutError:
            pass


async def drain_readers_after_exit(
    pgid: int,
    proc: asyncio.subprocess.Process,
    reader_tasks: list[asyncio.Task[Any]],
    *,
    eof_grace_sec: float = READER_EOF_GRACE_SEC,
    kill_grace_sec: float = 1.0,
) -> None:
    """Drain stdout/stderr after leader exit, clean surviving group members, and close leaked pipes."""
    pending: set[asyncio.Task[Any]] = set(reader_tasks)
    if pending:
        _, pending = await asyncio.wait(pending, timeout=eof_grace_sec)

    if is_pgid_alive(pgid):
        await terminate_pgid(pgid, proc=None, grace_sec=kill_grace_sec)
        if pending:
            _, pending = await asyncio.wait(pending, timeout=eof_grace_sec)

    if pending:
        _close_subprocess_read_pipes(proc)
        for t in pending:
            t.cancel()
    await asyncio.gather(*reader_tasks, return_exceptions=True)
