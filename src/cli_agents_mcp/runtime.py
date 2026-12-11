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
import tempfile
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
JOB_ENV_VAR = "CLI_AGENTS_MCP_JOB_ID"
STATE_ENV_VAR = "CLI_AGENTS_MCP_STATE_ID"
OVERSIZED_PREFIX_BYTES = 256
REPLAY_PREFILTER_BYTES = 64 * 1024
REPLAY_HEADER_SCAN_BYTES = 1024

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


def build_child_env(
    extra_bin_dirs: tuple[str, ...] = (),
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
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
    if extra_env:
        env.update(extra_env)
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


def open_state_root_fd(path: Path) -> int:
    """Ensure state root exists and return a pinned O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC fd."""
    ensure_state_root(path)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    return os.open(path, flags)


def create_private_subdir_at(parent_fd: int, name: str) -> int:
    """Create/open a private 0700 subdir relative to parent_fd without ever following symlinks."""
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
    except FileExistsError:
        pass
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(name, flags, dir_fd=parent_fd)
    except OSError as exc:
        raise OSError(f"Refusing to open non-directory or symlink private subdir '{name}': {exc}") from exc
    try:
        os.fchmod(fd, 0o700)
    except OSError:
        pass
    return fd


def state_id_from_fd(fd: int | None) -> str | None:
    """Return stable '<st_dev>:<st_ino>' identity for a pinned state root directory fd."""
    if fd is None:
        return None
    try:
        st = os.fstat(fd)
        return f"{st.st_dev}:{st.st_ino}"
    except OSError:
        return None


def create_private_temp_dir(prefix: str) -> tuple[Path, int]:
    """Create an owner-only 0700 temp directory outside shared state roots and return (path, pinned_fd)."""
    base_dir: str | None = None
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        try:
            st = os.lstat(xdg)
            if (
                stat.S_ISDIR(st.st_mode)
                and not stat.S_ISLNK(st.st_mode)
                and st.st_uid == os.geteuid()
                and (stat.S_IMODE(st.st_mode) & 0o077) == 0
            ):
                base_dir = xdg
        except OSError:
            base_dir = None

    raw_dir = tempfile.mkdtemp(prefix=prefix, dir=base_dir)
    path = Path(raw_dir)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(path, flags)
    except BaseException:
        try:
            os.rmdir(path)
        except OSError:
            pass
        raise
    try:
        os.fchmod(fd, 0o700)
    except OSError:
        pass
    return path, fd


def cleanup_private_temp_dir(path: Path | None, fd: int | None, filenames: tuple[str, ...] = ()) -> None:
    """Remove known files inside a pinned private temp dir, close its fd, and rmdir."""
    if fd is not None:
        for name in filenames:
            try:
                os.unlink(name, dir_fd=fd)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass
    if path is not None:
        try:
            os.rmdir(path)
        except OSError:
            pass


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
def open_job_dir_fd(
    state_root: int | Path, job_id: str, expected_prefix: str | None = None
) -> Iterator[int | None]:
    """Open a validated job directory relative to a pinned state_root fd (or Path) without symlinks."""
    validate_job_id(job_id, expected_prefix)
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    owned_root_fd: int | None = None
    job_fd: int | None = None
    try:
        if isinstance(state_root, int):
            root_fd = state_root
        else:
            try:
                owned_root_fd = os.open(state_root.resolve(), dir_flags | nofollow)
            except OSError:
                yield None
                return
            root_fd = owned_root_fd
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
        if owned_root_fd is not None:
            try:
                os.close(owned_root_fd)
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


def iter_matching_jsonl_fd(
    fd: int,
    needles: tuple[bytes, ...],
    *,
    max_line_bytes: int = DEFAULT_STREAM_LIMIT,
) -> Iterator[dict[str, Any]]:
    """Stream matching JSONL records from an open regular file fd in bounded memory.

    Lines exceeding REPLAY_PREFILTER_BYTES whose prefix lacks all needles (e.g. huge tool outputs)
    are discarded in O(1) memory without ever buffering or JSON-decoding them.
    """
    buf = bytearray()
    skipping = False
    try:
        with os.fdopen(fd, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                start = 0
                while True:
                    nl = chunk.find(b"\n", start)
                    if nl == -1:
                        rem = chunk[start:]
                        if not skipping:
                            if len(buf) + len(rem) > max_line_bytes:
                                skipping = True
                                buf.clear()
                            else:
                                buf.extend(rem)
                                if len(buf) >= REPLAY_PREFILTER_BYTES and not any(
                                    n in buf[:REPLAY_HEADER_SCAN_BYTES] for n in needles
                                ):
                                    skipping = True
                                    buf.clear()
                        break
                    part = chunk[start:nl]
                    start = nl + 1
                    if skipping:
                        skipping = False
                        buf.clear()
                        continue
                    if len(buf) + len(part) > max_line_bytes:
                        buf.clear()
                        continue
                    buf.extend(part)
                    if any(n in buf for n in needles):
                        try:
                            obj = json.loads(buf.decode("utf-8", errors="replace"))
                            if isinstance(obj, dict):
                                yield obj
                        except json.JSONDecodeError:
                            pass
                    buf.clear()
        if buf and not skipping and any(n in buf for n in needles):
            try:
                obj = json.loads(buf.decode("utf-8", errors="replace"))
                if isinstance(obj, dict):
                    yield obj
            except json.JSONDecodeError:
                pass
    except OSError:
        return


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
    """Non-blocking cross-process flock reservation pinned via O_NOFOLLOW dir_fd (auto-released on crash)."""

    def __init__(self, state_root: int | Path) -> None:
        self._fds: dict[str, int] = {}
        self._locks_fd: int | None = None
        if isinstance(state_root, int):
            self._locks_fd = create_private_subdir_at(state_root, ".locks")
        else:
            root_fd = open_state_root_fd(state_root)
            try:
                self._locks_fd = create_private_subdir_at(root_fd, ".locks")
            finally:
                try:
                    os.close(root_fd)
                except OSError:
                    pass

    def _lock_filename(self, key: str) -> str:
        safe = SAFE_LOCK_KEY_RE.sub("_", key)[:120]
        return f"{safe}.lock"

    def try_acquire(self, key: str) -> bool:
        if not key:
            return True
        if key in self._fds or self._locks_fd is None:
            return False
        flags = (
            os.O_RDWR
            | os.O_CREAT
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            fd = os.open(self._lock_filename(key), flags, 0o600, dir_fd=self._locks_fd)
        except OSError:
            return False
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                os.close(fd)
                return False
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

    def close(self) -> None:
        self.release_all()
        if self._locks_fd is not None:
            try:
                os.close(self._locks_fd)
            except OSError:
                pass
            self._locks_fd = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def has_linux_proc() -> bool:
    return Path("/proc").is_dir()


def _read_linux_proc_stat(pid: int) -> tuple[str, int, int] | None:
    """Return (state, pgrp, starttime_ticks) from /proc/<pid>/stat on Linux, or None if unavailable."""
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
        return fields[0], int(fields[2]), int(fields[19])
    except ValueError:
        return None


def _proc_has_job_marker(pid: int, job_id: str, state_id: str | None = None) -> bool:
    """Return True iff Linux /proc/<pid>/environ matches exact job_id (and state_id when supplied)."""
    if not job_id:
        return False
    job_needle = f"{JOB_ENV_VAR}={job_id}".encode("ascii", errors="ignore")
    state_needle = (
        f"{STATE_ENV_VAR}={state_id}".encode("ascii", errors="ignore") if state_id else None
    )
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return False
    entries = raw.split(b"\x00")
    if job_needle not in entries:
        return False
    if state_needle is not None and state_needle not in entries:
        return False
    return True


def get_proc_start_time(pid: int | None) -> int | None:
    if not pid or pid <= 0:
        return None
    info = _read_linux_proc_stat(pid)
    if info is None or info[0] in ("Z", "X"):
        return None
    return info[2]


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
    """Verify pid is alive (non-zombie) AND matches expected_start_time when recorded on Linux."""
    if not is_pid_alive(pid):
        return False
    if has_linux_proc():
        info = _read_linux_proc_stat(int(pid))  # type: ignore[arg-type]
        if info is None or info[0] in ("Z", "X"):
            return False
        if expected_start_time is not None and info[2] != expected_start_time:
            return False
        return True
    return True


def find_verified_group_pids(
    pgid: int,
    leader_start_time: int | None,
    *,
    job_id: str,
    state_id: str | None = None,
) -> list[int]:
    """Return live non-zombie PIDs in pgid proven via Linux /proc start time + env launch provenance."""
    if pgid <= 0 or not job_id or not is_pgid_alive(pgid):
        return []
    proc_root = Path("/proc")
    if not proc_root.is_dir() or leader_start_time is None:
        # Without /proc + recorded start time we refuse to guess on unverifiable groups
        return []

    # If a non-zombie process exists with pid == pgid and a DIFFERENT start time, pgid was reused
    leader_stat = _read_linux_proc_stat(pgid)
    if leader_stat is not None and leader_stat[0] not in ("Z", "X") and leader_stat[2] != leader_start_time:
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
            proc_state, pgrp, start_ticks = info
            if proc_state in ("Z", "X") or pgrp != pgid:
                continue
            if pid == pgid:
                if start_ticks != leader_start_time:
                    continue
            elif start_ticks < leader_start_time:
                continue
            # Trusted launch provenance: process MUST carry our exact job_id + state_root inode marker
            if _proc_has_job_marker(pid, job_id, state_id=state_id):
                matched.append(pid)
    except OSError:
        return []
    return matched


def is_unverified_legacy_group_live(
    pgid: int,
    leader_start_time: int | None,
    launch_provenance: str | None,
) -> bool:
    """Return True when a live process group cannot be provenance-verified (legacy upgrade or non-Linux).

    Used to block conflicting resume() without authorizing automatic termination signals.
    """
    if pgid <= 0 or not is_pgid_alive(pgid):
        return False
    if not has_linux_proc():
        return True
    if launch_provenance == "env" and leader_start_time is not None:
        # Modern tagged job on Linux: if find_verified_group_pids found nothing, our job is truly gone.
        return False
    # Legacy record without env provenance: check whether leader PID was definitely reused
    if leader_start_time is not None:
        leader_stat = _read_linux_proc_stat(pgid)
        if leader_stat is not None and leader_stat[0] not in ("Z", "X") and leader_stat[2] != leader_start_time:
            return False
    # Check at least one non-zombie member still exists in pgid
    proc_root = Path("/proc")
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            info = _read_linux_proc_stat(int(entry.name))
            if info is not None and info[0] not in ("Z", "X") and info[1] == pgid:
                if leader_start_time is None or info[2] >= leader_start_time:
                    return True
    except OSError:
        return True
    return False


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
    job_id: str,
    state_id: str | None = None,
    grace_sec: float = 5.0,
) -> tuple[str, list[int]]:
    """Terminate only PIDs proven to belong to job_id's process group.

    Returns (outcome, remaining_pids) where outcome is:
      - "already_exited": no verified live members existed
      - "terminated": all verified live members exited
      - "still_alive": verified live members survived past SIGKILL (e.g. PermissionError / D-state)
    """
    pids = find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
    if not pids:
        return "already_exited", []

    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + max(0.0, grace_sec)
    while time.monotonic() < deadline:
        remaining = find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
        if not remaining:
            return "terminated", []
        await asyncio.sleep(min(0.1, max(0.01, deadline - time.monotonic())))

    remaining = find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    kill_deadline = time.monotonic() + 2.0
    while time.monotonic() < kill_deadline:
        remaining = find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
        if not remaining:
            return "terminated", []
        await asyncio.sleep(0.05)

    remaining = find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
    if not remaining:
        return "terminated", []
    return "still_alive", remaining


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
    on_oversized_line: Callable[[bytes], None] | None = None,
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
                        prefix = bytes(buf[:OVERSIZED_PREFIX_BYTES])
                        if len(prefix) < OVERSIZED_PREFIX_BYTES:
                            prefix += rem[: OVERSIZED_PREFIX_BYTES - len(prefix)]
                        overflow = True
                        buf.clear()
                        if on_oversized_line is not None:
                            on_oversized_line(prefix)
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
                prefix = bytes(buf[:OVERSIZED_PREFIX_BYTES])
                if len(prefix) < OVERSIZED_PREFIX_BYTES:
                    prefix += part[: OVERSIZED_PREFIX_BYTES - len(prefix)]
                buf.clear()
                if on_oversized_line is not None:
                    on_oversized_line(prefix)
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
