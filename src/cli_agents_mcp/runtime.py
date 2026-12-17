"""Shared low-level process, streaming, locking, persistence, and parsing helpers."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import math
import os
import re
import shutil
import signal
import stat
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, TypeVar

DEFAULT_IDLE_TIMEOUT_SEC = 600
MODEL_DISCOVERY_TIMEOUT_SEC = 20.0
DEFAULT_STREAM_LIMIT = 16 * 1024 * 1024  # 16 MiB cap per parsed JSONL line
MAX_REPLAY_MATCH_LINE_BYTES = 64 * 1024 * 1024  # 64 MiB cap per matching replay record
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
CALL_CHAIN_ENV_VAR = "CLI_AGENTS_MCP_CALL_CHAIN"
MAX_DEPTH_ENV_VAR = "CLI_AGENTS_MCP_MAX_DEPTH"
DEFAULT_MAX_CALL_DEPTH = 2
STRIPPED_CHILD_ENV_PREFIXES = ("HERDR_",)
OVERSIZED_PREFIX_BYTES = 1024
REPLAY_PREFILTER_BYTES = 64 * 1024
REPLAY_HEADER_SCAN_BYTES = 1024

JOB_ID_RE = re.compile(r"^[a-z]+-[0-9a-f]{6,32}$")
SAFE_LOCK_KEY_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")

ProgressCallback = Callable[[int, str], Awaitable[None]]
_T = TypeVar("_T")


async def wait_for_models(cli: str, query: Awaitable[_T]) -> _T:
    """Bound a whole discovery request, including any concurrent config lookup."""
    try:
        return await asyncio.wait_for(query, timeout=MODEL_DISCOVERY_TIMEOUT_SEC)
    except TimeoutError as exc:
        raise TimeoutError(f"{cli} model discovery timed out after {MODEL_DISCOVERY_TIMEOUT_SEC:g}s") from exc


def resolve_add_dirs(cwd: Path, add_dirs: list[str] | None) -> list[str] | None:
    """Resolve additional directories against the job, not the MCP server."""
    if add_dirs is None:
        return None
    resolved = []
    for entry in add_dirs:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("add_dirs entries must be non-empty directory paths.")
        directory = (cwd / Path(entry).expanduser()).resolve()
        if not directory.is_dir():
            raise ValueError(f"add_dirs entry does not exist or is not a directory: {directory}")
        resolved.append(str(directory))
    return resolved


def restore_hint(cli: str, job_id: str, session_id: str | None) -> str:
    if not session_id:
        return "No session ID recorded. Check CLI startup and start a new job."
    return f"Try {cli}_resume(job_id='{job_id}', mode='restore') to continue."


def sanitize_utf8_text(text: str) -> str:
    """Replace lone UTF-16 surrogates (U+D800..U+DFFF) with U+FFFD so UTF-8 encode never raises."""
    if not text:
        return text
    return _SURROGATE_RE.sub("\ufffd", text)


def truncate_text(text: str, limit: int) -> str:
    """Sanitize lone surrogates, collapse whitespace, and truncate text to a single compact line."""
    compact = " ".join(sanitize_utf8_text(text).split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 1)] + "…"


def safe_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, float) and not math.isfinite(value):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def _read_linux_proc_env_vars(pid: int, keys: tuple[str, ...]) -> dict[str, str]:
    """Read selected environment variables from /proc/<pid>/environ on Linux."""
    found: dict[str, str] = {}
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return found
    prefixes = tuple((k, f"{k}=".encode("ascii")) for k in keys)
    for entry in raw.split(b"\x00"):
        for key, prefix in prefixes:
            if key not in found and entry.startswith(prefix):
                found[key] = entry[len(prefix) :].decode("utf-8", errors="replace")
    return found


def _parse_nonneg_int(raw: str | None) -> int | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        val = int(str(raw).strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def _inherit_call_chain_vars() -> tuple[str, int | None]:
    """Read CALL_CHAIN and MAX_DEPTH from os.environ, walking Linux /proc ancestors (including PID 1) if stripped."""
    raw_chain = str(os.environ.get(CALL_CHAIN_ENV_VAR, "") or "")
    parsed_max = _parse_nonneg_int(os.environ.get(MAX_DEPTH_ENV_VAR))
    if (not raw_chain.strip() or parsed_max is None) and has_linux_proc():
        seen: set[int] = set()
        cur_pid = os.getpid()
        for _ in range(16):
            info = _read_linux_proc_stat(cur_pid)
            if info is None:
                break
            ppid = info[1]
            if ppid <= 0 or ppid == cur_pid or ppid in seen:
                break
            seen.add(ppid)
            anc = _read_linux_proc_env_vars(ppid, (CALL_CHAIN_ENV_VAR, MAX_DEPTH_ENV_VAR))
            if not raw_chain.strip() and anc.get(CALL_CHAIN_ENV_VAR, "").strip():
                raw_chain = anc[CALL_CHAIN_ENV_VAR]
            if parsed_max is None:
                anc_max = _parse_nonneg_int(anc.get(MAX_DEPTH_ENV_VAR))
                if anc_max is not None:
                    parsed_max = anc_max
            if (raw_chain.strip() and parsed_max is not None) or ppid == 1:
                break
            cur_pid = ppid
    return raw_chain, parsed_max


def parse_events_ident(raw: Any) -> tuple[int, int] | None:
    """Parse persisted events_ident; None -> absent (legacy), malformed non-None -> (-1, -1) fail-closed."""
    if raw is None:
        return None
    if (
        isinstance(raw, list)
        and len(raw) == 2
        and isinstance(raw[0], int)
        and not isinstance(raw[0], bool)
        and isinstance(raw[1], int)
        and not isinstance(raw[1], bool)
        and raw[0] >= 0
        and raw[1] >= 0
    ):
        return (raw[0], raw[1])
    return (-1, -1)


def guard_call_chain_env(
    cli_name: str, env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Block direct/indirect recursive CLI cycles and excessive nesting; return child env overrides.

    When `env is None`, reads os.environ and falls back to walking Linux /proc/<ppid>/environ
    ancestors (up to 16 hops) so stripped MCP client environments (e.g. rmcp-client / stdio_client)
    cannot bypass the recursion guard. Propagates both CALL_CHAIN and explicit/inherited MAX_DEPTH.
    """
    token = cli_name.strip().lower()
    if env is None:
        raw_chain, explicit_max = _inherit_call_chain_vars()
    else:
        raw_chain = str(env.get(CALL_CHAIN_ENV_VAR, "") or "")
        explicit_max = _parse_nonneg_int(env.get(MAX_DEPTH_ENV_VAR))

    chain = [part.strip().lower() for part in raw_chain.split(",") if part.strip()]
    max_depth = explicit_max if explicit_max is not None else DEFAULT_MAX_CALL_DEPTH

    if token in chain:
        raise ValueError(
            f"Recursive CLI invocation blocked: '{cli_name}' is already active in "
            f"{CALL_CHAIN_ENV_VAR}='{raw_chain}'."
        )
    if len(chain) >= max_depth:
        raise ValueError(
            f"Nested CLI call depth limit exceeded "
            f"({len(chain)} >= {MAX_DEPTH_ENV_VAR}={max_depth}; chain='{raw_chain}')."
        )
    out = {CALL_CHAIN_ENV_VAR: ",".join([*chain, token])}
    if explicit_max is not None:
        out[MAX_DEPTH_ENV_VAR] = str(explicit_max)
    return out


def guard_and_extend_call_chain(
    cli_name: str, env: Mapping[str, str] | None = None
) -> str:
    """Block direct/indirect recursive CLI cycles and excessive nesting; return extended call chain."""
    return guard_call_chain_env(cli_name, env=env)[CALL_CHAIN_ENV_VAR]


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
    """Preserve environment (excluding parent HERDR_* pane context) and prepend absolute bin dirs to PATH."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not any(k.upper().startswith(prefix) for prefix in STRIPPED_CHILD_ENV_PREFIXES)
    }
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


def create_private_subdir_at(parent_fd: int, name: str, *, exist_ok: bool = True) -> int:
    """Create/open a private 0700 subdir relative to parent_fd without ever following symlinks."""
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
    except FileExistsError:
        if not exist_ok:
            raise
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


def read_artifact_bytes(dir_fd: int, filename: str) -> bytes:
    """Read raw bytes from a verified regular file inside dir_fd (no symlinks, no FIFO hang, no FD leak)."""
    fd = open_regular_read_fd(dir_fd, filename)
    if fd is None:
        return b""
    try:
        fobj = os.fdopen(fd, "rb")
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    try:
        with fobj:
            return fobj.read()
    except OSError:
        return b""


def read_artifact_text(dir_fd: int, filename: str) -> str:
    """Read UTF-8 text from a verified regular file inside dir_fd (no symlinks, no FIFO hang, no FD leak)."""
    raw = read_artifact_bytes(dir_fd, filename)
    return raw.decode("utf-8", errors="replace") if raw else ""


def stat_regular_ident_at(dir_fd: int, filename: str) -> tuple[int, int] | None:
    """Return (st_dev, st_ino) for a regular non-symlink file inside dir_fd, or None."""
    try:
        st = os.lstat(filename, dir_fd=dir_fd)
        if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
            return None
        return (st.st_dev, st.st_ino)
    except OSError:
        return None


def verify_path_matches_ident(
    expected_ident: tuple[int, int] | None, advertised_path: Path
) -> Path | None:
    """Return advertised_path iff os.lstat(advertised_path) is a regular file matching expected_ident."""
    if expected_ident is None:
        return None
    try:
        st = os.lstat(advertised_path)
        if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
            return None
        return advertised_path if (st.st_dev, st.st_ino) == expected_ident else None
    except OSError:
        return None


def verify_artifact_path_matches_fd(
    dir_fd: int, filename: str, advertised_path: Path
) -> Path | None:
    """Return advertised_path iff it resolves (without final symlink) to the same regular inode as (dir_fd, filename)."""
    return verify_path_matches_ident(stat_regular_ident_at(dir_fd, filename), advertised_path)


def iter_matching_jsonl_file(
    fobj: IO[bytes],
    needles: tuple[bytes, ...],
    *,
    max_line_bytes: int = MAX_REPLAY_MATCH_LINE_BYTES,
    exclude_header_needles: tuple[bytes, ...] = (),
    header_filter: Callable[[bytes], bool] | None = None,
    oversized_match_needles: tuple[bytes, ...] = (),
    oversized_exclude_needles: tuple[bytes, ...] = (),
    oversized_exclude_header_guard: Callable[[bytes], bool] | None = None,
    on_oversized_match: Callable[[bytes], None] | None = None,
    on_read_error: Callable[[OSError], None] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream matching JSONL records from an owned binary file object in bounded memory.

    Takes ownership of closing fobj via `with fobj:`. Lines exceeding REPLAY_PREFILTER_BYTES
    whose header fails matching are discarded in O(1) memory. Matching lines exceeding
    max_line_bytes invoke on_oversized_match(prefix) (when oversized_match_needles is supplied,
    only if at least one match needle appears anywhere in the skipped line via O(1) overlap scan,
    and no needle in oversized_exclude_needles appears unless oversized_exclude_header_guard(prefix)
    already confirmed the record is an assistant message). Any OSError invokes on_read_error(exc).
    """
    buf = bytearray()
    skipping = False
    header_checked = False
    skip_scanning = False
    skip_matched = False
    skip_check_exclude = False
    skip_excluded = False
    skip_prefix = b""
    skip_tail = b""
    skip_ex_tail = b""
    match_overlap = max((len(n) - 1 for n in oversized_match_needles), default=0)
    exclude_overlap = max((len(n) - 1 for n in oversized_exclude_needles), default=0)

    def _header_matches(header: bytes) -> bool:
        if header_filter is not None:
            return header_filter(header)
        return any(n in header for n in needles) and not any(ex in header for ex in exclude_header_needles)

    def _scan_match(data: bytes) -> bool:
        return any(n in data for n in oversized_match_needles)

    def _scan_exclude(data: bytes) -> bool:
        return any(ex in data for ex in oversized_exclude_needles)

    def _should_check_exclude(prefix: bytes) -> bool:
        if not oversized_exclude_needles:
            return False
        if oversized_exclude_header_guard is not None and oversized_exclude_header_guard(prefix):
            return False
        return True

    try:
        with fobj:
            while True:
                chunk = fobj.read(65536)
                if not chunk:
                    break
                start = 0
                while True:
                    nl = chunk.find(b"\n", start)
                    if nl == -1:
                        rem = chunk[start:]
                        if skipping:
                            if skip_scanning:
                                if not skip_matched:
                                    window = skip_tail + rem
                                    if _scan_match(window):
                                        skip_matched = True
                                        skip_tail = b""
                                    elif match_overlap > 0:
                                        skip_tail = window[-match_overlap:]
                                if skip_check_exclude and not skip_excluded:
                                    ex_window = skip_ex_tail + rem
                                    if _scan_exclude(ex_window):
                                        skip_excluded = True
                                        skip_ex_tail = b""
                                    elif exclude_overlap > 0:
                                        skip_ex_tail = ex_window[-exclude_overlap:]
                        else:
                            if len(buf) + len(rem) > max_line_bytes:
                                prefix = bytes(buf[:REPLAY_HEADER_SCAN_BYTES])
                                if len(prefix) < REPLAY_HEADER_SCAN_BYTES:
                                    prefix += rem[: REPLAY_HEADER_SCAN_BYTES - len(prefix)]
                                if on_oversized_match is not None and _header_matches(prefix):
                                    need_scan = bool(oversized_match_needles) or _should_check_exclude(prefix)
                                    if need_scan:
                                        skip_scanning = True
                                        skip_prefix = prefix
                                        buf_bytes = bytes(buf)
                                        if oversized_match_needles:
                                            buf_tail = bytes(buf[-match_overlap:]) if match_overlap > 0 else b""
                                            if _scan_match(buf_bytes) or _scan_match(buf_tail + rem):
                                                skip_matched = True
                                                skip_tail = b""
                                            elif match_overlap > 0:
                                                skip_tail = (buf_tail + rem)[-match_overlap:]
                                        else:
                                            skip_matched = True
                                        skip_check_exclude = _should_check_exclude(prefix)
                                        if skip_check_exclude:
                                            ex_buf_tail = (
                                                bytes(buf[-exclude_overlap:]) if exclude_overlap > 0 else b""
                                            )
                                            if _scan_exclude(buf_bytes) or _scan_exclude(ex_buf_tail + rem):
                                                skip_excluded = True
                                                skip_ex_tail = b""
                                            elif exclude_overlap > 0:
                                                skip_ex_tail = (ex_buf_tail + rem)[-exclude_overlap:]
                                    else:
                                        on_oversized_match(prefix)
                                skipping = True
                                buf.clear()
                                header_checked = False
                            else:
                                buf.extend(rem)
                                if not header_checked and len(buf) >= REPLAY_PREFILTER_BYTES:
                                    if not _header_matches(bytes(buf[:REPLAY_HEADER_SCAN_BYTES])):
                                        skipping = True
                                        buf.clear()
                                    else:
                                        header_checked = True
                        break
                    part = chunk[start:nl]
                    start = nl + 1
                    if skipping:
                        if skip_scanning:
                            if not skip_matched and _scan_match(skip_tail + part):
                                skip_matched = True
                            if (
                                skip_check_exclude
                                and not skip_excluded
                                and _scan_exclude(skip_ex_tail + part)
                            ):
                                skip_excluded = True
                            if skip_matched and not skip_excluded and on_oversized_match is not None:
                                on_oversized_match(skip_prefix)
                        skipping = False
                        skip_scanning = False
                        skip_matched = False
                        skip_check_exclude = False
                        skip_excluded = False
                        skip_prefix = b""
                        skip_tail = b""
                        skip_ex_tail = b""
                        header_checked = False
                        buf.clear()
                        continue
                    if len(buf) + len(part) > max_line_bytes:
                        prefix = bytes(buf[:REPLAY_HEADER_SCAN_BYTES])
                        if len(prefix) < REPLAY_HEADER_SCAN_BYTES:
                            prefix += part[: REPLAY_HEADER_SCAN_BYTES - len(prefix)]
                        if on_oversized_match is not None and _header_matches(prefix):
                            buf_bytes = bytes(buf)
                            matched = True
                            if oversized_match_needles:
                                buf_tail = bytes(buf[-match_overlap:]) if match_overlap > 0 else b""
                                matched = _scan_match(buf_bytes) or _scan_match(buf_tail + part)
                            excluded = False
                            if matched and _should_check_exclude(prefix):
                                ex_buf_tail = bytes(buf[-exclude_overlap:]) if exclude_overlap > 0 else b""
                                excluded = _scan_exclude(buf_bytes) or _scan_exclude(ex_buf_tail + part)
                            if matched and not excluded:
                                on_oversized_match(prefix)
                        buf.clear()
                        header_checked = False
                        continue
                    buf.extend(part)
                    if any(n in buf for n in needles):
                        try:
                            obj = json.loads(buf.decode("utf-8", errors="replace"))
                            if isinstance(obj, dict):
                                yield obj
                        except (json.JSONDecodeError, ValueError, RecursionError):
                            pass
                    buf.clear()
                    header_checked = False
            if (
                skipping
                and skip_scanning
                and skip_matched
                and not skip_excluded
                and on_oversized_match is not None
            ):
                on_oversized_match(skip_prefix)
            elif buf and not skipping and any(n in buf for n in needles):
                try:
                    obj = json.loads(buf.decode("utf-8", errors="replace"))
                    if isinstance(obj, dict):
                        yield obj
                except (json.JSONDecodeError, ValueError, RecursionError):
                    pass
    except OSError as exc:
        if on_read_error is not None:
            on_read_error(exc)
        return


def iter_matching_jsonl_fd(
    fd: int,
    needles: tuple[bytes, ...],
    *,
    max_line_bytes: int = MAX_REPLAY_MATCH_LINE_BYTES,
    exclude_header_needles: tuple[bytes, ...] = (),
    header_filter: Callable[[bytes], bool] | None = None,
    oversized_match_needles: tuple[bytes, ...] = (),
    oversized_exclude_needles: tuple[bytes, ...] = (),
    oversized_exclude_header_guard: Callable[[bytes], bool] | None = None,
    on_oversized_match: Callable[[bytes], None] | None = None,
    on_read_error: Callable[[OSError], None] | None = None,
) -> Iterator[dict[str, Any]]:
    """Transfer fd ownership into a file object and stream matching JSONL records."""
    try:
        fobj = os.fdopen(fd, "rb")
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    yield from iter_matching_jsonl_file(
        fobj,
        needles,
        max_line_bytes=max_line_bytes,
        exclude_header_needles=exclude_header_needles,
        header_filter=header_filter,
        oversized_match_needles=oversized_match_needles,
        oversized_exclude_needles=oversized_exclude_needles,
        oversized_exclude_header_guard=oversized_exclude_header_guard,
        on_oversized_match=on_oversized_match,
        on_read_error=on_read_error,
    )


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
    content = sanitize_utf8_text(content)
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


def supports_proc_self_fd() -> bool:
    return Path("/proc/self/fd").is_dir()


_PIDFD_UNAVAILABLE_ERRNOS = (errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM)


def _has_pidfd_support() -> bool:
    """Probe runtime pidfd_open + pidfd_send_signal support (not just Python hasattr)."""
    if not (hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal") and has_linux_proc()):
        return False
    fd: int | None = None
    try:
        fd = os.pidfd_open(os.getpid(), 0)
        signal.pidfd_send_signal(fd, 0)
        return True
    except OSError:
        return False
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _pidfd_matches_pid(pidfd: int, pid: int) -> bool:
    """Return True iff /proc/self/fdinfo/<pidfd> still reports exact live Pid:<tab><pid>."""
    try:
        raw = Path(f"/proc/self/fdinfo/{pidfd}").read_text(encoding="ascii", errors="replace")
    except OSError:
        return False
    target = f"Pid:\t{pid}"
    for line in raw.splitlines():
        if line.strip() == target:
            return True
    return False


def _read_linux_proc_stat(pid: int) -> tuple[str, int, int, int] | None:
    """Return (state, ppid, pgrp, starttime_ticks) from /proc/<pid>/stat on Linux, or None if unavailable."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen == -1:
        return None
    fields = raw[rparen + 2 :].split()
    # After ')': fields[0]=state (field 3), fields[1]=ppid (field 4), fields[2]=pgrp (field 5), fields[19]=starttime (field 22)
    if len(fields) <= 19:
        return None
    try:
        return fields[0], int(fields[1]), int(fields[2]), int(fields[19])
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
    return info[3]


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
        if expected_start_time is not None and info[3] != expected_start_time:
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
    if leader_stat is not None and leader_stat[0] not in ("Z", "X") and leader_stat[3] != leader_start_time:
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
            proc_state, _, pgrp, start_ticks = info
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


def find_live_group_pids(pgid: int, leader_start_time: int | None = None) -> list[int]:
    """Return live non-zombie PIDs in pgid on Linux (empty if dead or leader PID was replaced)."""
    if pgid <= 0 or not is_pgid_alive(pgid):
        return []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    if leader_start_time is not None:
        leader_stat = _read_linux_proc_stat(pgid)
        if leader_stat is not None and leader_stat[0] not in ("Z", "X") and leader_stat[3] != leader_start_time:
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
            proc_state, _, pgrp, start_ticks = info
            if proc_state in ("Z", "X") or pgrp != pgid:
                continue
            if leader_start_time is not None:
                if pid == pgid and start_ticks != leader_start_time:
                    continue
                if pid != pgid and start_ticks < leader_start_time:
                    continue
            matched.append(pid)
    except OSError:
        return []
    return matched


def has_live_group_members(pgid: int) -> bool:
    """Return True iff pgid still has at least one live non-zombie member (fail-closed without /proc)."""
    if pgid <= 0 or not is_pgid_alive(pgid):
        return False
    if not has_linux_proc():
        return True
    proc_root = Path("/proc")
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            info = _read_linux_proc_stat(int(entry.name))
            if info is not None and info[0] not in ("Z", "X") and info[2] == pgid:
                return True
    except OSError:
        return True
    return False


is_group_live = has_live_group_members


def find_verified_job_pids(job_id: str, state_id: str | None = None) -> list[int]:
    """Return live non-zombie PIDs carrying exact (job_id, state_id) env markers on Linux."""
    if not job_id or not has_linux_proc():
        return []
    proc_root = Path("/proc")
    my_pid = os.getpid()
    matched: list[int] = []
    try:
        for entry in proc_root.iterdir():
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            if pid == my_pid:
                continue
            if not _proc_has_job_marker(pid, job_id, state_id=state_id):
                continue
            info = _read_linux_proc_stat(pid)
            if info is not None and info[0] not in ("Z", "X"):
                matched.append(pid)
    except OSError:
        return []
    return matched


def _open_verified_job_pidfds(
    job_id: str,
    state_id: str | None = None,
) -> tuple[list[tuple[int, int]], bool]:
    """Bind live non-zombie processes matching exact (job_id, state_id) env markers to open pidfds."""
    if not job_id or not _has_pidfd_support():
        return [], False
    proc_root = Path("/proc")
    pairs: list[tuple[int, int]] = []
    my_pid = os.getpid()
    try:
        for entry in proc_root.iterdir():
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            if pid == my_pid:
                continue
            if not _proc_has_job_marker(pid, job_id, state_id=state_id):
                continue
            info1 = _read_linux_proc_stat(pid)
            if info1 is None or info1[0] in ("Z", "X"):
                continue
            try:
                pidfd = os.pidfd_open(pid, 0)
            except OSError as exc:
                if exc.errno in _PIDFD_UNAVAILABLE_ERRNOS:
                    for _, fd in pairs:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    return [], False
                continue
            verified = False
            try:
                info2 = _read_linux_proc_stat(pid)
                if (
                    info2 is not None
                    and info2[0] not in ("Z", "X")
                    and info2[3] == info1[3]
                    and _proc_has_job_marker(pid, job_id, state_id=state_id)
                    and _pidfd_matches_pid(pidfd, pid)
                ):
                    verified = True
            finally:
                if not verified:
                    try:
                        os.close(pidfd)
                    except OSError:
                        pass
            if verified:
                pairs.append((pid, pidfd))
    except OSError:
        for _, fd in pairs:
            try:
                os.close(fd)
            except OSError:
                pass
        return [], True
    except BaseException:
        for _, fd in pairs:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    return pairs, True


async def terminate_stray_job_processes(
    job_id: str,
    state_id: str | None = None,
    *,
    grace_sec: float = 1.0,
) -> bool:
    """Terminate any stray processes carrying exact (job_id, state_id) after a cancelled spawn."""
    pairs, pidfd_ok = _open_verified_job_pidfds(job_id, state_id=state_id)
    if not pidfd_ok:
        return False
    if not pairs:
        return True
    try:
        for _, pidfd in pairs:
            try:
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            except OSError:
                pass
    finally:
        for _, pidfd in pairs:
            try:
                os.close(pidfd)
            except OSError:
                pass

    deadline = time.monotonic() + max(0.0, grace_sec)
    while time.monotonic() < deadline:
        check_pairs, ok = _open_verified_job_pidfds(job_id, state_id=state_id)
        for _, fd in check_pairs:
            try:
                os.close(fd)
            except OSError:
                pass
        if not ok or not check_pairs:
            return ok
        await asyncio.sleep(min(0.1, max(0.01, deadline - time.monotonic())))

    kill_pairs, ok = _open_verified_job_pidfds(job_id, state_id=state_id)
    if not ok:
        return False
    if kill_pairs:
        kill_pidfd_unsupported = False
        try:
            for _, pidfd in kill_pairs:
                try:
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                except OSError as exc:
                    if exc.errno in _PIDFD_UNAVAILABLE_ERRNOS:
                        kill_pidfd_unsupported = True
                        break
        finally:
            for _, pidfd in kill_pairs:
                try:
                    os.close(pidfd)
                except OSError:
                    pass
        if kill_pidfd_unsupported:
            return False
        kill_deadline = time.monotonic() + 1.0
        while time.monotonic() < kill_deadline:
            check_pairs, ok = _open_verified_job_pidfds(job_id, state_id=state_id)
            for _, fd in check_pairs:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if not ok or not check_pairs:
                return ok
            await asyncio.sleep(0.05)

    final_pairs, ok = _open_verified_job_pidfds(job_id, state_id=state_id)
    for _, fd in final_pairs:
        try:
            os.close(fd)
        except OSError:
            pass
    return ok and not final_pairs


def _open_verified_group_pidfds(
    pgid: int,
    leader_start_time: int | None,
    *,
    job_id: str,
    state_id: str | None = None,
) -> tuple[list[tuple[int, int]], bool]:
    """Bind provenance-verified group members to open pidfds to eliminate PID-reuse signalling races.

    Returns ([(pid, pidfd), ...], pidfd_supported). Caller MUST close every returned pidfd.
    """
    if pgid <= 0 or not job_id or not is_pgid_alive(pgid):
        return [], True
    if not _has_pidfd_support() or leader_start_time is None:
        return [], False

    leader_stat = _read_linux_proc_stat(pgid)
    if leader_stat is not None and leader_stat[0] not in ("Z", "X") and leader_stat[3] != leader_start_time:
        return [], True

    proc_root = Path("/proc")
    pairs: list[tuple[int, int]] = []
    try:
        for entry in proc_root.iterdir():
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            info1 = _read_linux_proc_stat(pid)
            if info1 is None:
                continue
            proc_state1, _, pgrp1, start_ticks1 = info1
            if proc_state1 in ("Z", "X") or pgrp1 != pgid:
                continue
            if pid == pgid:
                if start_ticks1 != leader_start_time:
                    continue
            elif start_ticks1 < leader_start_time:
                continue

            try:
                pidfd = os.pidfd_open(pid, 0)
            except OSError as exc:
                if exc.errno in _PIDFD_UNAVAILABLE_ERRNOS:
                    for _, fd in pairs:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    return [], False
                continue

            verified = False
            try:
                info2 = _read_linux_proc_stat(pid)
                if (
                    info2 is not None
                    and info2[0] not in ("Z", "X")
                    and info2[2] == pgid
                    and info2[3] == start_ticks1
                    and _proc_has_job_marker(pid, job_id, state_id=state_id)
                    and _pidfd_matches_pid(pidfd, pid)
                ):
                    verified = True
            finally:
                if not verified:
                    try:
                        os.close(pidfd)
                    except OSError:
                        pass
            if verified:
                pairs.append((pid, pidfd))
    except OSError:
        for _, fd in pairs:
            try:
                os.close(fd)
            except OSError:
                pass
        return [], True
    except BaseException:
        for _, fd in pairs:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    return pairs, True


def is_unverified_legacy_group_live(
    pgid: int,
    leader_start_time: int | None,
    launch_provenance: str | None = None,
) -> bool:
    """Return True when any unverified live non-zombie group member remains in pgid.

    Covers legacy pre-upgrade records, non-Linux hosts, AND modern jobs whose helpers stripped
    env provenance markers. Blocks conflicting resume()/wait() without authorizing automatic signals.
    """
    _ = launch_provenance
    if pgid <= 0 or not is_pgid_alive(pgid):
        return False
    if not has_linux_proc():
        return True
    if leader_start_time is not None:
        leader_stat = _read_linux_proc_stat(pgid)
        if leader_stat is not None and leader_stat[0] not in ("Z", "X") and leader_stat[3] != leader_start_time:
            return False
    proc_root = Path("/proc")
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            info = _read_linux_proc_stat(pid)
            if info is not None and info[0] not in ("Z", "X") and info[2] == pgid:
                if leader_start_time is None:
                    return True
                if pid == pgid:
                    if info[3] == leader_start_time:
                        return True
                elif info[3] >= leader_start_time:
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


def force_kill_pgid_sync(
    pgid: int,
    *,
    proc: asyncio.subprocess.Process | None = None,
    leader_start_time: int | None = None,
    job_id: str | None = None,
    state_id: str | None = None,
) -> None:
    """Best-effort synchronous SIGKILL using the same verified-identity discipline as terminate_pgid."""
    if proc is None and job_id is None and leader_start_time is None:
        return
    _signal_live_proc_and_group(
        pgid,
        signal.SIGKILL,
        proc=proc,
        leader_start_time=leader_start_time,
        job_id=job_id,
        state_id=state_id,
    )


async def terminate_verified_orphan_group(
    pgid: int,
    leader_start_time: int | None,
    *,
    job_id: str,
    state_id: str | None = None,
    grace_sec: float = 5.0,
) -> tuple[str, list[int]]:
    """Terminate only PIDs bound to verified pidfds belonging to job_id's process group.

    Returns (outcome, remaining_pids) where outcome is:
      - "already_exited": no verified or unverified live group members existed
      - "terminated": all verified live members exited and no unverified group members remain
      - "still_alive": verified live members survived past SIGKILL (e.g. PermissionError / D-state)
      - "unverified_remaining": no env-verified members remain, but unverified group members are still live
      - "pidfd_unavailable": pidfd_open/pidfd_send_signal unavailable; automatic signals withheld
    """
    if pgid <= 0 or not is_pgid_alive(pgid):
        return "already_exited", []

    pairs, pidfd_ok = _open_verified_group_pidfds(
        pgid, leader_start_time, job_id=job_id, state_id=state_id
    )
    if not pidfd_ok:
        remaining = (
            find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
            or find_live_group_pids(pgid, leader_start_time)
            or ([pgid] if is_pgid_alive(pgid) else [])
        )
        return ("pidfd_unavailable", remaining) if remaining else ("already_exited", [])

    if not pairs:
        unverified = find_live_group_pids(pgid, leader_start_time)
        if unverified:
            return "unverified_remaining", unverified
        if is_unverified_legacy_group_live(pgid, leader_start_time):
            return "unverified_remaining", [pgid]
        return "already_exited", []

    pidfd_send_unsupported = False
    try:
        for _, pidfd in pairs:
            try:
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            except OSError as exc:
                if exc.errno in _PIDFD_UNAVAILABLE_ERRNOS:
                    pidfd_send_unsupported = True
                    break
    finally:
        for _, pidfd in pairs:
            try:
                os.close(pidfd)
            except OSError:
                pass
    if pidfd_send_unsupported:
        remaining = (
            find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
            or find_live_group_pids(pgid, leader_start_time)
            or ([pgid] if is_pgid_alive(pgid) else [])
        )
        return ("pidfd_unavailable", remaining) if remaining else ("already_exited", [])

    deadline = time.monotonic() + max(0.0, grace_sec)
    while time.monotonic() < deadline:
        remaining = find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
        if not remaining:
            break
        await asyncio.sleep(min(0.1, max(0.01, deadline - time.monotonic())))

    kill_pairs, kill_pidfd_ok = _open_verified_group_pidfds(
        pgid, leader_start_time, job_id=job_id, state_id=state_id
    )
    if not kill_pidfd_ok:
        remaining = (
            find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
            or find_live_group_pids(pgid, leader_start_time)
            or ([pgid] if is_pgid_alive(pgid) else [])
        )
        return ("pidfd_unavailable", remaining) if remaining else ("terminated", [])

    if kill_pairs:
        kill_pidfd_unsupported = False
        try:
            for _, pidfd in kill_pairs:
                try:
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                except OSError as exc:
                    if exc.errno in _PIDFD_UNAVAILABLE_ERRNOS:
                        kill_pidfd_unsupported = True
                        break
        finally:
            for _, pidfd in kill_pairs:
                try:
                    os.close(pidfd)
                except OSError:
                    pass
        if kill_pidfd_unsupported:
            remaining = (
                find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
                or find_live_group_pids(pgid, leader_start_time)
                or ([pgid] if is_pgid_alive(pgid) else [])
            )
            return ("pidfd_unavailable", remaining) if remaining else ("terminated", [])

        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            remaining = find_verified_group_pids(pgid, leader_start_time, job_id=job_id, state_id=state_id)
            if not remaining:
                break
            await asyncio.sleep(0.05)

    remaining_verified = find_verified_group_pids(
        pgid, leader_start_time, job_id=job_id, state_id=state_id
    )
    if remaining_verified:
        return "still_alive", remaining_verified

    remaining_unverified = find_live_group_pids(pgid, leader_start_time)
    if remaining_unverified:
        return "unverified_remaining", remaining_unverified
    if is_unverified_legacy_group_live(pgid, leader_start_time):
        return "unverified_remaining", [pgid]
    return "terminated", []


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


def close_subprocess_read_pipes(proc: asyncio.subprocess.Process) -> None:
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


_close_subprocess_read_pipes = close_subprocess_read_pipes


@dataclass
class AgentReplay:
    """Text and completion evidence for Pi-style message_end/agent_end streams."""

    text: str = ""
    assistant_seen: bool = False
    terminal: bool | None = None
    stop_reason: str | None = None
    skipped_msg: bool = False
    skipped_agent_end: bool = False
    read_error: bool = False
    transient: bool = False
    ident: tuple[int, int] | None = None

    def record(self, message: dict[str, Any], text: str) -> None:
        self.assistant_seen = True
        reason = message.get("stopReason")
        if isinstance(reason, str) and reason:
            self.stop_reason = sanitize_utf8_text(reason)
        self.text = text
        self.skipped_msg = self.skipped_agent_end = False

    def failed_to_recover(self, oversized_msg: bool, oversized_end: bool, live_text: bool) -> bool:
        if self.read_error:
            return True
        # A parsed assistant error can legitimately have empty content.
        if oversized_msg and (self.skipped_msg or not self.assistant_seen):
            return True
        if oversized_end:
            return self.terminal is None or (self.skipped_agent_end and not live_text)
        return False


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


def _open_verified_single_pidfd(
    pid: int,
    *,
    leader_start_time: int | None = None,
    job_id: str | None = None,
    state_id: str | None = None,
    allow_direct_child: bool = False,
) -> tuple[int | None, bool]:
    """Open a pidfd for a single PID only after verifying /proc stat, env or direct-child ppid, and fdinfo."""
    if pid <= 0 or not has_linux_proc():
        return None, True
    if not allow_direct_child and leader_start_time is None and job_id is None:
        return None, True
    my_pid = os.getpid()

    def _matches(info: tuple[str, int, int, int]) -> bool:
        proc_state, ppid, _, start_ticks = info
        if proc_state in ("Z", "X"):
            return False
        if leader_start_time is not None and start_ticks != leader_start_time:
            return False
        env_ok = job_id is not None and _proc_has_job_marker(pid, job_id, state_id=state_id)
        direct_child_ok = allow_direct_child and leader_start_time is not None and ppid == my_pid
        return env_ok or direct_child_ok

    info1 = _read_linux_proc_stat(pid)
    if info1 is None or not _matches(info1):
        return None, True
    try:
        pidfd = os.pidfd_open(pid, 0)
    except OSError as exc:
        if exc.errno in _PIDFD_UNAVAILABLE_ERRNOS:
            return None, False
        return None, True
    verified = False
    try:
        info2 = _read_linux_proc_stat(pid)
        if (
            info2 is not None
            and info2[3] == info1[3]
            and _matches(info2)
            and _pidfd_matches_pid(pidfd, pid)
        ):
            verified = True
    finally:
        if not verified:
            try:
                os.close(pidfd)
            except OSError:
                pass
    return (pidfd if verified else None), True


def _signal_verified_owned_fallback(
    pgid: int,
    sig: int,
    *,
    proc: asyncio.subprocess.Process,
    leader_start_time: int | None = None,
) -> None:
    """Safe pidfd-unavailable fallback via CPython transport proc.terminate()/kill() (no racy /proc+killpg)."""
    _ = pgid, leader_start_time
    if proc.returncode is not None:
        return
    try:
        if sig == signal.SIGKILL:
            proc.kill()
        else:
            proc.terminate()
    except OSError:
        pass


def _signal_live_proc_and_group(
    pgid: int,
    sig: int,
    *,
    proc: asyncio.subprocess.Process | None = None,
    leader_start_time: int | None = None,
    job_id: str | None = None,
    state_id: str | None = None,
) -> None:
    """Deliver sig via verified pidfd_send_signal, with safe unreaped direct-child fallback if pidfd is unavailable."""
    pidfd_unavailable = False
    has_live_owned_proc = proc is not None and proc.returncode is None
    if _has_pidfd_support() and (job_id is not None or leader_start_time is not None or has_live_owned_proc):
        signalled_pids: set[int] = set()
        if job_id is not None and leader_start_time is not None:
            pairs, ok = _open_verified_group_pidfds(
                pgid, leader_start_time, job_id=job_id, state_id=state_id
            )
        elif job_id is not None:
            pairs, ok = _open_verified_job_pidfds(job_id, state_id=state_id)
        else:
            pairs, ok = [], True
        if not ok:
            pidfd_unavailable = True
        else:
            try:
                for pid, pfd in pairs:
                    try:
                        signal.pidfd_send_signal(pfd, sig)
                        signalled_pids.add(pid)
                    except OSError as exc:
                        if exc.errno in _PIDFD_UNAVAILABLE_ERRNOS:
                            pidfd_unavailable = True
                            break
            finally:
                for _, pfd in pairs:
                    try:
                        os.close(pfd)
                    except OSError:
                        pass
        if (
            not pidfd_unavailable
            and proc is not None
            and proc.returncode is None
            and proc.pid not in signalled_pids
        ):
            lfd, lfd_ok = _open_verified_single_pidfd(
                proc.pid,
                leader_start_time=leader_start_time,
                job_id=job_id,
                state_id=state_id,
                allow_direct_child=True,
            )
            if not lfd_ok:
                pidfd_unavailable = True
            elif lfd is not None:
                try:
                    signal.pidfd_send_signal(lfd, sig)
                except OSError as exc:
                    if exc.errno in _PIDFD_UNAVAILABLE_ERRNOS:
                        pidfd_unavailable = True
                finally:
                    try:
                        os.close(lfd)
                    except OSError:
                        pass
        if not pidfd_unavailable:
            return
    else:
        pidfd_unavailable = True

    if pidfd_unavailable and proc is not None and proc.returncode is None:
        _signal_verified_owned_fallback(
            pgid,
            sig,
            proc=proc,
            leader_start_time=leader_start_time,
        )


async def terminate_pgid(
    pgid: int,
    *,
    proc: asyncio.subprocess.Process | None = None,
    leader_start_time: int | None = None,
    job_id: str | None = None,
    state_id: str | None = None,
    grace_sec: float = 5.0,
) -> None:
    """Terminate an entire process group (SIGTERM -> grace -> SIGKILL) without signalling reused PGIDs."""
    if pgid <= 0 and (proc is None or proc.returncode is not None):
        return

    _signal_live_proc_and_group(
        pgid,
        signal.SIGTERM,
        proc=proc,
        leader_start_time=leader_start_time,
        job_id=job_id,
        state_id=state_id,
    )

    def _is_group_gone() -> bool:
        if pgid <= 0:
            return True
        if leader_start_time is not None and has_linux_proc():
            return not bool(find_live_group_pids(pgid, leader_start_time))
        if job_id is not None and has_linux_proc():
            return (not bool(find_verified_job_pids(job_id, state_id))) and (not has_live_group_members(pgid))
        return not has_live_group_members(pgid)

    deadline = time.monotonic() + max(0.0, grace_sec)
    while True:
        proc_done = proc is None or proc.returncode is not None
        if proc_done and _is_group_gone():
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

    _signal_live_proc_and_group(
        pgid,
        signal.SIGKILL,
        proc=proc,
        leader_start_time=leader_start_time,
        job_id=job_id,
        state_id=state_id,
    )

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
    leader_start_time: int | None = None,
    job_id: str | None = None,
    state_id: str | None = None,
    eof_grace_sec: float = READER_EOF_GRACE_SEC,
    kill_grace_sec: float = 1.0,
) -> bool:
    """Drain stdout/stderr after leader exit, clean surviving group members, and close leaked pipes.

    Strictly uses pidfd-verified group/job termination (never raw unverified killpg on a
    potentially reused PGID after eof_grace_sec). When leader_start_time is None (fast-exiting
    leader), still checks has_live_group_members(pgid) so sanitized-env survivors report
    group_gone=False without being signalled.
    """
    pending: set[asyncio.Task[Any]] = set(reader_tasks)
    if pending:
        _, pending = await asyncio.wait(pending, timeout=eof_grace_sec)

    def _has_signallable_survivors() -> bool:
        if leader_start_time is not None and has_linux_proc():
            return bool(find_live_group_pids(pgid, leader_start_time))
        if job_id is not None and has_linux_proc():
            return bool(find_verified_job_pids(job_id, state_id))
        return False

    def _has_any_live_group_member() -> bool:
        if leader_start_time is not None and has_linux_proc():
            return bool(find_live_group_pids(pgid, leader_start_time))
        if job_id is not None and has_linux_proc():
            return bool(find_verified_job_pids(job_id, state_id)) or has_live_group_members(pgid)
        return has_live_group_members(pgid)

    if _has_signallable_survivors():
        if job_id is not None and leader_start_time is not None:
            await terminate_verified_orphan_group(
                pgid,
                leader_start_time,
                job_id=job_id,
                state_id=state_id,
                grace_sec=kill_grace_sec,
            )
        elif job_id is not None:
            await terminate_stray_job_processes(job_id, state_id, grace_sec=kill_grace_sec)
        if pending:
            _, pending = await asyncio.wait(pending, timeout=eof_grace_sec)

    if pending:
        close_subprocess_read_pipes(proc)
        for t in pending:
            t.cancel()
    await asyncio.gather(*reader_tasks, return_exceptions=True)

    if _has_any_live_group_member():
        kill_deadline = time.monotonic() + 1.0
        while time.monotonic() < kill_deadline and _has_any_live_group_member():
            await asyncio.sleep(0.05)
    return not _has_any_live_group_member()
