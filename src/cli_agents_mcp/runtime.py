"""Shared low-level process, streaming, persistence, and parsing helpers."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

DEFAULT_IDLE_TIMEOUT_SEC = 600
DEFAULT_STREAM_LIMIT = 16 * 1024 * 1024  # 16 MiB before safe chunk draining
FINAL_TEXT_INLINE_LIMIT = 32_000
STDERR_TAIL_LIMIT = 15
TERMINAL_STATES = {"done", "failed", "stalled", "cancelled", "cost_limit"}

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


def resolve_binary(
    name: str,
    *,
    explicit: str | None = None,
    env_var: str | None = None,
    fallback_paths: tuple[Path, ...] = (),
) -> str:
    """Resolve an external CLI binary even under a minimal non-login PATH."""
    if explicit:
        return explicit
    if env_var:
        env_bin = os.environ.get(env_var)
        if env_bin:
            return env_bin
    found = shutil.which(name)
    if found:
        return found
    for candidate in fallback_paths:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    hint = f" Set {env_var} or ensure it is on PATH." if env_var else ""
    raise FileNotFoundError(f"Could not locate '{name}' binary.{hint}")


def build_child_env(extra_bin_dirs: tuple[str, ...] = ()) -> dict[str, str]:
    """Preserve environment while ensuring key binary directories are on PATH."""
    env = dict(os.environ)
    path_parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    prepend: list[str] = []
    for d in (*extra_bin_dirs, str(Path.home() / ".local" / "bin")):
        if d and d not in path_parts and d not in prepend:
            prepend.append(d)
    if prepend:
        env["PATH"] = os.pathsep.join([*prepend, *path_parts]) if path_parts else os.pathsep.join(prepend)
    return env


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


async def read_line_safe(stream: asyncio.StreamReader) -> bytes:
    """Read one newline-terminated line of arbitrary length without LimitOverrunError."""
    chunks: list[bytes] = []
    while True:
        try:
            chunk = await stream.readuntil(b"\n")
            chunks.append(chunk)
            return b"".join(chunks)
        except asyncio.IncompleteReadError as exc:
            chunks.append(exc.partial)
            return b"".join(chunks)
        except asyncio.LimitOverrunError as exc:
            chunk = await stream.readexactly(exc.consumed)
            chunks.append(chunk)


async def terminate_process_group(proc: asyncio.subprocess.Process, grace_sec: float = 5.0) -> None:
    """Gracefully terminate a process group (SIGTERM -> grace -> SIGKILL)."""
    if proc.returncode is not None:
        return
    pid = proc.pid
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.terminate()
        except ProcessLookupError:
            return

    try:
        await asyncio.wait_for(proc.wait(), timeout=grace_sec)
        return
    except TimeoutError:
        pass

    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.kill()
        except ProcessLookupError:
            return
    try:
        await asyncio.wait_for(proc.wait(), timeout=3.0)
    except TimeoutError:
        pass


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write JSON via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
