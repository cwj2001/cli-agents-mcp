"""Thin stdio MCP server exposing async Antigravity CLI (`agy`) job orchestration tools."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer

from .. import __version__
from ..runtime import DEFAULT_IDLE_TIMEOUT_SEC
from .manager import AgyJobManager

EffortLevel = Literal["none", "low", "medium", "high", "xhigh", "max"]
ExecutionMode = Literal["default", "plan", "accept-edits", "auto"]
ResumeMode = Literal["continue", "restore"]

SERVER_INSTRUCTIONS = (
    "Orchestrate Antigravity CLI (`agy --input-format stream-json --output-format stream-json`) "
    "jobs asynchronously with live JSONL progress and idle-liveness detection. Use agy_models to "
    "discover exact model IDs and configured defaults. Launch jobs with agy_start using a concise, "
    "direct prompt, then call agy_wait(job_id) without polling loops. Use agy_status to peek "
    "progress, agy_resume to continue or restore a conversation, and agy_cancel to stop a job."
)


@asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncIterator[AgyJobManager]:
    manager = AgyJobManager()
    try:
        yield manager
    finally:
        await manager.shutdown()


mcp = MCPServer(
    name="agy-mcp",
    version=__version__,
    instructions=SERVER_INSTRUCTIONS,
    lifespan=_lifespan,
)


def _get_manager(ctx: Context) -> AgyJobManager:
    mgr = ctx.request_context.lifespan_context
    assert isinstance(mgr, AgyJobManager)
    return mgr


@mcp.tool()
async def agy_models(
    ctx: Context,
    query: str = "",
    limit: int = 30,
) -> dict[str, Any]:
    """List available Antigravity CLI models, valid effort/mode options, and non-secret config defaults."""
    return await _get_manager(ctx).list_models(query=query, limit=limit)


@mcp.tool()
async def agy_start(
    ctx: Context,
    prompt: str,
    cwd: str,
    model: str | None = None,
    effort: EffortLevel | None = None,
    read_only: bool = False,
    mode: ExecutionMode = "accept-edits",
    sandbox: bool = False,
    dangerously_skip_permissions: bool = False,
    add_dirs: list[str] | None = None,
    idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Start a non-blocking `agy` stream-json job and return job_id immediately.

    Pass prompt verbatim (no boilerplate). Set read_only=True for analysis/review (session-only
    --settings denies write_file/command/mcp/execute_url/download_url, forces default/request-review
    mode & --sandbox; user hooks cannot be disabled via CLI flags in agy 1.5.29).
    idle_timeout_sec kills only on prolonged silence (0 disables); there is no hard wall-clock timeout.
    """
    return await _get_manager(ctx).start(
        prompt=prompt,
        cwd=cwd,
        model=model,
        effort=effort,
        read_only=read_only,
        mode=mode,
        sandbox=sandbox,
        dangerously_skip_permissions=dangerously_skip_permissions,
        add_dirs=add_dirs,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def agy_wait(
    ctx: Context,
    job_id: str,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Wait until an `agy` job finishes (event-driven, no polling) and return its compact final result."""
    async def on_progress(seq: int, message: str) -> None:
        await ctx.report_progress(progress=float(seq), message=message)

    return await _get_manager(ctx).wait(
        job_id=job_id,
        idle_timeout_sec=idle_timeout_sec,
        progress_cb=on_progress,
    )


@mcp.tool()
async def agy_status(
    ctx: Context,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Inspect live progress of one `agy` job (phase, active tools, idle_sec, touched files, usage), or list recent jobs."""
    return _get_manager(ctx).status(job_id=job_id)


@mcp.tool()
async def agy_resume(
    ctx: Context,
    job_id: str,
    prompt: str | None = None,
    mode: ResumeMode = "continue",
    model: str | None = None,
    effort: EffortLevel | None = None,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Continue or restore a prior `agy` conversation (`--resume <conversation_id>`). Returns a new job_id."""
    return await _get_manager(ctx).resume(
        job_id=job_id,
        prompt=prompt,
        mode=mode,
        model=model,
        effort=effort,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def agy_cancel(
    ctx: Context,
    job_id: str,
) -> dict[str, Any]:
    """Cancel a running `agy` job cleanly (process group SIGTERM->SIGKILL) while preserving its conversation_id."""
    return await _get_manager(ctx).cancel(job_id=job_id)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
