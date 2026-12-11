"""Thin stdio MCP server exposing async OpenCode CLI job orchestration tools."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer

from .. import __version__
from ..runtime import DEFAULT_IDLE_TIMEOUT_SEC
from .manager import OpencodeJobManager

ResumeMode = Literal["continue", "fork"]

SERVER_INSTRUCTIONS = (
    "Orchestrate OpenCode CLI (`opencode run --standalone --format json`) jobs asynchronously with "
    "live JSONL progress and idle-liveness detection. Use opencode_models to discover exact "
    "provider/model selectors and configured defaults. Launch jobs with opencode_start using a "
    "concise, direct prompt, then call opencode_wait(job_id) without polling loops. Use "
    "opencode_status to peek progress, opencode_resume to continue or fork a session, and "
    "opencode_cancel to stop a job."
)


@asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncIterator[OpencodeJobManager]:
    manager = OpencodeJobManager()
    try:
        yield manager
    finally:
        await manager.shutdown()


mcp = MCPServer(
    name="opencode-mcp",
    version=__version__,
    instructions=SERVER_INSTRUCTIONS,
    lifespan=_lifespan,
)


def _get_manager(ctx: Context) -> OpencodeJobManager:
    mgr = ctx.request_context.lifespan_context
    assert isinstance(mgr, OpencodeJobManager)
    return mgr


@mcp.tool()
async def opencode_models(
    ctx: Context,
    query: str = "",
    provider: str = "",
    limit: int = 30,
) -> dict[str, Any]:
    """List available OpenCode provider/model selectors and non-secret config defaults."""
    return await _get_manager(ctx).list_models(query=query, provider=provider, limit=limit)


@mcp.tool()
async def opencode_start(
    ctx: Context,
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
    """Start a non-blocking `opencode run --standalone --format json` job and return job_id immediately.

    Pass prompt verbatim (no boilerplate). Use model like 'provider/model' (plus optional variant,
    or 'provider/model#variant'). Set read_only=True to use OpenCode's built-in read-only 'plan' agent.
    idle_timeout_sec kills only on prolonged silence (0 disables); there is no hard wall-clock timeout.
    """
    return await _get_manager(ctx).start(
        prompt=prompt,
        cwd=cwd,
        model=model,
        variant=variant,
        agent=agent,
        read_only=read_only,
        auto_approve=auto_approve,
        worktree=worktree,
        files=files,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def opencode_wait(
    ctx: Context,
    job_id: str,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Wait until an OpenCode job finishes (event-driven, no polling) and return its compact final result."""
    async def on_progress(seq: int, message: str) -> None:
        await ctx.report_progress(progress=float(seq), message=message)

    return await _get_manager(ctx).wait(
        job_id=job_id,
        idle_timeout_sec=idle_timeout_sec,
        progress_cb=on_progress,
    )


@mcp.tool()
async def opencode_status(
    ctx: Context,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Inspect live progress of one OpenCode job (phase, idle_sec, touched files, usage), or list recent jobs."""
    return _get_manager(ctx).status(job_id=job_id)


@mcp.tool()
async def opencode_resume(
    ctx: Context,
    job_id: str,
    prompt: str,
    mode: ResumeMode = "continue",
    model: str | None = None,
    variant: str | None = None,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Continue or fork a prior OpenCode job's session with a follow-up prompt. Returns a new job_id."""
    return await _get_manager(ctx).resume(
        job_id=job_id,
        prompt=prompt,
        mode=mode,
        model=model,
        variant=variant,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def opencode_cancel(
    ctx: Context,
    job_id: str,
) -> dict[str, Any]:
    """Cancel a running OpenCode job cleanly (process group SIGTERM->SIGKILL) while preserving its session_id."""
    return await _get_manager(ctx).cancel(job_id=job_id)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
