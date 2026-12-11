"""Thin stdio MCP server exposing async pi (pi-coding-agent) job orchestration tools."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer

from .. import __version__
from ..runtime import DEFAULT_IDLE_TIMEOUT_SEC
from .manager import PiJobManager

ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]
ResumeMode = Literal["continue", "restore", "fork"]

SERVER_INSTRUCTIONS = (
    "Orchestrate pi (pi-coding-agent) jobs asynchronously with live JSONL progress and idle-liveness detection. "
    "Use pi_models to discover exact provider/model selectors and configured defaults. "
    "Launch jobs with pi_start using a concise, direct prompt, then call pi_wait(job_id) to wait for "
    "completion without polling loops. Use pi_status to peek live progress, pi_resume to continue, restore, "
    "or fork a session, and pi_cancel to stop a job."
)


@asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncIterator[PiJobManager]:
    manager = PiJobManager()
    try:
        yield manager
    finally:
        await manager.shutdown()


mcp = MCPServer(
    name="pi-mcp",
    version=__version__,
    instructions=SERVER_INSTRUCTIONS,
    lifespan=_lifespan,
)


def _get_manager(ctx: Context) -> PiJobManager:
    mgr = ctx.request_context.lifespan_context
    assert isinstance(mgr, PiJobManager)
    return mgr


@mcp.tool()
async def pi_models(
    ctx: Context,
    query: str = "",
    provider: str = "",
    limit: int = 30,
) -> dict[str, Any]:
    """List available pi models, valid thinking levels, and non-secret configured defaults.

    Filter with query (substring) or provider (e.g. 'openai-codex', 'deepseek') to keep output small.
    """
    return await _get_manager(ctx).list_models(query=query, provider=provider, limit=limit)


@mcp.tool()
async def pi_start(
    ctx: Context,
    prompt: str,
    cwd: str,
    model: str | None = None,
    thinking: ThinkingLevel | None = None,
    read_only: bool = False,
    tools: str | None = None,
    exclude_tools: str | None = None,
    no_mcp: bool = False,
    no_extensions: bool = False,
    offline: bool = False,
    idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Start a non-blocking `pi -p --mode json` job and return job_id immediately.

    Pass prompt verbatim (do not pad with boilerplate). Use model like 'openai-codex/gpt-6.2-sol'
    (or 'provider/id:thinking') and thinking in {off,minimal,low,medium,high,xhigh,max}. Set
    read_only=True for code review/analysis (restricts to read,grep,find,ls with --no-mcp).
    idle_timeout_sec kills only on prolonged silence (0 disables); there is no hard wall-clock timeout.
    """
    return await _get_manager(ctx).start(
        prompt=prompt,
        cwd=cwd,
        model=model,
        thinking=thinking,
        read_only=read_only,
        tools=tools,
        exclude_tools=exclude_tools,
        no_mcp=no_mcp,
        no_extensions=no_extensions,
        offline=offline,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def pi_wait(
    ctx: Context,
    job_id: str,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Wait until a pi job finishes (event-driven, no polling) and return its compact final result.

    Emits live progress notifications on milestone events. Optionally override idle_timeout_sec.
    """
    async def on_progress(seq: int, message: str) -> None:
        await ctx.report_progress(progress=float(seq), message=message)

    return await _get_manager(ctx).wait(
        job_id=job_id,
        idle_timeout_sec=idle_timeout_sec,
        progress_cb=on_progress,
    )


@mcp.tool()
async def pi_status(
    ctx: Context,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Inspect live progress of one pi job (phase, active tools, idle_sec, touched files, usage), or list recent jobs."""
    return _get_manager(ctx).status(job_id=job_id)


@mcp.tool()
async def pi_resume(
    ctx: Context,
    job_id: str,
    prompt: str | None = None,
    mode: ResumeMode = "continue",
    model: str | None = None,
    thinking: ThinkingLevel | None = None,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Resume or fork a pi job's session. Returns a new job_id to pass to pi_wait.

    mode='continue' sends a follow-up prompt (`--session`). mode='restore' recovers an interrupted/stalled
    session with a default continuation prompt when prompt is omitted. mode='fork' branches the session
    via `--fork` without mutating the original session history (requires a non-empty prompt).
    """
    return await _get_manager(ctx).resume(
        job_id=job_id,
        prompt=prompt,
        mode=mode,
        model=model,
        thinking=thinking,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def pi_cancel(
    ctx: Context,
    job_id: str,
) -> dict[str, Any]:
    """Cancel a running pi job cleanly (process group SIGTERM->SIGKILL) while preserving its session for pi_resume."""
    return await _get_manager(ctx).cancel(job_id=job_id)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
