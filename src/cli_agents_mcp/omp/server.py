"""Thin stdio MCP server exposing async omp job orchestration tools."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer

from .. import __version__
from ..runtime import DEFAULT_IDLE_TIMEOUT_SEC
from .manager import OmpJobManager

ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max", "auto"]
ResumeMode = Literal["continue", "restore"]

SERVER_INSTRUCTIONS = (
    "Orchestrate omp (oh-my-pi) jobs asynchronously with live JSONL progress and idle-liveness detection. "
    "Use omp_models to discover exact provider/model selectors and supported thinking levels. "
    "Launch jobs with omp_start using a concise, direct prompt, then call omp_wait(job_id) to wait for "
    "completion without polling loops. Use omp_status to peek live progress, omp_resume to follow up or "
    "restore stalled runs, and omp_cancel to stop a job."
)


@asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncIterator[OmpJobManager]:
    manager = OmpJobManager()
    try:
        yield manager
    finally:
        await manager.shutdown()


mcp = MCPServer(
    name="omp-mcp",
    version=__version__,
    instructions=SERVER_INSTRUCTIONS,
    lifespan=_lifespan,
)


def _get_manager(ctx: Context) -> OmpJobManager:
    mgr = ctx.request_context.lifespan_context
    assert isinstance(mgr, OmpJobManager)
    return mgr


@mcp.tool()
async def omp_models(
    ctx: Context,
    query: str = "",
    provider: str = "",
    limit: int = 30,
) -> dict[str, Any]:
    """List available omp models, supported thinking levels, and configured modelRoles.

    Filter with query (substring) or provider (e.g. 'openai-codex', 'example-provider') to keep output small.
    """
    return await _get_manager(ctx).list_models(query=query, provider=provider, limit=limit)


@mcp.tool()
async def omp_start(
    ctx: Context,
    prompt: str,
    cwd: str,
    model: str | None = None,
    thinking: ThinkingLevel | None = None,
    preset: str | None = None,
    read_only: bool = False,
    tools: str | None = None,
    service_tier: str | None = None,
    max_cost_usd: float | None = None,
    idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
    profile: str | None = None,
    add_dirs: list[str] | None = None,
) -> dict[str, Any]:
    """Start a non-blocking omp job with streaming JSONL monitoring and return job_id immediately.

    Pass prompt verbatim (do not pad with boilerplate). Use model like 'openai-codex/gpt-6.2-sol'
    and thinking in {off,minimal,low,medium,high,xhigh,max,auto}. Set read_only=True for code review
    or analysis. idle_timeout_sec kills only on prolonged silence (0 disables); there is no hard wall-clock timeout.
    """
    return await _get_manager(ctx).start(
        prompt=prompt,
        cwd=cwd,
        model=model,
        thinking=thinking,
        preset=preset,
        read_only=read_only,
        tools=tools,
        service_tier=service_tier,
        max_cost_usd=max_cost_usd,
        idle_timeout_sec=idle_timeout_sec,
        profile=profile,
        add_dirs=add_dirs,
    )


@mcp.tool()
async def omp_wait(
    ctx: Context,
    job_id: str,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Wait until an omp job finishes (event-driven, no polling) and return its compact final result.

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
async def omp_status(
    ctx: Context,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Inspect live progress of one omp job (phase, active tools, idle_sec, touched files, usage), or list recent jobs."""
    return _get_manager(ctx).status(job_id=job_id)


@mcp.tool()
async def omp_resume(
    ctx: Context,
    job_id: str,
    prompt: str | None = None,
    mode: ResumeMode = "continue",
    model: str | None = None,
    thinking: ThinkingLevel | None = None,
    idle_timeout_sec: int | None = None,
    max_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Resume an omp job's session via non-interactive `--resume`. Returns a new job_id to pass to omp_wait.

    mode='continue' sends a follow-up prompt. mode='restore' resumes an interrupted/stalled session with a
    default continuation prompt when prompt is omitted (upstream `omp --restore` requires an interactive TTY).
    """
    return await _get_manager(ctx).resume(
        job_id=job_id,
        prompt=prompt,
        mode=mode,
        model=model,
        thinking=thinking,
        idle_timeout_sec=idle_timeout_sec,
        max_cost_usd=max_cost_usd,
    )


@mcp.tool()
async def omp_cancel(
    ctx: Context,
    job_id: str,
) -> dict[str, Any]:
    """Cancel a running omp job cleanly (process group SIGTERM->SIGKILL) while preserving its session for omp_resume."""
    return await _get_manager(ctx).cancel(job_id=job_id)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
