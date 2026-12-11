"""Thin stdio MCP server exposing async Claude Code CLI job orchestration tools."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer

from .. import __version__
from ..runtime import DEFAULT_IDLE_TIMEOUT_SEC
from .manager import ClaudeJobManager

EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]
PermissionMode = Literal["plan", "dontAsk", "acceptEdits", "auto", "bypassPermissions", "manual"]
ResumeMode = Literal["continue", "restore", "fork"]

SERVER_INSTRUCTIONS = (
    "Orchestrate Claude Code CLI (`claude -p --output-format stream-json`) jobs asynchronously with live JSONL "
    "progress and idle-liveness detection. Use claude_models to inspect configured defaults, aliases, effort "
    "levels, and permission modes. Launch jobs with claude_start using a concise, direct prompt, then call "
    "claude_wait(job_id) without polling loops. Use claude_status to peek progress, claude_resume to continue, "
    "restore, or fork a session, and claude_cancel to stop a job."
)


@asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncIterator[ClaudeJobManager]:
    manager = ClaudeJobManager()
    try:
        yield manager
    finally:
        await manager.shutdown()


mcp = MCPServer(
    name="claude-mcp",
    version=__version__,
    instructions=SERVER_INSTRUCTIONS,
    lifespan=_lifespan,
)


def _get_manager(ctx: Context) -> ClaudeJobManager:
    mgr = ctx.request_context.lifespan_context
    assert isinstance(mgr, ClaudeJobManager)
    return mgr


@mcp.tool()
async def claude_models(ctx: Context) -> dict[str, Any]:
    """Return non-secret configured Claude model defaults/aliases, valid effort levels, and permission modes."""
    return _get_manager(ctx).list_models()


@mcp.tool()
async def claude_start(
    ctx: Context,
    prompt: str,
    cwd: str,
    model: str | None = None,
    effort: EffortLevel | None = None,
    read_only: bool = False,
    permission_mode: PermissionMode = "acceptEdits",
    tools: str | None = None,
    allowed_tools: str | None = None,
    no_mcp: bool = False,
    max_budget_usd: float | None = None,
    add_dirs: list[str] | None = None,
    worktree: bool | str = False,
    idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Start a non-blocking `claude -p --output-format stream-json` job and return job_id immediately.

    Pass prompt verbatim (no boilerplate). Use model alias ('sonnet', 'opus', 'haiku') or full model name,
    and effort in {low,medium,high,xhigh,max}. Set read_only=True for code review/analysis (forces
    permission_mode='plan', tools='Read,Grep,Glob', disableAllHooks, and MCP disabled). idle_timeout_sec kills only
    on prolonged silence (0 disables); there is no hard wall-clock timeout.
    """
    return await _get_manager(ctx).start(
        prompt=prompt,
        cwd=cwd,
        model=model,
        effort=effort,
        read_only=read_only,
        permission_mode=permission_mode,
        tools=tools,
        allowed_tools=allowed_tools,
        no_mcp=no_mcp,
        max_budget_usd=max_budget_usd,
        add_dirs=add_dirs,
        worktree=worktree,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def claude_wait(
    ctx: Context,
    job_id: str,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Wait until a claude job finishes (event-driven, no polling) and return its compact final result.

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
async def claude_status(
    ctx: Context,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Inspect live progress of one claude job (phase, active tools, idle_sec, touched files, usage), or list recent jobs."""
    return _get_manager(ctx).status(job_id=job_id)


@mcp.tool()
async def claude_resume(
    ctx: Context,
    job_id: str,
    prompt: str | None = None,
    mode: ResumeMode = "continue",
    model: str | None = None,
    effort: EffortLevel | None = None,
    max_budget_usd: float | None = None,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Resume or fork a claude job's session via `--resume`. Returns a new job_id to pass to claude_wait.

    mode='continue' sends a follow-up prompt. mode='restore' recovers an interrupted/stalled session with a
    default continuation prompt when prompt is omitted. mode='fork' branches the session (`--fork-session`)
    without mutating the original session history (requires a non-empty prompt).
    """
    return await _get_manager(ctx).resume(
        job_id=job_id,
        prompt=prompt,
        mode=mode,
        model=model,
        effort=effort,
        max_budget_usd=max_budget_usd,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def claude_cancel(
    ctx: Context,
    job_id: str,
) -> dict[str, Any]:
    """Cancel a running claude job cleanly (process group SIGTERM->SIGKILL) while preserving its session for claude_resume."""
    return await _get_manager(ctx).cancel(job_id=job_id)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
