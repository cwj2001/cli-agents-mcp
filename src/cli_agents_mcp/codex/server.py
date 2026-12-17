"""Thin stdio MCP server exposing async Codex CLI job orchestration tools."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer

from .. import __version__
from ..runtime import DEFAULT_IDLE_TIMEOUT_SEC
from .manager import CodexJobManager

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"]
SandboxMode = Literal["read-only", "workspace-write", "danger-full-access"]

SERVER_INSTRUCTIONS = (
    "Orchestrate Codex CLI (`codex exec --json`) jobs asynchronously with live JSONL progress and "
    "idle-liveness detection. Use codex_models to inspect configured defaults and reasoning efforts. "
    "Launch tasks with codex_start (or codex_review for read-only diff review) using a concise, direct "
    "prompt, then call codex_wait(job_id) without polling loops. Use codex_status to peek progress, "
    "codex_resume to continue a thread, and codex_cancel to stop a job."
)


@asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncIterator[CodexJobManager]:
    manager = CodexJobManager()
    try:
        yield manager
    finally:
        await manager.shutdown()


mcp = MCPServer(
    name="codex-mcp",
    version=__version__,
    instructions=SERVER_INSTRUCTIONS,
    lifespan=_lifespan,
)


def _get_manager(ctx: Context) -> CodexJobManager:
    mgr = ctx.request_context.lifespan_context
    assert isinstance(mgr, CodexJobManager)
    return mgr


@mcp.tool()
async def codex_models(
    ctx: Context,
    query: str = "",
    limit: int = 30,
) -> dict[str, Any]:
    """List Codex models from local config/catalog along with supported reasoning efforts and defaults."""
    return _get_manager(ctx).list_models(query=query, limit=limit)


@mcp.tool()
async def codex_start(
    ctx: Context,
    prompt: str,
    cwd: str,
    model: str | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    sandbox: SandboxMode = "workspace-write",
    profile: str | None = None,
    worktree: bool = False,
    add_dirs: list[str] | None = None,
    output_schema: str | None = None,
    skip_git_repo_check: bool = True,
    idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Start a non-blocking `codex exec --json` job and return job_id immediately.

    Pass prompt verbatim (no boilerplate). Use model (e.g. 'gpt-6.2-sol'), reasoning_effort
    (none/minimal/low/medium/high/xhigh/max/ultra where supported), and sandbox
    ('read-only' for analysis, 'workspace-write' for edits).
    idle_timeout_sec kills only on prolonged silence (0 disables); there is no hard wall-clock timeout.
    """
    return await _get_manager(ctx).start(
        prompt=prompt,
        cwd=cwd,
        model=model,
        reasoning_effort=reasoning_effort,
        sandbox=sandbox,
        profile=profile,
        worktree=worktree,
        add_dirs=add_dirs,
        output_schema=output_schema,
        skip_git_repo_check=skip_git_repo_check,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def codex_review(
    ctx: Context,
    cwd: str,
    uncommitted: bool = False,
    base: str | None = None,
    commit: str | None = None,
    prompt: str | None = None,
    model: str | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    profile: str | None = None,
    idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Start a non-blocking read-only `codex exec review` job.

    Choose at most one of uncommitted=True, base, commit, or prompt. Defaults to uncommitted changes.
    """
    return await _get_manager(ctx).review(
        cwd=cwd,
        uncommitted=uncommitted,
        base=base,
        commit=commit,
        prompt=prompt,
        model=model,
        reasoning_effort=reasoning_effort,
        profile=profile,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def codex_wait(
    ctx: Context,
    job_id: str,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Wait until a Codex job finishes (event-driven, no polling) and return its compact final result."""
    async def on_progress(seq: int, message: str) -> None:
        await ctx.report_progress(progress=float(seq), message=message)

    return await _get_manager(ctx).wait(
        job_id=job_id,
        idle_timeout_sec=idle_timeout_sec,
        progress_cb=on_progress,
    )


@mcp.tool()
async def codex_status(
    ctx: Context,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Inspect live progress of one Codex job (phase, active tools, idle_sec, touched files, usage), or list recent jobs."""
    return _get_manager(ctx).status(job_id=job_id)


@mcp.tool()
async def codex_resume(
    ctx: Context,
    job_id: str,
    prompt: str,
    model: str | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    idle_timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Continue a prior Codex job's thread with a follow-up prompt. Returns a new job_id to pass to codex_wait."""
    return await _get_manager(ctx).resume(
        job_id=job_id,
        prompt=prompt,
        model=model,
        reasoning_effort=reasoning_effort,
        idle_timeout_sec=idle_timeout_sec,
    )


@mcp.tool()
async def codex_cancel(
    ctx: Context,
    job_id: str,
) -> dict[str, Any]:
    """Cancel a running Codex job cleanly (process group SIGTERM->SIGKILL) while preserving its thread_id."""
    return await _get_manager(ctx).cancel(job_id=job_id)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
