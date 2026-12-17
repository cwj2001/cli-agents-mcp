"""Run two read-only jobs against this checkout using configured Codex and Pi accounts."""

import asyncio
import os
from pathlib import Path

from mcp import Client, StdioServerParameters


async def call(client: Client, name: str, **args):
    result = await client.call_tool(name, args)
    if result.is_error:
        raise RuntimeError(f"{name}: {result.content}")
    return result.structured_content


async def ask(agent: str, prompt: str, started: asyncio.Barrier, **options) -> None:
    # The SDK inherits PATH but does not forward proxy settings by default.
    env = {k: v for k, v in os.environ.items() if k.lower() in {"http_proxy", "https_proxy", "no_proxy", "all_proxy"}}
    config_dir = {"codex": "CODEX_HOME", "pi": "PI_CODING_AGENT_DIR"}[agent]
    if config_dir in os.environ:
        env[config_dir] = os.environ[config_dir]
    server = StdioServerParameters(command=f"{agent}-mcp", env=env)
    async with Client(server) as client:
        job = await call(client, f"{agent}_start", cwd=str(Path.cwd()), prompt=prompt, **options)
        print(f"{agent}: started {job['job_id']}", flush=True)
        await started.wait()
        result = await call(client, f"{agent}_wait", job_id=job["job_id"])
        if result["state"] != "done":
            raise RuntimeError(f"{agent}: {result['state']}: {result.get('error', '')}")
        print(f"\n{agent}: {result['final_text']}", flush=True)
        if result.get("final_text_truncated"):
            print(f"Full response: {result['final_text_path']}")


async def main() -> None:
    started = asyncio.Barrier(2)
    async with asyncio.TaskGroup() as jobs:
        jobs.create_task(ask("codex", "Explain how Codex jobs are cancelled. Cite the source.", started, sandbox="read-only"))
        jobs.create_task(ask("pi", "List tests for Codex cancellation and what they check.", started, read_only=True))


if __name__ == "__main__":
    asyncio.run(main())
