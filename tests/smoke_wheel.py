"""Run with the Python interpreter from a clean, wheel-only installation."""

import asyncio
import sysconfig
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp import Client, StdioServerParameters


async def main() -> None:
    scripts = Path(sysconfig.get_path("scripts"))
    installed_version = version("cli-agents-mcp")
    for cli in ("codex", "claude", "pi", "omp", "opencode", "agy"):
        name = f"{cli}-mcp"
        expected = {f"{cli}_{op}" for op in ("models", "start", "wait", "status", "resume", "cancel")}
        if cli == "codex":
            expected.add("codex_review")

        print(f"Checking {name}", flush=True)
        with TemporaryDirectory() as home:
            server = StdioServerParameters(command=str(scripts / name), cwd=home, env={"HOME": home})
            # Use initialize so the server must return its name and version.
            async with asyncio.timeout(30), Client(server, mode="legacy") as client:
                info = client.server_info
                assert info and (info.name, info.version) == (name, installed_version), (name, info)
                tools = await client.list_tools()
                missing = expected - {tool.name for tool in tools.tools}
                assert not missing, f"{name} missing tools: {sorted(missing)}"
        print(f"  {installed_version}: {len(expected)} required tools found")


if __name__ == "__main__":
    asyncio.run(main())
