"""Run with the Python interpreter from a clean, wheel-only installation."""

import asyncio
import sys
import sysconfig
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from mcp import Client, StdioServerParameters


async def check_lifecycle(client: Client, cli: str, cwd: str) -> None:
    async def call(operation: str, **args):
        result = await client.call_tool(f"{cli}_{operation}", args)
        assert not result.is_error, (cli, operation, result.content)
        assert result.structured_content is not None
        return result.structured_content

    catalog = await call("models")
    if cli in {"codex", "claude"}:
        assert catalog["configured"]["model"] == "demo"
    elif cli == "agy":
        assert catalog["models"][0]["id"] == "demo", catalog
    else:
        assert catalog["models"][0]["selector"] == "example/demo", catalog

    if cli == "codex":
        review = await call("review", cwd=cwd, uncommitted=True)
        report = await call("wait", job_id=review["job_id"])
        assert report["state"] == "done" and report["final_text"].endswith(": reviewed changes")
        invalid = await client.call_tool("codex_review", {"cwd": cwd, "uncommitted": True, "base": "main"})
        # The SDK redacts exception details. A rejected request must not create a job.
        assert invalid.is_error, invalid
        assert [job["job_id"] for job in (await call("status"))["jobs"]] == [review["job_id"]]

    options = {"sandbox": "read-only"} if cli == "codex" else {"read_only": True}
    started = await call("start", cwd=cwd, prompt="first", **options)
    first = await call("wait", job_id=started["job_id"])
    assert first["state"] == "done" and first["terminated"], first
    key = {"codex": "thread_id", "agy": "conversation_id"}.get(cli, "session_id")
    sid = first[key]
    assert sid and first["final_text"] == f"{sid}: first"
    status = await call("status", job_id=first["job_id"])
    assert status["state"] == "done" and status["terminated"]
    assert any(job["job_id"] == first["job_id"] and job["state"] == "done" for job in (await call("status"))["jobs"])

    follow_up = await call("resume", job_id=first["job_id"], prompt="second")
    assert follow_up["job_id"] != first["job_id"]
    second = await call("wait", job_id=follow_up["job_id"])
    assert second["state"] == "done" and second["final_text"] == f"{sid}: second", second

    pending = await call("start", cwd=cwd, prompt="block", **options)
    cancelled = await call("cancel", job_id=pending["job_id"])
    assert cancelled["terminated"], cancelled
    assert (await call("wait", job_id=pending["job_id"]))["state"] == "cancelled"


async def main() -> None:
    scripts = Path(sysconfig.get_path("scripts"))
    installed_version = version("cli-agents-mcp")
    fixture = Path(__file__).with_name("stdio_cli.py").read_text(encoding="utf-8")
    for cli in ("codex", "claude", "pi", "omp", "opencode", "agy"):
        name = f"{cli}-mcp"
        expected = {f"{cli}_{op}" for op in ("models", "start", "wait", "status", "resume", "cancel")}
        if cli == "codex":
            expected.add("codex_review")

        print(f"Checking {name}", flush=True)
        with TemporaryDirectory() as home:
            binary = Path(home) / cli
            binary.write_text(f"#!{sys.executable}\n{fixture}", encoding="utf-8")
            binary.chmod(0o700)
            env = {"HOME": home, "PATH": home, f"{cli.upper()}_BIN": str(binary)}
            if cli == "codex":
                env["CODEX_HOME"] = home
                (Path(home) / "config.toml").write_text('model = "demo"\n', encoding="utf-8")
            elif cli == "claude":
                env["CLAUDE_CONFIG_DIR"] = home
                (Path(home) / "settings.json").write_text('{"model": "demo"}', encoding="utf-8")
            server = StdioServerParameters(command=str(scripts / name), cwd=home, env=env)
            # Use initialize so the server must return its name and version.
            async with asyncio.timeout(30), Client(server, mode="legacy") as client:
                info = client.server_info
                assert info and (info.name, info.version) == (name, installed_version), (name, info)
                tools = await client.list_tools()
                missing = expected - {tool.name for tool in tools.tools}
                assert not missing, f"{name} missing tools: {sorted(missing)}"
                await check_lifecycle(client, cli, home)
        print(f"  {installed_version}: {len(expected)} required tools found, job lifecycle passed")


if __name__ == "__main__":
    asyncio.run(main())
