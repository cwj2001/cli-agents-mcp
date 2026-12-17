<p align="center"><img src="docs/assets/cli-agents-mcp.svg" alt="cli-agents-mcp: one terminal connected to six coding agents" width="100%"></p>

<p align="center">
  <strong>Run coding agents in parallel from your MCP client.</strong><br>
  Keep each CLI’s own models, tools and login.
</p>

<p align="center">
  <a href="#quick-start">Quick&nbsp;start</a> &nbsp;&nbsp;
  <a href="#choosing-an-agent-cli">Supported&nbsp;agents</a> &nbsp;&nbsp;
  <a href="docs/client-configuration.md">Client&nbsp;setup</a> &nbsp;&nbsp;
  <a href="docs/orchestrator-routing.md">Orchestration&nbsp;guide</a>
</p>

## How it works

> Ask Codex how this repository handles cancellation. At the same time, ask Pi which tests cover it. Compare the two answers and flag any gaps.

Each agent runs through a separate local [MCP](https://modelcontextprotocol.io/) server. Starting a job returns an ID, so your client can start the second job before waiting for the first. Follow up with either agent in its own session.

<details>
<summary><strong>Run the two-agent example</strong></summary>

From this checkout, with Codex and Pi already configured, run:

```sh
uv run --no-project --with . python examples/parallel.py
```

[The example](examples/parallel.py) starts both servers, sends two read-only requests and prints each answer as it arrives. It makes **real model calls** using your CLI accounts. It does not send one agent's answer to the other. For a credential-free check, use the [wheel smoke test](CONTRIBUTING.md#packaging-changes).

</details>

<details>
<summary><strong>Why MCP rather than ACP?</strong></summary>

[Agent Client Protocol (ACP)](https://agentclientprotocol.com/get-started/introduction) fits an editor hosting a conversation with an agent, including [streamed updates and permission requests](https://agentclientprotocol.com/protocol/v1/prompt-turn). Here the caller is an existing MCP client that wants to delegate part of a task through [tools](https://modelcontextprotocol.io/specification/latest/server/tools).

This project uses the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) over stdio. The adapters launch native commands, translate events and track jobs. For example, `codex_review` runs `codex exec review` and returns a job ID for `codex_wait`, not an ACP session ID.

Neither the caller nor the target CLI needs to implement ACP. The two protocols can also work together: an editor can [pass MCP servers to an ACP agent](https://agentclientprotocol.com/protocol/v1/session-setup#creating-a-session).

</details>

## Quick start

Use **Linux**, Python 3.11+, a client that supports MCP over stdio and one configured coding CLI. Linux is the tested platform. Some process cleanup and recovery features rely on `/proc` and pidfds; other POSIX systems are unverified.

### Install

```sh
git clone https://github.com/cwj2001/cli-agents-mcp.git
cd cli-agents-mcp
uv tool install .
```

Or run `python -m pip install .` in a virtual environment instead of the last command. Both methods install the six adapters, not the coding CLIs.

### Connect a client

Pick **one** route. The client is the app you are using; the server runs the CLI you want to delegate to.

**To call Codex** from a client that uses `mcpServers` JSON:

```json
{
  "mcpServers": {
    "codex": { "command": "codex-mcp" }
  }
}
```

**If Codex is your client**, register a different agent instead. For example, to call Pi from Codex:

```toml
[mcp_servers.pi]
command = "pi-mcp"
```

Merge the entry into your [client's configuration](docs/client-configuration.md). If the client starts outside your virtual environment or has a different `PATH`, use the absolute path printed by `command -v codex-mcp` or `command -v pi-mcp` in the installation environment. Reload the client.

### Run a first task

Run `pwd` in the checkout. Give your client that absolute path and ask:

> Use the connected agent in read-only mode to list the server commands from `pyproject.toml`. Wait for the result and show me the commands.

<details>
<summary><strong>Calling tools directly?</strong></summary>

Use `codex_start` with the arguments below, replacing `/path/to/checkout` with the path from `pwd`. For `pi_start`, replace `"sandbox": "read-only"` with `"read_only": true`.

```json
{
  "cwd": "/path/to/checkout",
  "sandbox": "read-only",
  "prompt": "List pyproject.toml scripts."
}
```

Pass the returned `job_id` to `codex_wait` or `pi_wait` on the **same server**. A relative `cwd` resolves from the server's working directory, which may differ from the project open in your editor.

</details>

Expect `state: done` and six commands in `final_text`. If the server fails to start or the job fails, see [troubleshooting](docs/client-configuration.md#troubleshooting).

## Choosing an Agent CLI

| Agent and server | Useful for |
| --- | --- |
| **Codex**<br>`codex-mcp` | Git reviews and JSON output schemas |
| **Claude Code**<br>`claude-mcp` | Tool limits, budgets and session forks |
| **Pi**<br>`pi-mcp` | Focused reads without extensions or MCP |
| **OMP**<br>`omp-mcp` | Presets and multi-step tasks |
| **OpenCode**<br>`opencode-mcp` | File attachments and named agents |
| **Antigravity**<br>`agy-mcp` | Multi-directory tasks and recovery |

Omit `model` on start to use the CLI's default. See [model selection](docs/orchestrator-routing.md#model-selection-is-optional) and [CLI compatibility](docs/client-configuration.md#cli-compatibility).

## Working with jobs

Keep the server running until its jobs finish. Closing it can cancel active jobs. A client timeout is separate from the job's idle timeout; check the original job before retrying.

<details>
<summary><strong>Tool reference</strong></summary>

Replace `<cli>` with the name before `-mcp`. Your client may add a server prefix.

| Tool | Purpose |
| --- | --- |
| `<cli>_models` | Inspect configured models, defaults or aliases. |
| `<cli>_start` | Send a `prompt` and `cwd`; get a `job_id`. |
| `<cli>_wait` | Collect a result with progress notifications, without polling. |
| `<cli>_status` | Inspect one job or omit the ID to list recent jobs. |
| `<cli>_resume` | Continue a recorded session; wait on the new job ID. |
| `<cli>_cancel` | Stop a job without undoing its edits. |
| `codex_review` | Review changes using one target: `uncommitted`, `base`, `commit` or `prompt`. |

See [job outcomes and recovery](docs/orchestrator-routing.md#waiting-and-resuming) for termination, truncated output and follow-up calls. Nested delegation defaults to two levels (`CLI_AGENTS_MCP_MAX_DEPTH`). Avoid registering an agent's own adapter inside that agent.

</details>

> [!IMPORTANT]
> Jobs can edit files or run commands by default. Use trusted checkouts. For analysis, use `sandbox="read-only"` with `codex_start` or `read_only=true` with the other adapters. Tool restrictions and Git worktrees are not OS sandboxes.

## Development

[![CI](https://github.com/cwj2001/cli-agents-mcp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cwj2001/cli-agents-mcp/actions/workflows/ci.yml)

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Issues](https://github.com/cwj2001/cli-agents-mcp/issues/new/choose) · [Security](SECURITY.md)

The [Linux test suite](CONTRIBUTING.md#local-setup) and [installed-wheel checks](CONTRIBUTING.md#packaging-changes) run without model credentials. If your client uses a separate `uv tool` installation, run `uv tool install --reinstall .` after source changes and restart the server.

## License

[MIT](LICENSE) © 2026 cwj2001
