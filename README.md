# <img src="docs/assets/cli-agents-mcp.svg" alt="cli-agents-mcp" width="100%">

<p align="center">
  <strong>Delegate work to the coding CLIs you already use, from one MCP client.</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick&nbsp;start</a> &nbsp;&nbsp;
  <a href="#choosing-an-agent-cli">Supported&nbsp;agents</a> &nbsp;&nbsp;
  <a href="docs/client-configuration.md">Client&nbsp;setup</a> &nbsp;&nbsp;
  <a href="docs/orchestrator-routing.md">Orchestration&nbsp;guide</a>
</p>

## How it works

Give your client a task like this:

> Ask Codex to review my uncommitted changes. In parallel, ask Pi to find the tests for session recovery. Compare the findings and tell me which cases are missing.

Your client starts both jobs and gets a `job_id` for each. It can keep working, collect results as they arrive, or ask either agent a follow-up in its original session.

Each CLI runs through its own local [MCP](https://modelcontextprotocol.io/) server. Register just the agents you need. They keep their existing logins, model settings and tools.

<details>
<summary><strong>Why MCP rather than ACP?</strong></summary>

These protocols answer different questions:

| What are you building? | What fits? |
| --- | --- |
| An editor that hosts an interactive agent conversation | [Agent Client Protocol (ACP)](https://agentclientprotocol.com/get-started/introduction) gives the client a session, streamed updates and [permission requests](https://agentclientprotocol.com/protocol/v1/prompt-turn). |
| An existing MCP client that delegates part of its work | [MCP tools](https://modelcontextprotocol.io/specification/latest/server/tools) let the client call `codex_review` or `pi_start` and use the results in its own conversation. |

This project uses the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) over stdio. It implements **CLI adapters, not a new protocol**. The adapters launch native commands, translate their events and track jobs. For example, `codex_review` runs `codex exec review` and returns a `job_id` for `codex_wait`. That ID identifies a run, not an ACP session.

Using ACP directly would require the caller to speak ACP and each target to offer an ACP endpoint or bridge. Here, the caller already speaks MCP and the target only needs its CLI. The two can also work together: an editor can [pass MCP servers to an ACP agent](https://agentclientprotocol.com/protocol/v1/session-setup#creating-a-session), which can then call these tools.

</details>

## Quick start

You'll need Python 3.11+ on a POSIX system, a client that supports MCP over stdio, and at least one coding CLI installed and signed in.

### Install

```sh
git clone https://github.com/cwj2001/cli-agents-mcp.git
cd cli-agents-mcp
uv tool install .
```

Prefer pip? Run `python -m pip install .` in a virtual environment instead of the last command. Both methods install all six adapters, not the underlying CLIs.

### Connect a client

To delegate to Codex, add this entry to a client that uses `mcpServers` JSON:

```json
{
  "mcpServers": {
    "codex": { "command": "codex-mcp" }
  }
}
```

Reload your client and look for `codex_start` and `codex_wait`. To try the parallel example above, add `pi-mcp` as a second server.

**Using Codex as the client?** Register a different agent, such as `agy-mcp`. See [configuration examples for all six clients](docs/client-configuration.md) for the exact format.

### Run a first task

Call `codex_start` with these arguments. Replace `.` with the absolute path to this checkout if the server runs elsewhere.

```json
{
  "cwd": ".",
  "sandbox": "read-only",
  "prompt": "Read pyproject.toml and list the installed server commands."
}
```

Pass the returned `job_id` to `codex_wait`. When `state` is `done`, look for the six commands in `final_text`. If the job fails, check `error` and the [troubleshooting guide](docs/client-configuration.md#troubleshooting).

## Choosing an Agent CLI

Choose the tools and permissions the task needs. Omit `model` to keep the CLI's default, or [select a model explicitly](docs/orchestrator-routing.md#model-selection-is-optional). See [CLI compatibility](docs/client-configuration.md#cli-compatibility) for the versions and options checked.

| Agent | Server command | A good fit for |
| --- | --- | --- |
| Codex | `codex-mcp` | Reviewing Git diffs or returning schema-validated JSON |
| Claude Code | `claude-mcp` | Limiting tools and spending, or forking a conversation |
| Pi | `pi-mcp` | Focused lookups with extensions and MCP tools disabled |
| OMP | `omp-mcp` | Reusing presets across multi-step editing and verification tasks |
| OpenCode | `opencode-mcp` | Attaching files or choosing a named agent for LSP-assisted edits |
| Antigravity | `agy-mcp` | Working across directories or restoring an interrupted task |

## Working with jobs

**Start** returns immediately. **Wait** reports progress without polling. **Resume** continues a recorded conversation and returns a new job ID. Keep using the same adapter for each step.

<details>
<summary><strong>Tool reference</strong></summary>

Replace `<cli>` with the command name before `-mcp`, for example `pi_start`. Clients may add their own prefix.

| Tool | When to use it |
| --- | --- |
| `<cli>_models` | Inspect configured models, defaults or aliases. |
| `<cli>_start` | Send a `prompt` and working directory (`cwd`). |
| `<cli>_wait` | Collect the result for a `job_id`. |
| `<cli>_status` | Inspect one job or omit the ID to list recent jobs. |
| `<cli>_resume` | Ask a follow-up using the previous `job_id`. Wait on the new ID. |
| `<cli>_cancel` | Stop a job without undoing its file changes. |
| `codex_review` | Review uncommitted changes, a base branch or a commit. |

</details>

<details>
<summary><strong>Timeouts, session recovery and nested jobs</strong></summary>

`idle_timeout_sec` limits silence, not total runtime. The default is 600 seconds; `0` disables the idle timeout. Client tool-call timeouts are independent. Check the original job's status before retrying a timed-out call.

See [waiting and resuming](docs/orchestrator-routing.md#waiting-and-resuming) for CLI-specific restore and fork options.

Avoid registering an agent's own server inside that agent. The adapters block recursive calls and limit nested delegation to two levels by default (`CLI_AGENTS_MCP_MAX_DEPTH`). On Linux, they also use `/proc` to identify processes and recover the call chain.

</details>

> [!IMPORTANT]
> Run jobs in trusted checkouts. Agents can edit files or run commands by default. For analysis, use `sandbox="read-only"` with `codex_start` or `read_only=true` with other adapters. Tool restrictions and Git worktrees are not OS sandboxes.

## Development

[![CI](https://github.com/cwj2001/cli-agents-mcp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cwj2001/cli-agents-mcp/actions/workflows/ci.yml)

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Report a bug or request a feature](https://github.com/cwj2001/cli-agents-mcp/issues/new/choose) · [Report a security issue privately](SECURITY.md)

GitHub Actions runs the Linux test suite with local CLI fixtures. A separate job installs the wheel in a clean environment and checks all six MCP servers over stdio. Neither job needs model credentials.

<details>
<summary><strong>Run the tests from a checkout</strong></summary>

In a virtual environment:

```sh
python -m pip install -e '.[test]'
python -m pytest -v
```

If your MCP client uses a separate `uv tool` installation, run `uv tool install --reinstall .` and restart the server after source changes.

</details>

## License

[MIT](LICENSE) © 2026 cwj2001
