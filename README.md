# cli-agents-mcp

Run coding agents from any [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) client that supports local stdio servers. Start a task, keep working while the CLI runs, then collect the result or continue the session.

The package provides one independent server per CLI: `codex-mcp`, `claude-mcp`, `pi-mcp`, `omp-mcp`, `opencode-mcp` and `agy-mcp`. Register only the ones you need. Each CLI keeps its own authentication, model settings and tools.

## Quick start

### Prerequisites

- Python 3.11 or newer on a POSIX system. The runtime uses file locks and process groups. On Linux it also uses `/proc` for process identification and recursion checks.
- An MCP client that can launch local processes.
- At least one coding CLI installed and configured separately. Confirm it works from the account that will run the server. The example below uses `codex`.

### Install

```sh
git clone https://github.com/cwj2001/cli-agents-mcp.git
cd cli-agents-mcp
uv tool install .
```

Alternatively, run `python -m pip install .` from the checkout in an active virtual environment. Both methods install all six server commands and their Python dependencies, not the coding CLIs themselves.

### Connect a client

For clients that use `mcpServers` JSON, merge this entry into the client configuration:

```json
{
  "mcpServers": {
    "codex": { "command": "codex-mcp" }
  }
}
```

Reload the client and check that it lists `codex_start` and `codex_wait`. If Codex itself is your client, register a different CLI instead. See [client configuration](docs/client-configuration.md) for other formats, executable paths and timeouts.

### Run a first task

Call `codex_start` with the following arguments. Here `.` means the server's working directory. If the server did not start in this checkout, replace `.` with the absolute path to the checkout.

```json
{
  "cwd": ".",
  "prompt": "Read pyproject.toml and list the installed server commands.",
  "sandbox": "read-only"
}
```

The call returns a `job_id` immediately. Pass that value to `codex_wait` as `job_id`. When `state` is `done`, `final_text` should list the six commands. If the job fails, inspect `error` and use `codex_status` with the same ID for details.

## Choosing an Agent CLI

Choose the CLI for **how the task should run**. Choose the model separately, or omit `model` to use the CLI's configured default.

| CLI | Useful when you need to… | Relevant controls |
| --- | --- | --- |
| `codex` | Review a Git diff or produce a result that conforms to a JSON schema. | `codex_review` for diffs; `codex_start` with `output_schema` for structured results |
| `claude` | Restrict which tools a job can use or explore alternatives from the same conversation. | `permission_mode`, `tools`, `allowed_tools`, `max_budget_usd`, session fork |
| `pi` | Run a focused lookup or compare models with extensions and MCP tools disabled. | `tools`, `exclude_tools`, `no_extensions`, `no_mcp` |
| `omp` | Reuse a tool setup across multi-step tasks, such as code navigation, editing and browser checks. | `preset`, `profile`, `tools`, `max_cost_usd` |
| `opencode` | Attach files or use a named agent for LSP-assisted edits. | `files`, `agent`, `variant`, `worktree` |
| `agy` | Work across directories in an Antigravity sandbox or recover an interrupted conversation. | `add_dirs`, `sandbox`, `mode`, session restore |

## Available tools

Replace `<cli>` with the CLI name, for example `pi_start`. Your MCP client may add a server prefix to tool names.

| Tool | Purpose |
| --- | --- |
| `<cli>_models` | Inspect model selectors or configured defaults and aliases. |
| `<cli>_start` | Start a job with `cwd` and `prompt` and return its `job_id`. |
| `<cli>_wait` | Wait for the result with progress notifications, without polling. |
| `<cli>_status` | Inspect one job by ID or omit the ID to list recent jobs. |
| `<cli>_resume` | Continue a recorded session and return a new job ID. |
| `<cli>_cancel` | Stop a job. This does not undo file changes. |
| `codex_review` | Review uncommitted changes, a base branch or a commit in read-only mode. |

## Jobs and sessions

Use the same server for a job's start, wait and follow-up calls. Keep the `job_id` rather than a CLI-specific thread or session ID. A resumed job has its own ID; use that new ID for the next wait.

`idle_timeout_sec` limits how long a job can go without output, not its total runtime. The default is 600 seconds; `0` disables the idle timeout. If a job stalls, check its status before resuming. The client's tool-call timeout is independent.

See the [orchestrator guide](docs/orchestrator-routing.md) for model selectors, session forks, recovery and parallel edits.

## Permissions

- Use a trusted checkout and grant only the access the task needs. Jobs can edit files or run commands by default. For analysis, use `sandbox="read-only"` with `codex_start` or `read_only=true` with the other adapters.
- Read-only controls vary by CLI. Tool restrictions are not an OS sandbox, and a separate Git worktree isolates edits, not permissions.
- Avoid registering an agent's own server inside that agent. The servers guard against recursive calls and limit nested delegation to two levels by default (`CLI_AGENTS_MCP_MAX_DEPTH`).

## Development

From the checkout in a virtual environment:

```sh
python -m pip install -e . pytest pytest-asyncio
python -m pytest -v
```

If your client uses a separate `uv tool` installation, run `uv tool install --reinstall .` after changing the source and restart the server.
