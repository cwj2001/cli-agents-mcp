# Client configuration

[Install the servers](../README.md#install) first. Choose the section for the **client you are using**, not the CLI you want it to run. For example, to call Antigravity from Codex, configure `agy-mcp` in Codex.

Merge entries into existing settings rather than replacing the file. Register only the agents you want to delegate to, and leave out the client's own adapter.

## Claude Code, OMP and Pi

These clients accept the same `mcpServers` format. For a trusted project, use the file for your client:

| Client | Project file |
| --- | --- |
| [Claude Code](https://code.claude.com/docs/en/mcp) | `.mcp.json` |
| [OMP](https://github.com/can1357/oh-my-pi/blob/main/docs/mcp-config.md) | `.omp/mcp.json` |
| [Pi](https://pi.dev/docs/latest/mcp) | `.pi/mcp.json` |

```json
{
  "mcpServers": {
    "codex": { "type": "stdio", "command": "codex-mcp" },
    "agy": { "type": "stdio", "command": "agy-mcp" }
  }
}
```

## Codex

Add a table per server in `~/.codex/config.toml` or a trusted project's `.codex/config.toml`. This [Codex configuration](https://developers.openai.com/codex/mcp) allows up to ten minutes per tool call:

```toml
[mcp_servers.agy]
command = "agy-mcp"
tool_timeout_sec = 600
```

## OpenCode

[OpenCode v2](https://opencode.ai/docs/mcp-servers/) uses `mcp.servers` in `opencode.jsonc` and takes the command as an array:

```json
{
  "mcp": {
    "servers": {
      "codex": { "type": "local", "command": ["codex-mcp"] }
    }
  }
}
```

When another client delegates **to** OpenCode, `opencode-mcp` runs `opencode run --standalone` per job. Use `opencode_resume` for continuity rather than relying on a shared daemon.

## Antigravity CLI

[Antigravity](https://antigravity.google/docs/mcp) reads `~/.gemini/config/mcp_config.json` globally and `.agents/mcp_config.json` in a workspace. The [minimal JSON example](../README.md#connect-a-client) works as is. To let the client continue working during a long wait, configure the matching wait tool:

```json
{
  "mcpServers": {
    "codex": {
      "command": "codex-mcp",
      "timeoutSeconds": 600,
      "tools": {
        "codex_wait": { "background": "always" }
      }
    }
  }
}
```

`background` and `timeoutSeconds` are Antigravity settings. A negative `timeoutSeconds` such as `-1` disables both connection and tool-call timeouts. It does not disable the job's `idle_timeout_sec`.

## CLI compatibility

The versions below are **observations, not minimum requirements**. On 2026-12-17 we checked `--version` and the relevant `--help` output on Linux. These are the CLIs the adapters launch, not the versions required to use them as MCP clients.

| CLI | Version inspected | Native interface used by the adapter |
| --- | --- | --- |
| Codex | `0.177.3` | `exec --json`, `exec review`, `exec resume` |
| Claude Code | `2.1.346` | `-p --output-format stream-json`, `--include-partial-messages` |
| Pi | `1.10.0` | `-p --mode json`, `--offline --list-models` |
| OMP | `19.7.0` | `-p --mode=json --wait-async`, `models --json` |
| OpenCode | `2.5.1` | `run --standalone --format json`, `models --standalone` |
| Antigravity | `1.5.32` | `--input-format stream-json --output-format stream-json`, `models` |

- **Real CLI checks** confirm the installed versions and advertised options. They do not establish that an authenticated job, a particular model or every flag combination works.
- **Fixture tests** exercise command construction, event parsing and job handling using simulated CLI output.
- **Wheel smoke tests** call the installed MCP servers over stdio. They check server identity, version and tool discovery, then start, inspect, wait for, resume and cancel jobs using local CLI fixtures. They do not contact model providers.

If an upgrade breaks a workflow, compare the relevant command's help with this table and [report the version and affected tool](https://github.com/cwj2001/cli-agents-mcp/issues/new/choose) with a redacted error.

## Troubleshooting

Reload the client after changing its configuration. If the [first task](../README.md#run-a-first-task) fails, check which process could not start:

- **The client cannot launch the server.** Run `command -v codex-mcp` in the installation environment. If the client has a different `PATH`, use the absolute path it prints as the server command.
- **The server cannot launch the agent.** Run `command -v codex` and check that the CLI is configured for the server's user. If necessary, set `CODEX_BIN` in the server process environment to the absolute path of `codex`, not `codex-mcp`. The other overrides are `CLAUDE_BIN`, `PI_BIN`, `OMP_BIN`, `OPENCODE_BIN` and `AGY_BIN`.
- **The client times out during a wait.** Check the original job with `<cli>_status` before starting another one. Adjust the client's tool-call timeout for long waits; changing `idle_timeout_sec` only affects how the server handles a silent job.
- **The job was cancelled when the client disconnected.** A stdio server owns its child processes. If the client stops that server, the server shuts down active jobs. Reconnect and check the original ID before [resuming](orchestrator-routing.md#waiting-and-resuming).
- **The CLI works in a terminal but cannot reach the provider through MCP.** Check whether the client passes the proxy variables your CLI needs to the server. Do not put proxy credentials in shared project settings.
