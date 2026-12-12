# cli-agents-mcp

Lean, zero-bloat async MCP servers for orchestrating terminal coding agent CLIs (**`omp`**, **`codex`**, **`pi`**, **`opencode`**, **`claude`**, **`agy`**) from Antigravity (`agy`) or any MCP client.

## Design Principles

- **One repo, one independent MCP server per CLI**: enable/disable each CLI independently in `mcp_config.json` with lazy loading so unused CLIs cost zero schema tokens.
- **No lowest-common-denominator abstraction**: `runtime.py` shares only process/streaming/watchdog/persistence primitives; each CLI keeps its exact native controls (`omp` thinking/preset/read_only/max_cost/restore, `codex` reasoning_effort/sandbox/worktree/review/output_schema, `pi` thinking/read_only/tools/offline/fork, `opencode` model#variant/agent/read_only/worktree/files/fork, `claude` effort/permission_mode/read_only/tools/max_budget/worktree/fork, `agy` effort/mode/read_only/sandbox/add_dirs/restore).
- **Zero prompt bloat**: passes `prompt` verbatim via stdin (no wrapper prompts), strips raw JSONL / encrypted thinking signatures from returned telemetry.
- **Idle-liveness over hard timeout**: keeps running as long as events/stderr arrive; only triggers `stalled` after `idle_timeout_sec` of silence while preserving session/thread IDs for resume.
- **Hard recursion guard**: `CLI_AGENTS_MCP_CALL_CHAIN` and `CLI_AGENTS_MCP_MAX_DEPTH` (default `2`, with `/proc` ancestor fallback) block cyclic or overly deep nested CLI calls across all adapters.

## Choosing an Agent CLI

Each wrapped CLI has distinct strengths and native controls, so you can route tasks to the best fit rather than forcing every job through one agent:

| CLI | Primary Strengths | Standout Native Controls in This Repo | Best Fit |
| --- | --- | --- | --- |
| **`codex`** | First-party OpenAI harness tuned for GPT reasoning models (Responses API, patch editing, structured outputs); strong OS-level sandboxing and dedicated review mode. | `codex_review`, `reasoning_effort`, `sandbox`, `worktree`, `output_schema` | Hard engineering tasks, deep bug hunting, large refactors, automated code reviews, high-autonomy test/fix loops. |
| **`claude`** | First-party Anthropic harness tuned for Claude models; strong codebase comprehension, careful refactoring, planning, and technical writing with built-in budget and permission controls. | `effort`, `permission_mode`, `tools`/`allowed_tools`, `max_budget_usd`, `worktree`, `fork` | Architecture/design reviews, nuanced refactors, documentation, and interactive/planned changes where strict tool or budget caps matter. |
| **`pi`** | Minimal, transparent harness with a lean core toolset, low prompt/context overhead, broad multi-provider switching, and programmable TypeScript extensions/skills. | `thinking`, `tools`/`exclude_tools`, `no_mcp`, `no_extensions`, `offline`, `fork` | Cross-provider model switching, ops/shell troubleshooting, token-efficient runs, and clean-context tasks without heavy wrapper prompts. |
| **`omp`** | Batteries-included fork of `pi` with richer built-in orchestration, role/preset routing, and custom multi-provider catalogs for mixing heterogeneous models under one CLI. | `thinking`, `preset`, `modelRoles`, `max_cost_usd`, `read_only`, `restore` | All-in-one multi-provider workflows (mixing OpenAI, Anthropic, and custom OpenAI-compatible gateways), cost-capped runs, and preset-driven automation. |
| **`opencode`** | Client/server architecture (persistent backend, session DB, multi-client/Web support) with built-in LSP awareness, active open-source plugin/MCP ecosystem, and named agents/variants. | `model#variant`, `agent`, `files`, `worktree`, `fork`, `auto_approve` | LSP-assisted development, MCP-heavy workflows, multi-agent profiles, and tasks that benefit from attaching files or managing persistent sessions across clients. |
| **`agy`** | First-party Google Antigravity CLI with direct protocol/quota support for Antigravity-hosted models (without proxy translation overhead) and multi-directory workspace access. | `effort`, `mode`, `sandbox`, `add_dirs`, `restore` | High-concurrency batch/background delegation and workloads targeting native Antigravity/Gemini models and quotas. |

### Quick Routing Guide

- **Hardest bugs, deep reasoning, or automated PR/diff reviews** → **`codex`** (`codex_start` / `codex_review`)
- **Codebase understanding, careful refactoring, planning, or technical docs** → **`claude`**
- **Lean context, quick ops/diagnostics, or clean cross-provider model switching** → **`pi`**
- **Unified multi-provider/custom-gateway workflows with presets & cost caps** → **`omp`**
- **LSP/MCP-centric workflows, named agent modes, or persistent multi-client sessions** → **`opencode`**
- **Native Antigravity/Gemini model & quota utilization or high-concurrency background jobs** → **`agy`**

## Layout

```text
src/cli_agents_mcp/
├── runtime.py      # Shared safe line reader, idle watchdog helpers, pidfd kill, recursion guard, atomic JSON
├── omp/            # python3 -m cli_agents_mcp.omp
├── codex/          # python3 -m cli_agents_mcp.codex
├── pi/             # python3 -m cli_agents_mcp.pi
├── opencode/       # python3 -m cli_agents_mcp.opencode
├── claude/         # python3 -m cli_agents_mcp.claude
└── agy/            # python3 -m cli_agents_mcp.agy
```

## Tools

### `omp` (`python3 -m cli_agents_mcp.omp`)
- `omp_models` — compact model selectors, supported `thinking` levels, and configured `modelRoles`
- `omp_start` — non-blocking `omp -p --mode=json` run (`model`, `thinking`, `preset`, `read_only`, `max_cost_usd`, `idle_timeout_sec`)
- `omp_wait` — event-driven wait with live MCP progress updates
- `omp_status` — live telemetry (`phase`, `active_tools`, `idle_sec`, `touched_files`, `usage`) or job list
- `omp_resume` — follow-up (`mode="continue"`) or non-interactive session recovery (`mode="restore"`, uses `--resume` with a continuation prompt since upstream `omp --restore` requires an interactive TTY)
- `omp_cancel` — clean process-group termination while keeping session files

### `codex` (`python3 -m cli_agents_mcp.codex`)
- `codex_models` — defaults from `~/.codex/config.toml` and compact models/efforts from configured `model_catalog_json`
- `codex_start` — non-blocking `codex exec --json` run (`model`, `reasoning_effort`, `sandbox`, `worktree`, `output_schema`, `idle_timeout_sec`)
- `codex_review` — non-blocking read-only `codex exec review` (`uncommitted`, `base`, `commit`, or custom `prompt`)
- `codex_wait` — event-driven wait with live MCP progress updates
- `codex_status` — live telemetry or job list
- `codex_resume` — continue an existing `thread_id` (`codex exec resume`)
- `codex_cancel` — clean process-group termination while keeping `thread_id`

### `pi` (`python3 -m cli_agents_mcp.pi`)
- `pi_models` — compact model selectors from `pi --offline --list-models`, thinking levels (`off..max`), and non-secret `settings.json` defaults
- `pi_start` — non-blocking `pi -p --mode json` run (`model`, `thinking`, `read_only`, `tools`, `exclude_tools`, `no_mcp`, `no_extensions`, `offline`, `idle_timeout_sec`)
- `pi_wait` — event-driven wait with live MCP progress updates
- `pi_status` — live telemetry or job list
- `pi_resume` — continue (`mode="continue"`), restore (`mode="restore"`), or fork (`mode="fork"`) a session
- `pi_cancel` — clean process-group termination while keeping session files

### `opencode` (`python3 -m cli_agents_mcp.opencode`)
- `opencode_models` — compact `provider/model` selectors from `opencode models --standalone` and non-secret config defaults
- `opencode_start` — non-blocking `opencode run --standalone --format json` run (`model`, `variant`, `agent`, `read_only` -> `--agent plan` without `--auto` plus default-deny `OPENCODE_CONFIG_CONTENT` on `permission` & `agent.plan.permission`, `auto_approve`, `worktree`, `files`, `idle_timeout_sec`)
- `opencode_wait` — event-driven wait with live MCP progress updates
- `opencode_status` — live telemetry or job list
- `opencode_resume` — continue (`mode="continue"`) or fork (`mode="fork"`) an existing `session_id`
- `opencode_cancel` — clean process-group termination while keeping `session_id`

### `claude` (`python3 -m cli_agents_mcp.claude`)
- `claude_models` — non-secret configured defaults/aliases from `~/.claude/settings.json`, valid effort levels, and permission modes
- `claude_start` — non-blocking `claude -p --output-format stream-json --verbose --include-partial-messages` run (`model`, `effort`, `read_only` -> `--permission-mode plan --tools Read,Grep,Glob --settings '{"disableAllHooks":true}'` with MCP disabled via `--strict-mcp-config`, falling back to `--disallowed-tools mcp__*,ReadMcpResourceTool,ListMcpResourcesTool` on managed workstations, `permission_mode`, `tools`, `allowed_tools`, `no_mcp`, `max_budget_usd`, `add_dirs`, `worktree`, `idle_timeout_sec`)
- `claude_wait` — event-driven wait with live MCP progress updates
- `claude_status` — live telemetry or job list
- `claude_resume` — continue (`mode="continue"`), restore (`mode="restore"`), or fork (`mode="fork"`) a session
- `claude_cancel` — clean process-group termination while keeping `session_id`

### `agy` (`python3 -m cli_agents_mcp.agy`)
- `agy_models` — model IDs from `agy models`, valid effort/mode options, and non-secret `~/.gemini/antigravity-cli/settings.json` defaults
- `agy_start` — non-blocking `agy --input-format stream-json --output-format stream-json` run (`model`, `effort`, `read_only` -> `--sandbox` + session-only `--settings` explicit `deny` rules for `write_file(*)`, `command(*)`, `mcp(*)`, `execute_url(*)`, `download_url(*)` overriding saved grants [upstream `agy 1.5.29` has no CLI flag to disable user/project hooks, though `PreToolUse` cannot bypass explicit `deny` rules], `mode`, `sandbox`, `dangerously_skip_permissions`, `add_dirs`, `idle_timeout_sec`)
- `agy_wait` — event-driven wait with live MCP progress updates
- `agy_status` — live telemetry or job list
- `agy_resume` — continue (`mode="continue"`) or restore (`mode="restore"`) an existing `conversation_id` (`--resume`)
- `agy_cancel` — clean process-group termination while keeping `conversation_id`

## Installation

Requires Python >= 3.11 and `mcp>=2.0.0`.

```bash
# Recommended: isolated non-editable install into ~/.local/bin (decouples live MCP servers from dev checkouts)
uv tool install .

# Publish local code changes to the installed MCP servers after development:
uv tool install --reinstall .

# Alternative: standard wheel install into an existing Python environment
pip install .
```

This installs 6 standalone executables (`omp-mcp`, `codex-mcp`, `pi-mcp`, `opencode-mcp`, `claude-mcp`, `agy-mcp`) into `~/.local/bin` (or your environment's `bin` dir), completely isolated from your git working tree.

## Antigravity (`agy`) Configuration

Add the adapters you actually use to `~/.gemini/config/mcp_config.json`.

- Point `"command"` at the installed executable (e.g. `"omp-mcp"`, or `"~/.local/bin/omp-mcp"` expanded to your home path if your MCP host launches with a minimal `PATH` like `/usr/bin:/bin`).
- `OMP_BIN` / `CODEX_BIN` / `PI_BIN` / `OPENCODE_BIN` / `CLAUDE_BIN` / `AGY_BIN` are **optional** overrides — omit them when the CLI is already on `PATH` or in standard install dirs (`~/.local/bin`, `~/.opencode/bin`, mise node bin), or set them explicitly when your MCP host starts with a minimal `PATH`.

```json
{
  "mcpServers": {
    "omp": {
      "command": "omp-mcp",
      "timeoutSeconds": -1,
      "tools": {
        "omp_wait": { "background": "always" }
      }
    },
    "codex": {
      "command": "codex-mcp",
      "timeoutSeconds": -1,
      "tools": {
        "codex_wait": { "background": "always" }
      }
    },
    "pi": {
      "command": "pi-mcp",
      "timeoutSeconds": -1,
      "tools": {
        "pi_wait": { "background": "always" }
      }
    },
    "opencode": {
      "command": "opencode-mcp",
      "timeoutSeconds": -1,
      "tools": {
        "opencode_wait": { "background": "always" }
      }
    },
    "claude": {
      "command": "claude-mcp",
      "timeoutSeconds": -1,
      "tools": {
        "claude_wait": { "background": "always" }
      }
    }
  }
}
```

> Tip: If your MCP host launches with a stripped `PATH` (for example `/usr/bin:/bin`), use the absolute path from `which omp-mcp` (e.g. `/path/to/.local/bin/omp-mcp`) and optionally set `"<CLI>_BIN": "/path/to/<cli>"` in `env`.

## Calling `agy` from Other MCP Clients

For non-`agy` clients (`omp`, `codex`, `claude`, `opencode`, `pi`), register `agy-mcp` (do **not** wire `agy` into `agy`'s own `mcp_config.json`; the built-in recursion guard also blocks self-calls):

```json
{
  "agy": {
    "command": "agy-mcp"
  }
}
```

## Tests

```bash
python3 -m pytest -v
```
