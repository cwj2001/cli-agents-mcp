# Delegating a task

Choose a [CLI](../README.md#choosing-an-agent-cli) for the tools and permissions the job requires. The CLI name does not identify the model.

## Model selection is optional

Omit `model` on **start** for the CLI's default. On **resume**, omitting it inherits the previous explicit selection. For a new task, favor speed and low cost for lookups, balance cost and quality for routine edits, and favor reasoning ability for complex debugging or design.

Only query the selected CLI's `<cli>_models` tool when you need an explicit model. Use the returned selector or configured ID, not a guessed model name.

| Tool | What to pass as `model` | Optional tuning |
| --- | --- | --- |
| `codex_models` | `models[].slug` from the local catalog, if configured | `reasoning_effort` from that entry's `efforts` |
| `claude_models` | `configured.model` or a configured alias from `aliases` | `effort` |
| `pi_models` | `models[].selector` | `thinking`; the discovery field `models[].thinking` is a boolean, not a list of levels |
| `omp_models` | `models[].selector` | `thinking` from that entry's `thinking` list |
| `opencode_models` | `models[].selector` | `variant` needs a model. Set it separately or append `#variant` to the selector, not both. |
| `agy_models` | `models[].id` | `effort` |

Discovery describes configuration, not guaranteed access. Check the selected model's supported effort levels: a CLI may clamp the requested level. If `showing` is less than `total_matched`, narrow the search with `query`. `claude_models` returns defaults and aliases rather than a searchable catalog. CLI-based discovery has a 20-second deadline, plus process cleanup.

## Execution constraints

- **Diff review:** `codex_review` accepts at most one of `uncommitted=true`, `base`, `commit` or a custom `prompt`. With none, it reviews uncommitted changes. For custom instructions and a specific diff together, describe both in the prompt alone.
- **Tool limits:** Omit explicit `tools` when using `read_only` with Claude Code, Pi or OMP. For Claude Code also omit `allowed_tools` and `permission_mode`; the adapter selects `plan`. Antigravity's read-only settings restrict built-in actions but do not disable user hooks.

- **Read-only:** Use `codex_review` for a diff or `codex_start(sandbox="read-only")` for general analysis. On the other five adapters, set `read_only=True`. For example, an OpenCode attachment review needs `files` **and** `read_only=True`: `files` alone leaves automatic approval on by default.
- **Parallel writes:** `codex_start`, `claude_start` and `opencode_start` accept `worktree=True`. A worktree separates edits; it does not restrict permissions. In a shared checkout, serialize overlapping changes. `add_dirs` must point to existing directories; relative paths resolve against `cwd`.
- **Budgets:** `claude_start` forwards `max_budget_usd` and `omp_start` forwards `max_cost_usd`. Both rely on CLI cost accounting, not a provider billing limit.

## Waiting and resuming

Call `<cli>_wait(job_id)` on the same server instance that started the job. A client-side timeout does not mean the job stopped. Check `<cli>_status(job_id)` first. Shutting down the server can cancel its jobs.

| State | What to do |
| --- | --- |
| `done` | Read `final_text`. If `final_text_truncated` is true, `final_text_path` points to the full local result or event log. The inline preview is limited to 32,000 characters when a durable copy exists. |
| `failed` | Check `error` and `exit_code`. A CLI can exit successfully without producing a usable answer. |
| `stalled` | Check startup and output. `idle_timeout_sec` measures silence (600 seconds by default; `0` disables it), not total runtime. |
| `cancelled` | Inspect changes before continuing. Cancellation is not rollback. |
| `cost_limit` | Check the CLI budget before deciding whether to continue. |

Check `terminated` separately in wait and single-job status results. `false` means shutdown is not confirmed, even if a result is available. Inspect the job and use `<cli>_cancel` for remaining processes before reusing the workspace. If status reports `orphaned_unverified`, the server cannot safely stop the process; verify it manually.

To continue a recorded session, pass the previous `job_id` and a non-empty `prompt` to `<cli>_resume`. Use the **new** job ID for the next wait. If the CLI never recorded a session, thread or conversation ID, start a new job instead.

- `codex_resume` takes no `mode` argument. It retains `add_dirs` and the original Git repository check setting. `opencode_resume` defaults to `mode="continue"` and also requires a prompt.
- For an interrupted job, `omp_resume`, `pi_resume`, `claude_resume` and `agy_resume` accept `mode="restore"` without a new prompt.
- For an alternative conversation, use `mode="fork"` with a new prompt on `claude_resume`, `pi_resume` or `opencode_resume`. Forking alone does not isolate files. Claude Code also requests a new worktree when forking a parent that used `worktree`; Pi and OpenCode do not.
