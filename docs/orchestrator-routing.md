# Delegating a task

Choose a [CLI](../README.md#choosing-an-agent-cli) for the tools and permissions the job requires. The CLI name does not identify the model.

## Model selection is optional

Omit `model` to use the CLI's default. If you need to choose, favor speed and low cost for simple lookups, balance cost and quality for routine edits, and favor reasoning ability for complex debugging or design.

Only query the selected CLI's `<cli>_models` tool when you need an explicit model. Use the returned selector or configured ID, not a guessed model name.

| Tool | What to pass as `model` | Optional tuning |
| --- | --- | --- |
| `codex_models` | `models[].slug` from the local catalog, if configured | `reasoning_effort` from that entry's `efforts` |
| `claude_models` | `configured.model` or a configured alias from `aliases` | `effort` |
| `pi_models` | `models[].selector` | `thinking`; the discovery field `models[].thinking` is a boolean, not a list of levels |
| `omp_models` | `models[].selector` | `thinking` from that entry's `thinking` list |
| `opencode_models` | `models[].selector` | Use `variant` or append `#variant` to the selector, not both |
| `agy_models` | `models[].id` | `effort` |

Discovery describes configuration, not guaranteed access. If `showing` is less than `total_matched`, narrow the search with `query`. `claude_models` returns defaults and aliases rather than a searchable catalog.

## Execution constraints

- **Read-only:** Use `codex_review` for a diff or `codex_start(sandbox="read-only")` for general analysis. On the other five adapters, set `read_only=True`. For example, an OpenCode attachment review needs `files` **and** `read_only=True`: `files` alone leaves automatic approval on by default.
- **Parallel writes:** `codex_start`, `claude_start` and `opencode_start` accept `worktree=True`. A worktree separates edits; it does not restrict permissions. In a shared checkout, serialize overlapping changes.
- **Budgets:** `claude_start` forwards `max_budget_usd` and `omp_start` forwards `max_cost_usd`. Both rely on CLI cost accounting, not a provider billing limit.

## Waiting and resuming

Call `<cli>_wait(job_id)` with the ID returned by start, review or resume. `idle_timeout_sec` measures silence, not total runtime.

To continue a recorded session, pass the previous `job_id` and a non-empty `prompt` to `<cli>_resume`. Use the **new** job ID for the next wait.

- `codex_resume` takes no `mode` argument. `opencode_resume` defaults to `mode="continue"` and also requires a prompt.
- For an interrupted job, `omp_resume`, `pi_resume`, `claude_resume` and `agy_resume` accept `mode="restore"` without a new prompt.
- To try another approach without changing the original conversation, use `mode="fork"` with a new prompt on `claude_resume`, `pi_resume` or `opencode_resume`. A conversation fork is not a separate checkout.
