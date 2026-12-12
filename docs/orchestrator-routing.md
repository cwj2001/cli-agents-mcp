# Orchestrator Routing Guide (CLIs & Models)

Reference for an orchestrating agent (or MCP host) deciding **which wrapped CLI**, **which backend model**, and **which native flags** to assign to each delegated task via `cli-agents-mcp`.

---

## 0. Core Rule: Decouple CLI Harness From Backend Model

**Never assume a CLI's name tells you which vendor's models are available.** A CLI defines a **harness + API protocol**, while the host's config or LLM gateway defines the **actual backend models**:

- **`claude` CLI ≠ guaranteed official Anthropic Claude models.** Claude Code speaks the Anthropic Messages API (`ANTHROPIC_BASE_URL`). On many hosts it is pointed at an LLM gateway that maps `model` and `sonnet`/`opus`/`haiku` (`ANTHROPIC_DEFAULT_*_MODEL`) to **gateway-hosted or bridged non-Anthropic (e.g., GPT) models**, with **no official Claude models available**.
- **`codex`, `omp`, `pi`, and `opencode`** may point at direct vendor APIs, OAuth backends, or custom OpenAI-compatible gateways.
- **`agy`** speaks Antigravity's native backend (typically exposing Gemini models and Antigravity-hosted Claude variants directly without proxy translation).

### Mandatory Runtime Discovery Step

Before assigning models in a new session or host, call `<cli>_models` on the enabled servers and inspect what is actually configured:

| Server | Discovery Tool | Key Fields to Inspect |
| --- | --- | --- |
| `codex` | `codex_models(query=...)` | `configured.model`, `configured.model_provider`, `models[].slug`, `supported_reasoning_levels` |
| `claude` | `claude_models()` | `configured.model`, `configured.ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL` (reveals whether aliases map to official Claude or gateway/GPT models) |
| `omp` | `omp_models(query=..., provider=...)` | `configured.modelRoles`, `models[].selector`, `thinking`, `context`, `max_out` |
| `pi` | `pi_models(query=..., provider=...)` | `configured`, `models[].selector`, `thinking`, `images` |
| `opencode` | `opencode_models(query=..., provider=...)` | `configured.model`, `models[]` (`provider/model`) |
| `agy` | `agy_models(query=...)` | `configured.model`, `models[]` (native Antigravity IDs, e.g., Gemini 4 / Orchestrator / hosted Claude) |

### Protocol-Fit Principle

Once you know which CLIs expose which models on the host, match each model family to its **native protocol harness** whenever possible:

1. **GPT reasoning models** (e.g., `gpt-6.3-astra`, `gpt-6.2-sol`) → prefer **`codex`** (first-party Responses API, native `reasoning_effort`, `codex_review`, `output_schema`, zero protocol translation) or **`omp` / `pi` / `opencode`** (direct OpenAI Responses). Avoid routing GPT models through a gateway-bridged `claude` CLI (adds Anthropic Messages ↔ OpenAI translation overhead) **unless** you specifically need `claude`'s harness guardrails (`max_budget_usd`, strictest `read_only`, `permission_mode`, `worktree` + `fork`).
2. **Official / native Claude models** (when actually exposed on the host) → route to whichever CLI serves them natively (check `claude_models`, `agy_models`, `omp_models`, `opencode_models`). If `claude` CLI is gateway-backed by GPT and `agy` (or another CLI) hosts native Claude models, use the CLI that actually serves Claude.
3. **Gemini models** (e.g., `gemini-4-neon-*`, `gemini-pro-orchestrator-*`) → prefer **`agy`** for direct Antigravity protocol/quota access without proxy translation; fall back to `omp`/`opencode` if exposed there.

---

## 1. CLI Harness & Hard-Constraint Matrix

Filter candidates by **hard execution constraints** before optimizing for model preference:

| Capability / Constraint | `codex` | `claude` | `pi` | `omp` | `opencode` | `agy` |
| --- | --- | --- | --- | --- | --- | --- |
| **Execution Mode** | `codex exec --json` | `claude -p stream-json` | `pi -p --mode json` | `omp -p --mode=json` | `opencode run --standalone --format json` (isolated per job) | `agy stream-json` |
| **Model Selector** | Bare slug (`gpt-6.3-astra`) | Model ID or alias (`sonnet`/`opus`/`haiku`) | `provider/id` or `provider/id:thinking` | `provider/id` | `provider/model` or `provider/model#variant` | Native ID (`gemini-4-neon-high`) |
| **Effort / Thinking Param** | `reasoning_effort`: `none..max`, `ultra` | `effort`: `low..max` | `thinking`: `off..max` | `thinking`: `off..max`, `auto` | `variant` (or `#variant`) | `effort`: `none..max` + `mode` |
| **Native `worktree` Isolation** | Yes (`bool`) | Yes (`bool \| str`) | No | No | Yes (`bool \| str`) | No |
| **`read_only` Enforcement** | `sandbox="read-only"` (OS sandbox) + `codex_review` | **Strictest**: `plan` + `Read,Grep,Glob` + `disableAllHooks` + MCP disabled | `read,grep,find,ls` + `--no-mcp` | `--no-tools --tools read,grep,glob` | `--agent plan` + `auto_approve=False` + default-deny permissions | `--sandbox` + explicit `deny` rules *(cannot disable user hooks via CLI flag in `1.5.29`)* |
| **Hard Cost Cap (USD)** | No | `max_budget_usd` | No | `max_cost_usd` | No | No |
| **Strict JSON Output Schema** | `output_schema` | No | No | No | No | No |
| **Dedicated Diff Review Tool** | `codex_review` | No | No | No | No | No |
| **Resume Modes** | `continue` | `continue`, `restore`, `fork` | `continue`, `restore`, `fork` | `continue`, `restore` | `continue`, `fork` | `continue`, `restore` |
| **Multi-Dir / File Inputs** | `add_dirs` | `add_dirs` | — | `add_dirs` | `files` | `add_dirs` |
| **Tool / Plugin Strip-Down** | `sandbox`, `profile` | `tools`, `allowed_tools`, `no_mcp`, `permission_mode` | `tools`, `exclude_tools`, `no_mcp`, `no_extensions`, `offline` | `tools`, `preset`, `profile`, `service_tier` | `agent`, `auto_approve` | `mode`, `sandbox`, `dangerously_skip_permissions` |

---

## 2. Per-CLI Strengths & When to Avoid

### `codex`
- **Use when**: Running OpenAI GPT reasoning models via native Responses API; automated PR/uncommitted/commit code review (`codex_review`); tasks needing strict machine-readable JSON (`output_schema`); parallel isolated writes (`worktree=True`); OS-level `sandbox` isolation; high-autonomy debugging, code migration, or test/fix loops.
- **Avoid when**: You need non-OpenAI models (Gemini/Claude), session branching (`fork`), or a hard USD cap.

### `claude`
- **Use when**: You need the strictest `read_only` isolation (`plan` + `Read,Grep,Glob` + `disableAllHooks` + MCP off), fine-grained `permission_mode` / `tools` / `allowed_tools` control, a hard `max_budget_usd` cap, or `worktree` + `fork` in one harness. If `claude_models` shows native/direct Claude models, also ideal for nuanced refactoring, architecture reviews, and technical docs.
- **Avoid when**: `claude_models` reveals the gateway is bridging GPT models (and no official Claude models are present) **and** you do not specifically need `claude`'s harness guardrails—route GPT workloads to `codex`, `omp`, `pi`, or `opencode` instead to avoid Anthropic-protocol translation overhead.

### `pi`
- **Use when**: You want the lowest prompt/context overhead and minimal harness interference; quick ops/shell troubleshooting; clean cross-provider model switching; A/B model comparison (`no_mcp=True`, `no_extensions=True`, `offline=True`); fine-grained tool pruning (`tools` / `exclude_tools`); or branching exploration (`fork`).
- **Avoid when**: You need `worktree` isolation, `add_dirs`, cost caps, or heavy built-in orchestration/browser/LSP tools.

### `omp`
- **Use when**: You want one multi-provider CLI spanning OpenAI, Anthropic, Google, and custom gateways with rich built-in tooling (LSP, AST edit, Python/JS eval, browser/desktop verification), `preset` / `profile` / `service_tier` controls, `add_dirs`, `max_cost_usd` enforcement, or `restore` recovery after stalls.
- **Avoid when**: You need minimal prompt overhead (use `pi`), native `worktree` isolation (use `codex`/`claude`/`opencode`), or session `fork`.

### `opencode`
- **Use when**: You want multi-provider models with built-in LSP awareness, named `agent` profiles, explicit `files` attachment, `model#variant` switching, `worktree` isolation, or session `fork`.
- **Avoid when**: You expect a shared persistent background daemon across external TUI/Web clients (this MCP wrapper intentionally runs `opencode run --standalone` per job for isolation; continuity is via `opencode_resume`), or you need `add_dirs` / USD caps.

### `agy`
- **Use when**: Targeting native Antigravity-hosted models and quotas (e.g., Gemini 4 Neon/Carbon/Hydrogen, Orchestrator models, or Antigravity-hosted Claude) without proxy translation; high-concurrency background delegation; or multi-directory (`add_dirs`) tasks with `sandbox` + `restore`.
- **Avoid when**: You need OpenAI GPT models (not exposed by `agy`), native `worktree` isolation, session `fork`, or hook-free strict read-only guarantees (upstream `agy 1.5.29` has no CLI flag to disable user/project hooks, though explicit `deny` rules block built-in write/exec/MCP tools).

---

## 3. Model Capability Tiers & Tradeoffs

Map tasks to a **model tier** first, then pick the concrete model ID returned by `<cli>_models`:

| Tier | Representative Model Families *(verify via `*_models`)* | Strengths | Tradeoffs / Guardrails |
| --- | --- | --- | --- |
| **Frontier Reasoning** | **OpenAI**: `gpt-6.3-astra`, `gpt-6.2-astra`<br>**Anthropic** *(if hosted)*: `claude-opus-*`, `claude-fable-*`<br>**Google**: `gemini-4-neon-*`, `gemini-pro-orchestrator-*` | Hard multi-file debugging, complex refactors, cross-language code migration, frontend/visual design, security/root-cause analysis, deep research. | Higher latency/cost. **`gpt-6.3-astra`** is highly token-efficient vs peers and strong at coding/frontend/migration, but is more persistent at working around obstacles and shows slightly higher confident-guess hallucination rates—pair with `sandbox="read-only"` or `worktree=True` and explicit verification criteria. |
| **Daily Workhorse** | **OpenAI**: `gpt-6.2-sol`, `gpt-6.1-sol`<br>**Anthropic** *(if hosted)*: `claude-sonnet-*`<br>**Google**: `gemini-4-neon` (`medium`/`high`), `gemini-4-carbon-*` | Routine feature implementation, test writing, targeted bug fixes, code review passes, documentation updates. | Best cost/quality balance for 80% of engineering tasks; default to `medium` or `high` effort before escalating to `xhigh`/`max`. |
| **Fast / Lightweight** | **OpenAI**: `gpt-*-luna`, `gpt-6.1-terra`<br>**Anthropic** *(if hosted)*: `claude-haiku-*`<br>**Google**: `gemini-4-hydrogen-*` | Repo triage, log scanning, mechanical renames/edits, formatting, quick read-only lookups. | Do not use for ambiguous architecture design or subtle concurrency/security bugs. |

### Effort / Thinking Budget Heuristic

- **`low` / `medium`**: Mechanical edits, simple lookups, routine tests, fast iterations.
- **`high`**: Default for non-trivial coding, PR review, and multi-file changes.
- **`xhigh` / `max` / `ultra`**: Reserved for genuinely hard bugs, subtle race conditions, complex migrations, or deep audits—avoid using as a blanket default.

---

## 4. Orchestrator Routing Algorithm & Task Recipes

Follow this 4-step procedure when delegating:

1. **Discover**: Check available CLIs and their live models via `<cli>_models` (cache per session; pay special attention to `claude_models` to know what its gateway actually serves).
2. **Filter by hard constraints**: Eliminate CLIs missing a required guardrail (`worktree`, strict `read_only`, `output_schema`, USD cap, `fork`, `add_dirs`, `files`).
3. **Select model tier + native-protocol CLI**: Pick the cheapest tier that reliably solves the task, then pick the CLI that speaks that model's native protocol (avoiding gateway translation unless a harness feature overrides it).
4. **Dispatch cleanly**: Send a concise, verbatim task prompt (no wrapper boilerplate), pass explicit acceptance/verification criteria, and wait with `<cli>_wait(job_id)`—never poll `<cli>_status` in a loop.

### Concrete Task-to-(CLI, Model Tier, Flags) Recipes

| Task Type | Primary CLI & Tool | Recommended Model Tier | Key Flags | Fallback |
| --- | --- | --- | --- | --- |
| **Automated diff / PR code review** | `codex` (`codex_review`) | Frontier or Workhorse GPT (`gpt-6.3-astra` / `gpt-6.2-sol`) | `uncommitted=True` or `base=...`, `reasoning_effort="high"` | `claude_start(read_only=True)` or `pi_start(read_only=True)` |
| **Machine-parsed audit / structured JSON** | `codex` (`codex_start`) | Workhorse or Frontier GPT | `sandbox="read-only"`, `output_schema=<path>` | — (only `codex` enforces `output_schema`) |
| **Hard bug / deep root-cause / complex migration** | `codex` (`codex_start`) | Frontier GPT (`gpt-6.3-astra`, `high`/`xhigh`) | `sandbox="workspace-write"` (or `worktree=True`) | `agy` (Gemini 4 Neon `high`/`xhigh`) or `omp` |
| **Parallel multi-module feature implementation** | `codex` / `claude` / `opencode` | Workhorse or Frontier (matched to native protocol) | **`worktree=True`** on every concurrent writer | `omp` / `agy` **only** with strictly disjoint file scopes |
| **Strict read-only security or architecture audit** | `claude` (`claude_start`) | Best Frontier model actually served by `claude_models` | `read_only=True`, `effort="high"`, `max_budget_usd=...` | `codex_start(sandbox="read-only")` or `pi_start(read_only=True, no_extensions=True)` |
| **Budget-capped long autonomous task** | `omp` (`omp_start`) or `claude` (`claude_start`) | Workhorse or Frontier | `max_cost_usd=...` (`omp`) or `max_budget_usd=...` (`claude`) | — |
| **Lean ops diagnostics / zero-overhead A-B test** | `pi` (`pi_start`) | Fast or Workhorse (any configured provider) | `read_only=True`, `no_mcp=True`, `no_extensions=True`, `offline=True` | `codex_start(sandbox="read-only", reasoning_effort="low")` |
| **Multi-approach design exploration** | `opencode` / `pi` / `claude` | Workhorse or Frontier | Initial analysis → `*_resume(mode="fork")` per branch | Separate `worktree=True` jobs |
| **LSP-heavy edits or explicit file-attached review** | `opencode` (`opencode_start`) | Workhorse or Frontier (native/gateway) | `files=[...]`, `worktree=True`, `variant=...` | `omp_start` |
| **High-concurrency batch / native Gemini or Antigravity-hosted Claude** | `agy` (`agy_start`) | Native `gemini-4-neon-*`, `gemini-4-hydrogen-*`, or hosted `claude-*` from `agy_models` | `mode="accept-edits"` (or `read_only=True`), `sandbox=True`, `add_dirs=[...]` | `omp_start` / `opencode_start` |

---

## 5. Orchestrator Safety & Concurrency Guardrails

- **Recursion guard**: All servers enforce `CLI_AGENTS_MCP_CALL_CHAIN` and `CLI_AGENTS_MCP_MAX_DEPTH` (default `2`). Never wire a CLI to call its own MCP server (e.g., do not register `agy-mcp` inside `agy`).
- **Idle-liveness vs wall-clock timeout**: `idle_timeout_sec` terminates a job only after prolonged silence (no events/stderr), not total runtime (`0` disables). On a `stalled` job, inspect telemetry and continue via `*_resume(mode="restore")` (`omp`/`pi`/`claude`/`agy`) or `mode="continue"` (`codex`/`opencode`).
- **Parallel writes**: Enable `worktree=True` on `codex`, `claude`, or `opencode` whenever multiple writers touch the same repo; for `omp`, `pi`, and `agy`, assign strictly disjoint files and serialize shared-file edits.
- **High-autonomy models**: When delegating write access to persistent frontier models (e.g., `gpt-6.3-astra`), state explicit scope boundaries, forbidden actions, and exact verification commands in the prompt, and prefer `worktree=True` or `sandbox="workspace-write"`.
