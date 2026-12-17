# Changelog

## Unreleased

### Added

- Six independent stdio MCP servers for Codex, Claude Code, Pi, OMP, OpenCode and Antigravity CLI. Each uses the underlying CLI's configuration and default model.
- Background jobs with progress updates, status, cancellation and follow-up prompts. Selected adapters also support session forks or recovery after interruptions.
- Read-only options for delegated analysis, a dedicated Codex diff review tool and adapter-specific controls for worktrees, tool selection and budgets.
- [Client setup and CLI compatibility](docs/client-configuration.md), [orchestration examples](docs/orchestrator-routing.md) and links to the project, source and issue tracker in the Python package metadata.
