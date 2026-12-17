# Contributing to cli-agents-mcp

For a bug or feature, [open an issue](https://github.com/cwj2001/cli-agents-mcp/issues/new/choose) with the affected CLI and the workflow you want to run. For sensitive reports, use the [security policy](SECURITY.md) instead.

## Local setup

From a Linux checkout with Python 3.11 or newer:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
```

Tests use temporary directories and CLI fixtures, not subscriptions or API keys. The process lifecycle tests require Linux `/proc` and pidfd support. The fallback for systems without pidfds can stop a live direct child but does not offer equivalent descendant cleanup.

## Making a change

Keep changes specific to one adapter in `src/cli_agents_mcp/<cli>/`. For example, the [Codex adapter](src/cli_agents_mcp/codex/) separates three concerns:

- `server.py` exposes MCP tools and their argument schemas.
- `manager.py` constructs CLI commands and manages jobs, permissions and recovery.
- `events.py` turns native events into progress and results.

Shared process and persistence helpers live in [runtime.py](src/cli_agents_mcp/runtime.py). Preserve each CLI's native options rather than adding a common flag with different meanings across adapters.

For a new adapter, start with an issue describing the CLI's non-interactive mode, event format and session support. Add its entry point to [pyproject.toml](pyproject.toml) and the [installed-wheel check](tests/smoke_wheel.py), update [CLI compatibility](docs/client-configuration.md#cli-compatibility), and include sanitized event and manager fixtures.

## Before opening a pull request

1. Add a regression case for a bug or an example of the new behavior. Assert what the MCP caller receives, including error or cancellation behavior when relevant.
2. Run the affected tests. For example, for Codex:

   ```sh
   python -m pytest -q tests/test_codex_events.py tests/test_codex_manager.py
   ```

   Run `python -m pytest -q` for shared runtime changes. CI runs the suite on Linux across the Python versions in [ci.yml](.github/workflows/ci.yml).
3. Update the [client setup](docs/client-configuration.md) or [orchestration guide](docs/orchestrator-routing.md) if callers need to change how they configure or invoke a tool.
4. Describe what changed, how you checked it and any untested CLI versions. Use synthetic prompts, paths and example domains instead of real session data.

## Packaging changes

Set the version only in [cli_agents_mcp.__version__](src/cli_agents_mcp/__init__.py). Setuptools reads it when building distributions, and each server reports it during initialization. Record user-facing changes under [Unreleased](CHANGELOG.md#unreleased) until a release is published.

To test the installed servers, run the following from the checkout. The smoke test launches each wheel entry point over stdio, checks tool discovery and exercises job operations against local CLI fixtures:

```sh
(
  set -e
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  python -m pip wheel --no-deps --wheel-dir "$tmp" .
  python -m venv "$tmp/venv"
  "$tmp/venv/bin/python" -m pip install "$tmp"/*.whl
  "$tmp/venv/bin/python" -I tests/smoke_wheel.py
)
```
