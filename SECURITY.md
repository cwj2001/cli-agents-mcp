# Security policy

## Report a security issue privately

Use [GitHub's private vulnerability reporting form](https://github.com/cwj2001/cli-agents-mcp/security/advisories/new) for this repository. Please keep details out of public issues, pull requests and discussions.

If the form is unavailable, ask the maintainer to enable private reporting in a new issue **without describing the problem or posting logs**. Wait for a private channel before sharing details.

In the private report, include:

- The package version or commit, operating system, Python version, MCP client and affected CLI version.
- Which operation was requested, the expected permissions and the observed impact.
- A minimal reproduction using synthetic files and redacted tool arguments, if available.

Remove credentials, private repository content, session identifiers, personal paths and internal addresses. Do not attach raw job directories or full CLI transcripts. If a credential was exposed, revoke or rotate it with the provider before reporting.

## Running agents safely

These servers launch local processes using the server account's access and the CLI's configuration. Treat permission to start jobs as access to that environment.

- Register only the adapters you need and use trusted workspaces. Review CLI hooks, plugins and additional directories before granting access.
- For analysis, choose the [read-only options](docs/orchestrator-routing.md#execution-constraints) supported by the adapter. Tool restrictions differ by CLI; a Git worktree separates changes but is not a security boundary.
- Keep job files private. Logs, prompts, tool outputs and recorded sessions can contain source code or other sensitive data.
