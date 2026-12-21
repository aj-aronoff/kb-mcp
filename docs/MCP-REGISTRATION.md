# Registering the server with an MCP client

Captured so the registration can be removed and restored without
reconstructing the invocation, following the pattern already used for `aws-mcp`
in `upskilling/aws-mcp-server-config.md`.

## Claude Code, project scope

```bash
claude mcp add kb-mcp -s project -- \
  /mnt/c/users/ajaro/claude/resume/MCP-server/.venv/bin/python -m kb_mcp.server
```

Project scope keeps the registration visible in the repository and reversible:

```bash
claude mcp list              # confirm kb-mcp is present
claude mcp remove kb-mcp     # undo
```

## Why this has to be run by hand

Two reasons, both environmental rather than incidental:

1. **The sandbox will not write `.mcp.json`.** That path is on the sandbox's
   write-deny list, so an agent working in this repository cannot create the
   project-scope registration file. Running `claude mcp add` from a normal shell
   does it.
2. **MCP tools only run while sandbox mode is on**, enforced by the
   `PreToolUse` hook on `mcp__.*` in `~/.claude/settings.json`, which runs
   `~/.claude/hooks/mcp-sandbox-guard.py`. So exercising the live server through
   Claude Code needs `/sandbox` on.

## Interpreter choice

The venv is built on `/usr/bin/python3` (3.14), **not** linuxbrew's 3.15, so the
server runs inside the sandbox. The two interpreters differ in what is on
`PATH`: poppler's `pdftotext` and `pdfinfo` are linuxbrew-only and therefore
invisible to a sandboxed process, which is why `extract.py` carries a `pypdf`
fallback and records which backend actually ran.

## Checking it without a client

```bash
KB_MCP_DB=data/kb.sqlite .venv/bin/python -m kb_mcp.server   # serves on stdio
.venv/bin/python -m pytest tests/test_server.py -q           # full protocol round trip
```
