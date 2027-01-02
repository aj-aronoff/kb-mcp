#!/usr/bin/env bash
# Claude Code Stop hook: run the suite when code changed since it last passed.
#
# A failure blocks the turn once (exit 2), so Claude sees it and can fix it. If
# the tests still fail after that, the user is told instead, so it cannot loop.
# "Once" is this script's own note, not stop_hook_active, which is also true when
# some OTHER Stop hook blocked.
# The marker holds a fingerprint of the files that last PASSED, so a failure is
# never forgotten, and a deleted or renamed file counts as a change.
#
# Tests are not a review: CLAUDE.md section 7 still applies.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 0
payload=$(cat)

# Registered for every session, because kb-mcp is often edited from a session
# started in another folder. Act only if this session is in the repo or has
# mentioned it; an unrelated one must not be blocked by someone else's edit.
field() { sed -n "s/.*\"$1\": *\"\([^\"]*\)\".*/\1/p" <<< "$payload"; }
case "$(field cwd)/" in
    "$PWD"/*) ;;
    *) grep -qsF "$PWD" "$(field transcript_path)" || exit 0 ;;
esac

# Homebrew's poppler is not on a hook's PATH; without it PDF tests are skipped.
export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"
python=.venv/bin/python
marker=.pytest_cache/last-pass
blocked=.pytest_cache/blocked-$(field session_id | tr -cd '[:alnum:]-')

# Taken before the run, so an edit made while it runs is tested next time.
fingerprint=$(find src tests tools docs/corpus pyproject.toml .gitignore -type f \
                   ! -path '*/__pycache__/*' ! -path '*.egg-info/*' \
                   -printf '%p %s %T@\n' | LC_ALL=C sort | sha256sum)
[ "$fingerprint" = "$(cat "$marker" 2>/dev/null)" ] && exit 0
if [ ! -x "$python" ]; then
    echo '{"systemMessage": "kb-mcp tests NOT run: .venv is missing"}'
    exit 0
fi

mkdir -p .pytest_cache
if output=$("$python" -m pytest -q -n 4 2>&1); then
    echo "$fingerprint" > "$marker"
    rm -f "$blocked"
    exit 0
fi

if [ -f "$blocked" ]; then
    rm -f "$blocked"
    echo '{"systemMessage": "kb-mcp tests are STILL FAILING. Run: .venv/bin/python -m pytest -q -n 4"}'
    exit 0
fi
touch "$blocked"
echo "kb-mcp tests failed after this turn's code changes:" >&2
tail -n 40 <<< "$output" >&2
exit 2
