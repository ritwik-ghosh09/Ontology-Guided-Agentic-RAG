#!/usr/bin/env bash
# Run the markdownify pipeline over the other corpus categories
# (Belletristik, Wissenschaft, Zeitung), one after another.
# Each category has its own checkpoint, so the run can be
# resumed. Start it detached (see the hint at the bottom)
# so it keeps running after the terminal is closed.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PY="$PROJECT_ROOT/data-processing/markdownify_gebrauchsliteratur.py"
CORPUS="$PROJECT_ROOT/dta_corpus"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

# activate the project venv if there is one
if [[ -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/.venv/bin/activate"
fi

CATEGORIES=(Belletristik Wissenschaft Zeitung)

echo "=== markdownify run started: $(date -Is) ==="
for cat in "${CATEGORIES[@]}"; do
    target="$CORPUS/$cat"
    echo
    echo ">>> [$(date -Is)] Processing category: $cat ($target)"
    if [[ ! -d "$target" ]]; then
        echo "!!! Skipping missing directory: $target"
        continue
    fi
    python "$PY" --dir "$target"
    status=$?
    echo "<<< [$(date -Is)] Finished $cat (exit=$status)"
done
echo
echo "=== markdownify run complete: $(date -Is) ==="
