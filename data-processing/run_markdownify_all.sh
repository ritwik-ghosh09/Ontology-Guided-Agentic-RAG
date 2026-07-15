#!/usr/bin/env bash
#
# Run the DTA markdownify pipeline over the three remaining corpus categories
# (Belletristik, Wissenschaft, Zeitung) sequentially.
#
# The per-file expert persona is resolved automatically from each file's
# top-level category inside markdownify_gebrauchsliteratur.py, so no extra
# flags are needed here.
#
# Each category keeps its own markdownify_checkpoint.json, so the run is
# resumable: re-launching this script skips files that were already written.
#
# Launch detached + sleep-inhibited (see the printed hint at the bottom or the
# accompanying nohup command) so the job survives terminal close and does not
# get frozen by an idle system suspend.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PY="$PROJECT_ROOT/data-processing/markdownify_gebrauchsliteratur.py"
CORPUS="$PROJECT_ROOT/dta_corpus"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

# Activate the project virtualenv if present.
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
