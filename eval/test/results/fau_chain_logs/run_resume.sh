#!/usr/bin/env bash
# Resume the v7_ext retrieval runs after an OOM kill.
# Usage: run_resume.sh fau | qwen | ext
# fau: oss, then phi, then deepseek (one FAU key, so one model at a time)
# qwen: qwen3.8-27b on the Groq and AcademicCloud lanes, in parallel with fau
# ext: the DeepSeek re-run on other lanes, then glm on ZenMux
# Finished items are skipped, so every start
# resumes. Start each mode in its own scope:
#   systemd-run --user --scope -p OOMPolicy=continue --unit=v7ext-<mode> bash run_resume.sh <mode>
cd /home/ubuntu/Thesis/Ontology-Guided-Agentic-RAG || exit 1
LOGS=eval/test/results/fau_chain_logs
RES=eval/test/results
export MALLOC_ARENA_MAX=2            # fewer glibc arenas, less memory
echo 500 > /proc/self/oom_score_adj  # the OOM killer takes this run first

counts() {  # $1 output label -> "captured successful expected"
  .venv/bin/python - "$RES/$1-eval_v7_ext.summary.json" <<'EOF' 2>/dev/null || echo "0 0 50"
import json, sys
s = json.load(open(sys.argv[1]))
print(s['captured'], s['successful'], s['expected'])
EOF
}

run_model() {  # $1 --model key, $2 output label, $3 TIER2_CALLS, $4 run log, $5 flag for the first attempt
  local stale=0 attempt=0 cap ok exp ok0 rc flag
  read -r cap ok exp <<< "$(counts "$2")"
  while [ "$ok" -lt "$exp" ] && [ $stale -lt 3 ]; do
    attempt=$((attempt + 1))
    flag=$([ $attempt -eq 1 ] && echo "$5")
    echo "$(date -Is) start --model $1 TIER2_CALLS=$3 $flag attempt $attempt ($ok/$exp done)" >> "$LOGS/chain.log"
    TIER2_CALLS=$3 .venv/bin/python eval/test/run_v7_ext_retrieval.py --model "$1" $flag >> "$4" 2>&1
    rc=$?
    ok0=$ok
    read -r cap ok exp <<< "$(counts "$2")"
    echo "$(date -Is) end --model $1 rc=$rc ($ok/$exp done, $cap captured)" >> "$LOGS/chain.log"
    if [ "$ok" -gt "$ok0" ]; then stale=0; else stale=$((stale + 1)); fi
    [ "$ok" -lt "$exp" ] && sleep 30
  done
  [ "$cap" -ge "$exp" ]
}

case "$1" in
  fau)
    if ! run_model oss gpt-oss-120b 2 "$LOGS/oss.run.log" --new-segment; then
      echo "$(date -Is) chain stopped: oss has not captured all items" >> "$LOGS/chain.log"
      exit 1
    fi
    run_model phi phi-4-mini-instruct 4 "$LOGS/phi.run.log"
    run_model deepseek deepseek-v4-flash-0731 4 "$LOGS/deepseek.run.log"
    echo "$(date -Is) chain done" >> "$LOGS/chain.log" ;;
  qwen)
    run_model qwen qwen3-8-27b 4 "$RES/qwen3-8-27b-eval_v7_ext.run.log"
    echo "$(date -Is) qwen done" >> "$LOGS/chain.log"
    # AVERAGE/MEDIAN rows only for a finished 50-item CSV
    echo "$(date -Is) $(.venv/bin/python eval/test/append_csv_stats.py "$RES/qwen3-8-27b-eval_v7_ext.csv" 2>&1)" >> "$LOGS/chain.log" ;;
  ext)
    run_model deepseek-ext deepseek-v4-1-flash 4 "$LOGS/deepseek-ext.run.log" --new-segment
    read -r cap ok exp <<< "$(counts deepseek-v4-1-flash)"
    echo "$(date -Is) deepseek-ext done ($ok/$exp successful)" >> "$LOGS/chain.log"
    echo "$(date -Is) $(.venv/bin/python eval/test/append_csv_stats.py "$RES/deepseek-v4-1-flash-eval_v7_ext.csv" 2>&1)" >> "$LOGS/chain.log"
    if [ "$ok" -lt "$exp" ]; then
      echo "$(date -Is) chain stopped: deepseek-ext has not finished all items; glm not started" >> "$LOGS/chain.log"
      exit 1
    fi
    run_model glm glm-4-7-flash 4 "$LOGS/glm.run.log"
    echo "$(date -Is) glm done" >> "$LOGS/chain.log"
    echo "$(date -Is) $(.venv/bin/python eval/test/append_csv_stats.py "$RES/glm-4-7-flash-eval_v7_ext.csv" 2>&1)" >> "$LOGS/chain.log" ;;
  *) echo "usage: $0 fau | qwen | ext" >&2; exit 2 ;;
esac
