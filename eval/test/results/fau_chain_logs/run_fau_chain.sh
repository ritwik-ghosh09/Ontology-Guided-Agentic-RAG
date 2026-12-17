#!/usr/bin/env bash
# v7_ext retrieval runs on FAU, one after another: oss
# (gpt-oss-120b), phi (Phi-4-mini), then deepseek.
# Each run covers all 50 items; a crashed run
# is resumed once. Logs: <model>.run.log here.
cd /home/ubuntu/Thesis/Ontology-Guided-Agentic-RAG || exit 1
LOGS=eval/test/results/fau_chain_logs
run_epoch() {  # $1 = --model key, $2 = TIER2_CALLS
  for attempt in 1 2; do
    echo "$(date -Is) start --model $1 TIER2_CALLS=$2 attempt $attempt" >> "$LOGS/chain.log"
    TIER2_CALLS=$2 .venv/bin/python eval/test/run_v7_ext_retrieval.py --model "$1" >> "$LOGS/$1.run.log" 2>&1
    rc=$?
    echo "$(date -Is) end --model $1 rc=$rc" >> "$LOGS/chain.log"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
}
run_epoch oss 2
run_epoch "${SECOND_MODEL:-phi}" 4
run_epoch deepseek 4
echo "$(date -Is) chain done" >> "$LOGS/chain.log"
