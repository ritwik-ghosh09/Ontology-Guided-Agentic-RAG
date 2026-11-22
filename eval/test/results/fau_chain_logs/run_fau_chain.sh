#!/usr/bin/env bash
# v7_ext retrieval-only FAU epochs in sequence (2026-11-10):
#   oss (gpt-oss-120b, TIER2_CALLS=2) -> phi (Phi-4-mini, TIER2_CALLS=4) -> deepseek (TIER2_CALLS=4)
# Each epoch is the full 50-item dataset; a crashed epoch is resumed once
# (same fingerprint), then the chain moves on. Logs: <model>.run.log here.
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
