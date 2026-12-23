#!/bin/bash
# Fashion-MNIST・MLP で random と lda_greedy を比べる（30画素、20エポック、試行81〜100、10クラス→4クラス）。
cd "$(dirname "$0")/../../.."
L=c-SPSA/results/05_initial_tp_selection/initial_tp_analysis_20261216/logs
export PYTHONIOENCODING=utf-8
for n in 10 4; do
  echo "=== fashion_${n}class_mlp start $(date +%T)"
  uv run python c-SPSA/scripts/src/initial_tp_analysis/readout_classes.py . $n mlp 81-100 fashion > $L/readout_fashion_${n}class_mlp.log 2>&1
  echo "=== fashion_${n}class_mlp exit=$? $(date +%T)"
done
