#!/bin/bash
# 読み出し（線形 / MLP）× クラス数（10 / 4）を順に実行する（各 試行81〜100）。
cd "$(dirname "$0")/../../.."
L=c-SPSA/results/05_initial_tp_selection/initial_tp_analysis_20261216/logs
export PYTHONIOENCODING=utf-8
for spec in "10 linear" "10 mlp" "4 linear" "4 mlp"; do
  set -- $spec
  echo "=== ${1}class_$2 start $(date +%T)"
  uv run python c-SPSA/scripts/src/initial_tp_analysis/readout_classes.py . $1 $2 81-100 > $L/readout_${1}class_$2.log 2>&1
  echo "=== ${1}class_$2 exit=$? $(date +%T)"
done
