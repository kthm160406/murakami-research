#!/bin/bash
# E1 → E2 → E3 を順に実行する。1つ失敗しても次へ進む。
cd /c/Users/murakami/murakami-research
S=/c/Users/murakami/AppData/Local/Temp/claude/s/412267292647/scratchpad
export PYTHONIOENCODING=utf-8
P="uv run python c-SPSA/scripts/src/compare_pixel_selection.py"
run() { name=$1; shift; echo "=== $name start $(date +%T)"; $P "$@" > $S/$name.log 2>&1; echo "=== $name exit=$? $(date +%T) $(grep -m1 '\[SETUP\] 結果' $S/$name.log)"; }
run E1 --pixels 52 --methods random,fisher_top,fisher_dist,fisher_pair,fisher_mismatch --track-validation
run E2 --pixels 12,20,28,36,44,52,60 --methods random,fisher_dist --trials 1-30
run E3_d5 --pixels 52 --methods fisher_dist --min-dist 5
run E3_d15 --pixels 52 --methods fisher_dist --min-dist 15
run E3_img100 --pixels 52 --methods fisher_dist --selection-images 100
run E3_img1000 --pixels 52 --methods fisher_dist --selection-images 1000
echo "=== all done $(date +%T)"
