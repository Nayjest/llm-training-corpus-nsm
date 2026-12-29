#!/bin/bash
# One seed's remaining steps on a rented machine, skipping what results/ already holds:
#   bash experiments/text_thinking/cloud.sh <seed> <arm>...      (arm: base, direct, think, adaptive)
# base/ (not in git) holds the S weights and a copy of bench/, which a command run does not get.
set -e
seed=$1; shift
base=experiments/text_thinking/base/s$seed
res=experiments/text_thinking/results
export TEXT_THINKING_WORK=/tmp/text_thinking
[ -d bench ] || cp -r experiments/text_thinking/base/bench bench
[ -f $TEXT_THINKING_WORK/train.json ] || python -m experiments.text_thinking.run pool
for arm in "$@"; do
  if [ "$arm" != base ] && [ ! -f $TEXT_THINKING_WORK/ckpt/${arm}_s$seed.pt ]; then
    rm -f $res/eval_${arm}_s$seed.json $res/bench_${arm}_s$seed.json   # a new model: measure it again
    python -m experiments.text_thinking.run train $base --arm $arm --seed $seed
  fi
  [ -f $res/eval_${arm}_s$seed.json ] || python -m experiments.text_thinking.run eval $base --arm $arm --seed $seed
  [ -f $res/bench_${arm}_s$seed.json ] || python -m experiments.text_thinking.run bench $base --arm $arm --seed $seed
done
