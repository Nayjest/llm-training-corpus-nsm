#!/bin/bash
# One seed's remaining steps on a rented machine, skipping what results/ already holds:
#   bash experiments/text_thinking/cloud.sh <seed> <arm>...      (arm: base, direct, think, adaptive)
set -e
seed=$1; shift
base=experiments/text_thinking/base/s$seed
res=experiments/text_thinking/results
export TEXT_THINKING_WORK=/tmp/text_thinking
[ -f $TEXT_THINKING_WORK/train.json ] || python -m experiments.text_thinking.run pool
for arm in "$@"; do
  if [ "$arm" != base ] && [ ! -f $res/train_${arm}_s$seed.json ]; then
    python -m experiments.text_thinking.run train $base --arm $arm --seed $seed
  fi
  [ -f $res/eval_${arm}_s$seed.json ] || python -m experiments.text_thinking.run eval $base --arm $arm --seed $seed
  [ -f $res/bench_${arm}_s$seed.json ] || python -m experiments.text_thinking.run bench $base --arm $arm --seed $seed
done
