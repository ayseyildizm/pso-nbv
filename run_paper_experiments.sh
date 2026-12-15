#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
export IK_FILTER=1 MOVE_RETRIES=1 NUM_TRIALS=5 NUM_ITERS=12
TS=$(date +%Y%m%d_%H%M%S)

bunny() { TARGET=bunny SCENARIOS="pso_simple pso_complex" "$@"; }
plant() { TARGET=tomato TOMATO_TARGET=fruit ROI_HALF=0.12 SCENARIOS="pso_plant_y180" "$@"; }

for setup in bunny plant; do
    $setup env LOGDIR="$PWD/results/${setup}_main_$TS" PLANNERS="pso random gradient" N_PARTICLES=4 GRAD_LR=0.03 ./run_batch.sh
    $setup env LOGDIR="$PWD/results/${setup}_gradlr05_$TS" PLANNERS=gradient GRAD_LR=0.5 ./run_batch.sh
    for n in 2 3 5; do
        $setup env LOGDIR="$PWD/results/${setup}_ablation_n${n}_$TS" PLANNERS=pso N_PARTICLES="$n" ./run_batch.sh
    done
done
echo "ALL EXPERIMENTS DONE $TS"
