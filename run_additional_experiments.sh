#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
export IK_FILTER=1 MOVE_RETRIES=1 NUM_ITERS=12 N_PARTICLES=4
OUT="$PWD/results/additional_$(date +%Y%m%d_%H%M%S)"

bunny() { TARGET=bunny "$@"; }
plant() { TARGET=tomato TOMATO_TARGET=fruit ROI_HALF=0.12 "$@"; }

# 1. new baselines
bunny env SCENARIOS="pso_simple pso_complex" NUM_TRIALS=5 PLANNERS=bestofn LOGDIR="$OUT/bestofn_bunny" ./run_batch.sh
plant env SCENARIOS=pso_plant_y180 NUM_TRIALS=5 PLANNERS=bestofn LOGDIR="$OUT/bestofn_plant" ./run_batch.sh
bunny env SCENARIOS="pso_simple pso_complex" NUM_TRIALS=5 PLANNERS=multistart GRAD_LR=0.5 LOGDIR="$OUT/multistart_bunny" ./run_batch.sh
plant env SCENARIOS=pso_plant_y180 NUM_TRIALS=5 PLANNERS=multistart GRAD_LR=0.5 LOGDIR="$OUT/multistart_plant" ./run_batch.sh

# 2. PSO ablation, Setup 2
for v in PSO_MEMORY=1 PSO_SELECT=gbest IK_FILTER=0 PSO_W=0.7; do
    bunny env SCENARIOS=pso_complex NUM_TRIALS=5 PLANNERS=pso "$v" LOGDIR="$OUT/ablation_$v" ./run_batch.sh
done

# 3. randomized scenes
bunny env SCENARIOS="pso_rand1 pso_rand2 pso_rand3 pso_rand4" NUM_TRIALS=3 PLANNERS="pso gradient random" \
    LOGDIR="$OUT/random_bunny" ./run_batch.sh
plant env SCENARIOS="pso_plant_y000 pso_plant_y090 pso_plant_y270" NUM_TRIALS=3 PLANNERS="pso gradient random" \
    LOGDIR="$OUT/random_plant" ./run_batch.sh
echo "ALL ADDITIONAL EXPERIMENTS DONE"
