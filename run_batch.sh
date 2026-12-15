#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"

SCENARIOS="${SCENARIOS:-pso_simple pso_complex}"
PLANNERS="${PLANNERS:-pso random gradient}"
NUM_ITERS="${NUM_ITERS:-12}"
NUM_TRIALS="${NUM_TRIALS:-2}"
N_PARTICLES="${N_PARTICLES:-4}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
GRADIENT_MIN_FREE_GB="${GRADIENT_MIN_FREE_GB:-7}"
LOGDIR="${LOGDIR:-$PWD/results/batch_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOGDIR"
STATUS="$LOGDIR/batch_status.log"

say() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

kill_stack() {
    # match by pattern with a bracket trick so this script never matches itself
    local pids
    pids=$(ps aux | grep -E '[g]z sim|[m]ove_group|[a]rm_control_node|[p]arameter_bridge|[r]os2 launch|[r]obot_state_publisher|[t]est_(baseline|gradient)_node|[r]viz2' \
           | awk '{print $2}')
    [ -n "$pids" ] && kill -9 $pids 2>/dev/null
    sleep 5
}

start_stack() {  # $1=occ $2=logfile ; returns 0 when arm_control_node is ready
    OCC="$1" TARGET="${TARGET:-bunny}" ./run_gz_sim.sh > "$2" 2>&1 &
    disown
    for _ in $(seq 1 240); do
        grep -qE 'arm_control_node ready|serving move_arm_to_pose' "$2" && return 0
        grep -qE 'Caught exception|Traceback' "$2" && return 1
        sleep 5
    done
    return 1
}

free_gb() { free -g | awk '/^Mem:/{print $7}'; }

say "BATCH START scenarios=[$SCENARIOS] planners=[$PLANNERS] iters=$NUM_ITERS trials=$NUM_TRIALS particles=$N_PARTICLES ik_filter=${IK_FILTER:-0} move_retries=${MOVE_RETRIES:-0} logdir=$LOGDIR"
for occ in $SCENARIOS; do
  for planner in $PLANNERS; do
    job="${occ}_${planner}"
    ok=0
    for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
      kill_stack
      if [ "$planner" = "gradient" ] || [ "$planner" = "multistart" ]; then
        for _ in $(seq 1 60); do
          [ "$(free_gb)" -ge "$GRADIENT_MIN_FREE_GB" ] && break
          sleep 30
        done
        say "$job attempt $attempt: $(free_gb) GB available"
      fi
      if ! start_stack "$occ" "$LOGDIR/${job}_sim_a${attempt}.log"; then
        say "$job attempt $attempt: SIM FAILED to start"
        continue
      fi
      say "$job attempt $attempt: sim ready, planner started"
      PLANNER="$planner" OCC="$occ" TARGET="${TARGET:-bunny}" NUM_ITERS="$NUM_ITERS" NUM_TRIALS="$NUM_TRIALS" \
        EXPERIMENT=D RVIZ=0 N_PARTICLES="$N_PARTICLES" \
        ./run_planner.sh > "$LOGDIR/${job}_planner_a${attempt}.log" 2>&1
      rc=$?
      runline=$(grep -m1 'Run directory:' "$LOGDIR/${job}_planner_a${attempt}.log" | awk '{print $3}')
      if grep -q 'baseline complete' "$LOGDIR/${job}_planner_a${attempt}.log"; then
        say "$job DONE run=$runline"
        ok=1
        break
      fi
      reason=$(grep -m1 -oE 'Camera info not received|Killed|MemoryError|Traceback' "$LOGDIR/${job}_planner_a${attempt}.log")
      say "$job attempt $attempt: FAILED rc=$rc reason='${reason:-unknown}' run=${runline:-none}"
    done
    [ $ok -eq 1 ] || say "$job GAVE UP after $MAX_ATTEMPTS attempts"
  done
done
kill_stack
say "BATCH END"
