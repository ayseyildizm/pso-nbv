#!/bin/bash
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS2_WS="${ROS2_WS:-$REPO/ros2_ws}"

if [ -z "${PYTHON:-}" ]; then
    CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
    PYTHON="$CONDA_BASE/envs/${CONDA_ENV:-pso_nbv}/bin/python"
fi
if [ ! -x "$PYTHON" ]; then
    echo "[ERROR] Python interpreter not found: $PYTHON"
    echo "        Create the environment (conda env create -f environment.yml) or set PYTHON=..."
    exit 1
fi

PLANNER="${PLANNER:-pso}"
case "$PLANNER" in
    gradient|GradientNBV|gradientnbv)
        PYTHON_SCRIPT="$REPO/src/viewpoint_planning/src/test_gradient_node.py"
        ;;
    pso|PSO|random|Random|bestofn|BestOfN|multistart|MultiStart)
        PYTHON_SCRIPT="$REPO/src/viewpoint_planning/src/test_baseline_node.py"
        PLANNER="$(echo "$PLANNER" | tr '[:upper:]' '[:lower:]')"
        export PLANNER
        ;;
    *)
        echo "[ERROR] Unknown PLANNER='$PLANNER'. Use: pso, random, gradient, bestofn, multistart"
        exit 1
        ;;
esac

# Clear any stale ROS environment so Jazzy starts clean
unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH
unset ROS_PACKAGE_PATH PYTHONPATH LD_LIBRARY_PATH

source /opt/ros/jazzy/setup.bash
if [ -f "$ROS2_WS/install/setup.bash" ]; then
    source "$ROS2_WS/install/setup.bash"
else
    echo "[ERROR] $ROS2_WS/install/setup.bash not found."
    echo "        Build the workspace first: cd $ROS2_WS && colcon build --symlink-install"
    exit 1
fi

# Save the full ROS 2 LD_LIBRARY_PATH (needed by rviz2) before narrowing it
ROS2_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"

# Python path: project source trees + ROS 2 Jazzy packages
export PYTHONPATH=\
$REPO/src/viewpoint_planning/src:\
$REPO/src/robot/abb_control/src:\
$REPO/src/common/utils/src:\
/opt/ros/jazzy/lib/python3.12/site-packages:\
$ROS2_WS/install/abb_interfaces/lib/python3.12/site-packages

export LD_LIBRARY_PATH=/opt/ros/jazzy/lib:/opt/ros/jazzy/opt/gz_transport_vendor/lib:$ROS2_WS/install/abb_interfaces/lib:$ROS2_WS/install/abb_control/lib

export PYTHONUNBUFFERED=1
export USE_SIM_TIME=true

RVIZ_CONFIG="$REPO/src/viewpoint_planning/config/viewpoint_planning.rviz"
RVIZ="${RVIZ:-1}"
RVIZ_PID=""
if [ "$RVIZ" = "1" ] && [ -f "$RVIZ_CONFIG" ]; then
    echo "[run_planner.sh] Launching RViz2..."
    LD_LIBRARY_PATH="$ROS2_LD_LIBRARY_PATH" rviz2 -d "$RVIZ_CONFIG" &
    RVIZ_PID=$!
fi

echo "[run_planner.sh] Planner: $PLANNER | Script: $(basename "$PYTHON_SCRIPT")"

cd "$REPO"
set +e
"$PYTHON" -u "$PYTHON_SCRIPT" --ros-args -p use_sim_time:=true "$@"
STATUS=$?

[ -n "$RVIZ_PID" ] && kill "$RVIZ_PID" 2>/dev/null
exit $STATUS
