#!/bin/bash
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS2_WS="${ROS2_WS:-$REPO/ros2_ws}"

if [ ! -f "$ROS2_WS/install/setup.bash" ]; then
    echo "[ERROR] $ROS2_WS/install/setup.bash not found."
    echo "        Build the workspace first: cd $ROS2_WS && colcon build --symlink-install"
    exit 1
fi

source /opt/ros/jazzy/setup.bash
source "$ROS2_WS/install/setup.bash"
export PSO_NBV_ROOT="$REPO"
export GZ_SIM_RESOURCE_PATH="${GZ_SIM_RESOURCE_PATH:-}:$ROS2_WS/install/ur5e_d455_description/share"
# Keep gz-transport on loopback: a Wi-Fi drop otherwise kills its multicast discovery
# mid-run ("Exception sending a multicast message: Network is unreachable") and the arm
# stops moving for the rest of the session.
export GZ_IP="${GZ_IP:-127.0.0.1}"

echo "[run_gz_sim.sh] TARGET=${TARGET:-bunny} OCC=${OCC:-none}"

ros2 launch ur5e_d455_description move_group_gz_ur5e.launch.py
