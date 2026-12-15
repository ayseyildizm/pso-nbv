<h1 align="center">PSO-NBV: Particle Swarm Optimization for Next-Best-View Planning of Occluded Targets</h1>

## Installation

### Prerequisites

[Ubuntu 24.04](https://releases.ubuntu.com/24.04/)  
[ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation.html)  
A GPU is not required

### Clone the repository

```
git clone https://github.com/ayseyildizm/pso-nbv.git
```

### ROS dependencies

```
sudo apt install ros-jazzy-moveit ros-jazzy-ros-gz ros-jazzy-ur ros-jazzy-ur-simulation-gz \
  ros-jazzy-ur-moveit-config ros-jazzy-realsense2-description
```

### Python packages

```
cd pso-nbv
conda env create -f environment.yml
```

### Compile

```
cd pso-nbv/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

## Execute

Bring up the simulation environment with the robot (UR5e robotic arm + RealSense D455 camera):
```
cd pso-nbv
OCC=pso_complex TARGET=bunny ./run_gz_sim.sh
```

Start the PSO next-best-view planner in a new terminal:
```
cd pso-nbv
OCC=pso_complex TARGET=bunny PLANNER=pso ./run_planner.sh
```

`PLANNER` can be `pso`, `gradient`, `random`, `bestofn` or `multistart`. `OCC` selects the scene: `pso_simple`, `pso_complex` or `pso_plant_y180` (with `TARGET=tomato TOMATO_TARGET=fruit`).

## Acknowledgements

The GradientNBV baseline comes from [gradientnbv](https://github.com/akshaykburusa/gradientnbv) (Burusa et al., ICRA 2024).
