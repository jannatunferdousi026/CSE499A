#!/usr/bin/env bash
# Start Gazebo (with the maze world) + the two ROS 2 <-> Gazebo bridges.
# Usage:  ./start_sim.sh          (with 3D window)
#         ./start_sim.sh server   (no window, a bit lighter)
# Stop everything with Ctrl+C.
cd "$(dirname "$0")"
source /opt/ros/lyrical/setup.bash
trap 'kill 0' EXIT

python3 make_world.py

if [ "$1" == "server" ]; then
  gz sim -s -r --headless-rendering worlds/nsu_maze.sdf &
else
  gz sim -r worlds/nsu_maze.sdf &
fi
sleep 6

ros2 run ros_gz_bridge parameter_bridge "/robot_cam@sensor_msgs/msg/Image[gz.msgs.Image" &
ros2 run ros_gz_bridge parameter_bridge "/world/nsu_maze/set_pose@ros_gz_interfaces/srv/SetEntityPose" &

echo ""
echo "=== Gazebo + bridges running. Open a NEW terminal for the Python scripts. Ctrl+C here to stop. ==="
wait
