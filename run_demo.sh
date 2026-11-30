#!/usr/bin/env bash
# One command: open Gazebo (4-room world) + run the trained robot live.
# Usage:  ./run_demo.sh                 (3 episodes)
#         ./run_demo.sh 5               (5 episodes)
#         ./run_demo.sh 5 --seed 42     (extra args go to 6_demo_gazebo.py)
# Gazebo stays open after the demo; press Ctrl+C to close everything.
cd "$(dirname "$0")"
EPISODES=${1:-3}; shift 2>/dev/null

source /opt/ros/jazzy/setup.bash
source venv/bin/activate
export WM_ENV=gazebo-maze

# stop any old Gazebo / bridges
pkill -f start_sim.sh 2>/dev/null; pkill -f "gz sim" 2>/dev/null; pkill -f parameter_bridge 2>/dev/null
sleep 1

echo ">>> starting Gazebo..."
./start_sim.sh > sim.log 2>&1 &
SIM_PID=$!
trap 'echo ">>> closing Gazebo"; pkill -f start_sim.sh; pkill -f "gz sim"; pkill -f parameter_bridge' EXIT

for i in $(seq 1 60); do
  grep -q "bridges running" sim.log && break
  sleep 1
done
if ! grep -q "bridges running" sim.log; then
  echo "Gazebo did not start - see sim.log"; exit 1
fi
echo ">>> Gazebo ready. Robot starts in 5 s (zoom/rotate the Gazebo window to look from above)"
sleep 5

python 6_demo_gazebo.py --episodes "$EPISODES" --temperature 0.5 --delay 0.06 "$@"

echo ""
echo ">>> demo finished. Gazebo is still open - press Ctrl+C here to close it."
wait $SIM_PID
