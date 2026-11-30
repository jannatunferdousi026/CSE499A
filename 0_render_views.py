"""Step 0 (Gazebo version): render the robot's camera view for every (cell, heading)
once, and save them to data/views.npz. Training then runs on these real Gazebo images.

  python 0_render_views.py            # uses Gazebo (start_sim.sh must be running)
  python 0_render_views.py --raycast  # no Gazebo: simple Python renderer, for testing only
"""
import argparse, os
import numpy as np
from maze import all_states, raycast_view

p = argparse.ArgumentParser()
p.add_argument("--raycast", action="store_true")
p.add_argument("--out", default="data/views.npz")
args = p.parse_args()

states = all_states()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
images = []
if args.raycast:
    images = [raycast_view(s) for s in states]
else:
    from gz_bridge import GazeboRobot
    robot = GazeboRobot()
    for i, s in enumerate(states):
        robot.set_state(*s)
        images.append(robot.get_frame())
        if (i + 1) % 20 == 0:
            print(f"rendered {i+1}/{len(states)}")
    robot.close()

np.savez_compressed(args.out, states=np.array(states), images=np.stack(images))
print(f"saved {len(states)} views to {args.out}  ({'raycast TEST' if args.raycast else 'Gazebo'})")

# contact sheet so you can check the images look right
from PIL import Image
os.makedirs("samples", exist_ok=True)
n = min(32, len(images))
sheet = np.concatenate([np.concatenate(images[k:k + 8], 1) for k in range(0, n - n % 8, 8)], 0)
Image.fromarray(sheet).save("samples/views_sheet.png")
print("saved samples/views_sheet.png")
