"""Step 6 (Gazebo version): the trained agent finds the goal LIVE in Gazebo.
Every observation comes from the real Gazebo camera; the robot moves smoothly.
Saves samples/gazebo_demo.gif (robot's camera view)."""
import argparse, math, time
import numpy as np
import torch
import imageio
from common import VAE, MDNRNN, Controller, to_tensor, DEVICE, H_DIM
from maze import MazeLogic, cell_to_xy
from gz_bridge import GazeboRobot

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=3)
p.add_argument("--seed", type=int, default=7)
p.add_argument("--substeps", type=int, default=8)     # smoothness of the motion
p.add_argument("--delay", type=float, default=0.03)   # seconds per substep
p.add_argument("--temperature", type=float, default=1.0)  # <1 = more decisive policy
args = p.parse_args()

vae = VAE().to(DEVICE); vae.load_state_dict(torch.load("checkpoints/vae.pt", map_location=DEVICE)); vae.eval()
rnn = MDNRNN().to(DEVICE); rnn.load_state_dict(torch.load("checkpoints/mdnrnn.pt", map_location=DEVICE)); rnn.eval()
ctrl = Controller(np.load("checkpoints/controller.npy"))
robot, logic = GazeboRobot(), MazeLogic()
rng = np.random.default_rng(args.seed)


def pose_of(s):
    x, y = cell_to_xy(s[0], s[1])
    return x, y, s[2] * math.pi / 2


def animate(s0, s1):
    x0, y0, a0 = pose_of(s0); x1, y1, a1 = pose_of(s1)
    da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    for k in range(1, args.substeps + 1):
        t = k / args.substeps
        robot.set_pose(x0 + t * (x1 - x0), y0 + t * (y1 - y0), a0 + t * da)
        time.sleep(args.delay)


gif, results = [], []
with torch.no_grad():
    for ep in range(args.episodes):
        s = logic.reset(seed=1000 + args.seed + ep)
        robot.set_state(*s)
        hidden, h, ret = None, np.zeros(H_DIM, np.float32), 0.0
        print(f"\nepisode {ep+1}: start cell {s[:2]}, heading {s[2]}")
        while True:
            obs = robot.get_frame()                         # LIVE Gazebo camera image
            gif.append(np.kron(obs, np.ones((4, 4, 1), np.uint8)))
            z = vae.encode(to_tensor(obs[None]).to(DEVICE))[0]
            a = ctrl.act(z[0].cpu().numpy(), h, rng, args.temperature)
            _, _, _, _, _, hidden = rnn(z[:, None], torch.tensor([[a]], device=DEVICE), hidden)
            h = hidden[0][0, 0].cpu().numpy()
            s_new, r, term, trunc = logic.step(a)
            animate(s, s_new); s = s_new; ret += r
            if term or trunc:
                break
        results.append(term)
        print(f"  -> {'REACHED GOAL' if term else 'did not reach goal'} in {logic.t} steps, reward {ret:.2f}")

robot.close()
imageio.mimsave("samples/gazebo_demo.gif", gif, duration=0.15, loop=0)
print(f"\nsuccess {sum(results)}/{len(results)} | saved samples/gazebo_demo.gif")
