"""Step 1: collect random rollouts from the real environment."""
import argparse, os
import numpy as np
from common import make_env, preprocess, N_ACTIONS

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=1000)
p.add_argument("--max_steps", type=int, default=None)
p.add_argument("--out", default="data/rollouts.npz")
args = p.parse_args()

os.makedirs(os.path.dirname(args.out), exist_ok=True)
env = make_env(max_steps=args.max_steps)
obs_all, act_all, rew_all, done_all, ep_lens = [], [], [], [], []
rng = np.random.default_rng(0)

for ep in range(args.episodes):
    obs, _ = env.reset(seed=ep)
    frames, acts, rews, dones = [preprocess(obs)], [], [], []
    while True:
        # "sticky" random policy: forward more often, so the agent actually explores
        a = int(rng.choice(N_ACTIONS, p=[0.2, 0.2, 0.6]))
        obs, r, term, trunc, _ = env.step(a)
        frames.append(preprocess(obs)); acts.append(a); rews.append(r); dones.append(term)
        if term or trunc:
            break
    # store transitions: frame_t, action_t, reward_t, done_t, frame_{t+1}
    obs_all.append(np.stack(frames)); act_all.append(np.array(acts))
    rew_all.append(np.array(rews, np.float32)); done_all.append(np.array(dones))
    ep_lens.append(len(acts))
    if (ep + 1) % 100 == 0:
        print(f"episode {ep+1}/{args.episodes}, avg len {np.mean(ep_lens[-100:]):.0f}, "
              f"goal reached {np.mean([d.any() for d in done_all[-100:]])*100:.0f}%")

np.savez_compressed(args.out, obs=np.array(obs_all, dtype=object), act=np.array(act_all, dtype=object),
                    rew=np.array(rew_all, dtype=object), done=np.array(done_all, dtype=object))
print("saved", args.out, "| total frames:", sum(ep_lens) + len(ep_lens))
