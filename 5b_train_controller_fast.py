"""Step 5 (FAST version, Gazebo maze only): train the controller with CMA-ES."""
import argparse, time
import numpy as np
import torch
import cma
from common import VAE, MDNRNN, make_env, to_tensor, DEVICE, Z_DIM, H_DIM, N_ACTIONS
from maze import MazeLogic

p = argparse.ArgumentParser()
p.add_argument("--features", choices=["z", "zh"], default="z")
p.add_argument("--generations", type=int, default=150)
p.add_argument("--popsize", type=int, default=64)
p.add_argument("--rollouts", type=int, default=8)
p.add_argument("--sigma", type=float, default=0.5)
p.add_argument("--eval_episodes", type=int, default=200)
p.add_argument("--demo_temperature", type=float, default=0.5)
args = p.parse_args()

env = make_env()
assert hasattr(env, "views"), "this script is for WM_ENV=gazebo-maze"
vae = VAE().to(DEVICE); vae.load_state_dict(torch.load("checkpoints/vae.pt", map_location=DEVICE)); vae.eval()
rnn = MDNRNN().to(DEVICE); rnn.load_state_dict(torch.load("checkpoints/mdnrnn.pt", map_location=DEVICE)); rnn.eval()

states = list(env.views.keys())
sidx = {s: i for i, s in enumerate(states)}
with torch.no_grad():
    ZC = vae.encode(to_tensor(np.stack([env.views[s] for s in states])).to(DEVICE))[0]
IN = Z_DIM if args.features == "z" else Z_DIM + H_DIM
N_PARAMS = IN * N_ACTIONS + N_ACTIONS
MAX_STEPS = env.logic.max_steps


def to_full(params):
    W = params[:IN * N_ACTIONS].reshape(N_ACTIONS, IN); b = params[IN * N_ACTIONS:]
    Wf = np.zeros((N_ACTIONS, Z_DIM + H_DIM)); Wf[:, :IN] = W
    return np.concatenate([Wf.ravel(), b])


@torch.no_grad()
def run(params_list, seeds, temperature=1.0):
    P, R = len(params_list), len(seeds); B = P * R
    W = torch.tensor(np.stack([q[:IN * N_ACTIONS].reshape(N_ACTIONS, IN) for q in params_list]),
                     dtype=torch.float32, device=DEVICE).repeat_interleave(R, 0)
    b = torch.tensor(np.stack([q[IN * N_ACTIONS:] for q in params_list]),
                     dtype=torch.float32, device=DEVICE).repeat_interleave(R, 0)
    logics = [MazeLogic(MAX_STEPS) for _ in range(B)]
    idx = np.array([sidx[lg.reset(seed=int(seeds[i % R]))] for i, lg in enumerate(logics)])
    active = np.ones(B, bool); ret = np.zeros(B); succ = np.zeros(B)
    h = torch.zeros(B, H_DIM, device=DEVICE); hidden = None
    for t in range(MAX_STEPS):
        z = ZC[torch.as_tensor(idx, device=DEVICE)]
        feat = z if args.features == "z" else torch.cat([z, h], 1)
        logits = (torch.einsum("bai,bi->ba", W, feat) + b) / temperature
        a = torch.multinomial(torch.softmax(logits, 1), 1).squeeze(1)
        _, _, _, _, _, hidden = rnn(z[:, None], a[:, None], hidden)
        h = hidden[0][0]
        a_np = a.cpu().numpy()
        for i in np.flatnonzero(active):
            s, r, term, trunc = logics[i].step(int(a_np[i]))
            ret[i] += r; idx[i] = sidx[s]
            if term or trunc:
                active[i] = False; succ[i] = term
        if not active.any():
            break
    return ret.reshape(P, R).mean(1), succ.reshape(P, R).mean(1)


eval_seeds = np.arange(50_000, 50_000 + args.eval_episodes)
rnd_r, rnd_s = run([np.zeros(N_PARAMS)], eval_seeds)
print(f"features={args.features} ({N_PARAMS} params) | uniform-random policy: reward {rnd_r[0]:.3f}, success {rnd_s[0]*100:.0f}%")

es = cma.CMAEvolutionStrategy(np.zeros(N_PARAMS), args.sigma, {"popsize": args.popsize, "verbose": -9})
best = -1.0; t0 = time.time()
for g in range(args.generations):
    sols = es.ask()
    seeds = np.random.default_rng(g).integers(0, 10**6, args.rollouts)
    fit, _ = run(sols, seeds)
    es.tell(sols, (-fit).tolist())
    msg = f"gen {g+1}/{args.generations}  reward mean {fit.mean():.3f} best {fit.max():.3f}"
    if (g + 1) % 10 == 0 or g + 1 == args.generations:
        er, esucc = run([es.mean], eval_seeds, args.demo_temperature)
        msg += f"  | EVAL ({args.eval_episodes} starts, temp {args.demo_temperature}): reward {er[0]:.3f}, success {esucc[0]*100:.0f}%"
        if esucc[0] + er[0] > best:
            best = esucc[0] + er[0]
            np.save("checkpoints/controller.npy", to_full(es.mean)); msg += "  <- saved"
    print(msg + f"  [{time.time()-t0:.0f}s]", flush=True)
print("saved best controller to checkpoints/controller.npy")
