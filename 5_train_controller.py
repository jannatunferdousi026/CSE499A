"""Step 5: train C (linear controller) with CMA-ES.
--mode dream : train ENTIRELY inside the world model's imagination (no real env during training)
--mode real  : train in the real env, using V+M features (as in Ha & Schmidhuber's CarRacing)
Either way, the final policy is evaluated in the REAL environment."""
import argparse
import numpy as np
import torch
import cma
from common import (VAE, MDNRNN, Controller, sample_mdn, make_env, preprocess, to_tensor,
                    DEVICE, Z_DIM, H_DIM)

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["dream", "real"], default="real")
p.add_argument("--generations", type=int, default=50)
p.add_argument("--popsize", type=int, default=16)
p.add_argument("--rollouts", type=int, default=4)      # episodes per candidate
p.add_argument("--dream_steps", type=int, default=100)
p.add_argument("--temperature", type=float, default=1.0)
args = p.parse_args()

vae = VAE().to(DEVICE); vae.load_state_dict(torch.load("checkpoints/vae.pt", map_location=DEVICE)); vae.eval()
rnn = MDNRNN().to(DEVICE); rnn.load_state_dict(torch.load("checkpoints/mdnrnn.pt", map_location=DEVICE)); rnn.eval()

# starting latents for dreams = encodings of real first frames
env = make_env()
start_z = []
with torch.no_grad():
    for s in range(200):
        obs, _ = env.reset(seed=10_000 + s)
        start_z.append(vae.encode(to_tensor(preprocess(obs)[None]).to(DEVICE))[0])
start_z = torch.cat(start_z)


@torch.no_grad()
def rollout_dream(params_batch):
    """Run all candidates x rollouts in parallel inside the world model."""
    P = len(params_batch); B = P * args.rollouts
    ctrls = [Controller(p) for p in params_batch]
    W = torch.tensor(np.stack([c.W for c in ctrls]), dtype=torch.float32, device=DEVICE)  # (P,A,in)
    b = torch.tensor(np.stack([c.b for c in ctrls]), dtype=torch.float32, device=DEVICE)  # (P,A)
    W = W.repeat_interleave(args.rollouts, 0); b = b.repeat_interleave(args.rollouts, 0)
    z = start_z[torch.randint(len(start_z), (B,))]
    h = torch.zeros(B, H_DIM, device=DEVICE); hidden = None
    total = torch.zeros(B, device=DEVICE); alive = torch.ones(B, device=DEVICE)
    for t in range(args.dream_steps):
        logits = torch.einsum("bai,bi->ba", W, torch.cat([z, h], 1)) + b
        a = torch.multinomial(torch.softmax(logits, 1), 1).squeeze(1)
        logpi, mu, logsig, r_hat, d_hat, hidden = rnn(z[:, None], a[:, None], hidden)
        h = hidden[0][0]
        z = sample_mdn(logpi[:, 0], mu[:, 0], logsig[:, 0], args.temperature)
        # Expected reward: P(goal reached now) x predicted reward, weighted by the
        # probability the episode is still running. Reward only comes with "goal
        # reached", so the controller can't farm tiny per-step reward errors
        # (world-model cheating), but it still gets a smooth signal.
        p_done = torch.sigmoid(d_hat[:, 0])
        total += alive * p_done * r_hat[:, 0].clamp(min=0, max=1)
        alive = alive * (1 - p_done)
    return total.view(P, args.rollouts).mean(1).cpu().numpy()


@torch.no_grad()
def rollout_real(params, episodes, seed0):
    c = Controller(params); rets = []
    for e in range(episodes):
        obs, _ = env.reset(seed=seed0 + e); hidden = None
        h = np.zeros(H_DIM, np.float32); ret = 0.0
        while True:
            z = vae.encode(to_tensor(preprocess(obs)[None]).to(DEVICE))[0]
            a = c.act(z[0].cpu().numpy(), h)
            _, _, _, _, _, hidden = rnn(z[:, None], torch.tensor([[a]], device=DEVICE), hidden)
            h = hidden[0][0, 0].cpu().numpy()
            obs, r, term, trunc, _ = env.step(a); ret += r
            if term or trunc: break
        rets.append(ret)
    return float(np.mean(rets))


@torch.no_grad()
def random_baseline(episodes, seed0):
    rng = np.random.default_rng(0); rets = []
    for e in range(episodes):
        env.reset(seed=seed0 + e); ret = 0.0
        while True:
            _, r, term, trunc, _ = env.step(int(rng.integers(3))); ret += r
            if term or trunc: break
        rets.append(ret)
    return float(np.mean(rets))


EVAL_EPS = 20
print(f"env: {env.spec.id} | uniform-random baseline (REAL env): {random_baseline(EVAL_EPS, 50_000):.3f}")
es = cma.CMAEvolutionStrategy(np.zeros(Controller.n_params()), 0.1, {"popsize": args.popsize, "verbose": -9})
best_real = -1.0
for g in range(args.generations):
    sols = es.ask()
    if args.mode == "dream":
        fit = rollout_dream(sols)
    else:
        fit = np.array([rollout_real(s, args.rollouts, seed0=g * 100) for s in sols])
    es.tell(sols, (-fit).tolist())   # CMA-ES minimises
    msg = f"gen {g+1}/{args.generations}  {args.mode}-reward mean {fit.mean():.3f}  best {fit.max():.3f}"
    if (g + 1) % 5 == 0:   # check the current mean policy in the REAL env on unseen seeds
        real = rollout_real(es.mean, EVAL_EPS, seed0=50_000)
        msg += f"  | REAL env eval {real:.3f}"
        if real > best_real:
            best_real = real; np.save("checkpoints/controller.npy", es.mean)
    print(msg)

print(f"best REAL-env avg reward: {best_real:.3f}  (MiniGrid reward: 0 = failed, near 1 = reached goal fast)")
print("saved checkpoints/controller.npy")
