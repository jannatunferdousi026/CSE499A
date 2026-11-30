"""Step 4: "Internal World Imagination" - start from one real frame, then let the
world model dream the future for a sequence of actions. Saves a GIF:
left = what the real environment shows, right = what the model imagines."""
import argparse
import numpy as np
import torch
import imageio
from common import VAE, MDNRNN, sample_mdn, make_env, preprocess, to_tensor, DEVICE, N_ACTIONS

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=40)
p.add_argument("--temperature", type=float, default=0.5)
p.add_argument("--seed", type=int, default=123)
args = p.parse_args()

vae = VAE().to(DEVICE); vae.load_state_dict(torch.load("checkpoints/vae.pt", map_location=DEVICE)); vae.eval()
rnn = MDNRNN().to(DEVICE); rnn.load_state_dict(torch.load("checkpoints/mdnrnn.pt", map_location=DEVICE)); rnn.eval()

env = make_env()
obs, _ = env.reset(seed=args.seed)
rng = np.random.default_rng(args.seed)
frames = []
with torch.no_grad():
    z = vae.encode(to_tensor(preprocess(obs)[None]).to(DEVICE))[0]   # (1,Z)
    hidden = None
    for t in range(args.steps):
        a = int(rng.choice(N_ACTIONS, p=[0.2, 0.2, 0.6]))
        # real world
        obs, _, term, trunc, _ = env.step(a)
        real = preprocess(obs)
        # imagined world: predict next latent from (z, a) only - never sees the real frame again
        logpi, mu, logsig, r_hat, d_hat, hidden = rnn(z[:, None], torch.tensor([[a]], device=DEVICE), hidden)
        z = sample_mdn(logpi[:, 0], mu[:, 0], logsig[:, 0], args.temperature)
        dream = (vae.decode(z)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        frame = np.concatenate([real, np.full((64, 4, 3), 255, np.uint8), dream], 1)
        frames.append(np.kron(frame, np.ones((4, 4, 1), np.uint8)))   # upscale x4 for viewing
        if term or trunc:
            break

imageio.mimsave("samples/imagination.gif", frames, duration=0.25, loop=0)
print("saved samples/imagination.gif  (left = real, right = imagined)")
