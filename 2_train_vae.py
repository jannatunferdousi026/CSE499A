"""Step 2: train V (VAE) to compress 64x64 frames into a 32-dim latent z."""
import argparse, os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from common import VAE, to_tensor, DEVICE

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/rollouts.npz")
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--kl_weight", type=float, default=1.0)
args = p.parse_args()

d = np.load(args.data, allow_pickle=True)
frames = np.concatenate(list(d["obs"]))           # (N,64,64,3) uint8, kept in CPU RAM
print("frames:", frames.shape, "| device:", DEVICE)

vae = VAE().to(DEVICE)
opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
os.makedirs("checkpoints", exist_ok=True); os.makedirs("samples", exist_ok=True)

for epoch in range(args.epochs):
    perm = np.random.permutation(len(frames)); tot = 0.0
    for i in range(0, len(frames), args.batch):
        x = to_tensor(frames[perm[i:i + args.batch]]).to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            recon, mu, logvar = vae(x)
        recon, mu, logvar = recon.float(), mu.float(), logvar.float()
        rec_loss = F.mse_loss(recon, x, reduction="sum") / len(x)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / len(x)
        loss = rec_loss + args.kl_weight * kl
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += loss.item() * len(x)
    print(f"epoch {epoch+1}/{args.epochs}  loss {tot/len(frames):.2f}  (recon {rec_loss.item():.2f}, kl {kl.item():.2f})")

    # save a side-by-side sample: top = real, bottom = reconstruction
    with torch.no_grad():
        x = to_tensor(frames[np.random.choice(len(frames), 8)]).to(DEVICE)
        r = vae(x)[0].float()
        grid = torch.cat([torch.cat(list(x), 2), torch.cat(list(r), 2)], 1)
        Image.fromarray((grid.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(f"samples/vae_epoch{epoch+1}.png")

torch.save(vae.state_dict(), "checkpoints/vae.pt")
print("saved checkpoints/vae.pt")
