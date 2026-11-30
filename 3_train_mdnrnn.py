"""Step 3: encode every frame with V, then train M (MDN-RNN) to predict z_{t+1}, reward, done."""
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from common import VAE, MDNRNN, mdn_loss, to_tensor, DEVICE

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/rollouts.npz")
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seq", type=int, default=32)
args = p.parse_args()

d = np.load(args.data, allow_pickle=True)
vae = VAE().to(DEVICE); vae.load_state_dict(torch.load("checkpoints/vae.pt", map_location=DEVICE)); vae.eval()

# 1) encode all episodes to latent sequences (use mu, deterministic)
Z, A, R, D = [], [], [], []
with torch.no_grad():
    for obs, act, rew, done in zip(d["obs"], d["act"], d["rew"], d["done"]):
        mus = []
        for i in range(0, len(obs), 256):
            mus.append(vae.encode(to_tensor(obs[i:i + 256]).to(DEVICE))[0].cpu())
        Z.append(torch.cat(mus)); A.append(torch.as_tensor(act.astype(np.int64)))
        R.append(torch.as_tensor(rew.astype(np.float32))); D.append(torch.as_tensor(done.astype(np.float32)))
print("encoded", len(Z), "episodes")

# 2) cut into fixed-length chunks
chunks = []
for z, a, r, dn in zip(Z, A, R, D):
    T = len(a)
    for s in range(0, max(T - args.seq, 0) + 1, args.seq // 2):
        e = min(s + args.seq, T)
        if e - s < 4: continue
        chunks.append((z[s:e], a[s:e], r[s:e], dn[s:e], z[s + 1:e + 1]))
print("training chunks:", len(chunks))

def pad(xs):
    return torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)

rnn = MDNRNN().to(DEVICE)
opt = torch.optim.Adam(rnn.parameters(), lr=1e-3)
# goal is rare under a random policy -> up-weight positive done/reward
pos_w = torch.tensor(20.0, device=DEVICE)

for epoch in range(args.epochs):
    perm = np.random.permutation(len(chunks)); tot = 0.0; n = 0
    for i in range(0, len(chunks), args.batch):
        b = [chunks[j] for j in perm[i:i + args.batch]]
        lens = torch.tensor([len(x[1]) for x in b])
        z, a, r, dn, zn = (pad([x[k] for x in b]).to(DEVICE) for k in range(5))
        mask = (torch.arange(z.shape[1])[None] < lens[:, None]).to(DEVICE)
        logpi, mu, logsig, r_hat, d_hat, _ = rnn(z, a)
        l_z = mdn_loss(logpi[mask], mu[mask], logsig[mask], zn[mask])
        l_r = F.mse_loss(r_hat[mask], r[mask])
        l_d = F.binary_cross_entropy_with_logits(d_hat[mask], dn[mask], pos_weight=pos_w)
        loss = l_z + l_r + l_d
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(rnn.parameters(), 1.0); opt.step()
        tot += loss.item(); n += 1
    print(f"epoch {epoch+1}/{args.epochs}  loss {tot/n:.3f}  (z {l_z.item():.3f}, reward {l_r.item():.4f}, done {l_d.item():.3f})")

torch.save(rnn.state_dict(), "checkpoints/mdnrnn.pt")
print("saved checkpoints/mdnrnn.pt")
