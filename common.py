"""
Shared pieces: environment, VAE (V), MDN-RNN (M), Controller (C).
Ha & Schmidhuber (2018) style world model, scaled down for a 4GB GPU.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
from PIL import Image

# ---------------- config ----------------
# Wayfinding task: agent must find the green goal square.
# Start easy (Empty-8x8), then try harder maps, e.g.  WM_ENV=MiniGrid-FourRooms-v0
ENV_ID = os.environ.get("WM_ENV", "MiniGrid-Empty-8x8-v0")
IMG = 64                           # frames resized to 64x64
Z_DIM = 32                         # latent size (V)
H_DIM = 256                        # RNN hidden size (M)
N_GAUSS = 5                        # mixture components (M)
N_ACTIONS = 3                      # 0=turn left, 1=turn right, 2=forward
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env(seed=None, max_steps=None):
    if ENV_ID == "gazebo-maze":   # 3D first-person views rendered by Gazebo (see 0_render_views.py)
        from maze import CachedMazeEnv, MAX_STEPS
        return CachedMazeEnv(max_steps=max_steps or MAX_STEPS)
    env = gym.make(ENV_ID, max_steps=max_steps or 200)
    env = ImgObsWrapper(RGBImgPartialObsWrapper(env, tile_size=8))  # 56x56x3 egocentric view
    return env


def preprocess(obs):
    """56x56x3 uint8 -> 64x64x3 uint8"""
    return np.asarray(Image.fromarray(obs).resize((IMG, IMG), Image.NEAREST))


def to_tensor(frames):
    """uint8 (N,64,64,3) -> float (N,3,64,64) in [0,1]"""
    t = torch.tensor(np.asarray(frames), dtype=torch.float32) / 255.0
    return t.permute(0, 3, 1, 2)


# ---------------- V: VAE ----------------
class VAE(nn.Module):
    def __init__(self, z_dim=Z_DIM):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),    # 32x32
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),   # 16x16
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),  # 8x8
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(), # 4x4
            nn.Flatten(),
        )
        self.mu = nn.Linear(256 * 16, z_dim)
        self.logvar = nn.Linear(256 * 16, z_dim)
        self.fc = nn.Linear(z_dim, 256 * 16)
        self.dec = nn.Sequential(
            nn.Unflatten(1, (256, 4, 4)),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return self.dec(self.fc(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


# ---------------- M: MDN-RNN ----------------
class MDNRNN(nn.Module):
    """Given (z_t, a_t) predicts a Gaussian mixture over z_{t+1}, plus reward and done."""
    def __init__(self, z_dim=Z_DIM, h_dim=H_DIM, n_gauss=N_GAUSS, n_actions=N_ACTIONS):
        super().__init__()
        self.z_dim, self.n_gauss, self.n_actions = z_dim, n_gauss, n_actions
        self.lstm = nn.LSTM(z_dim + n_actions, h_dim, batch_first=True)
        self.mdn = nn.Linear(h_dim, n_gauss * (2 * z_dim + 1))
        self.reward = nn.Linear(h_dim, 1)
        self.done = nn.Linear(h_dim, 1)

    def forward(self, z, a, hidden=None):
        a1h = F.one_hot(a.long(), self.n_actions).float()
        out, hidden = self.lstm(torch.cat([z, a1h], -1), hidden)
        p = self.mdn(out)
        G, Z = self.n_gauss, self.z_dim
        logpi = F.log_softmax(p[..., :G], -1)
        mu = p[..., G:G + G * Z].reshape(*p.shape[:-1], G, Z)
        logsig = p[..., G + G * Z:].reshape(*p.shape[:-1], G, Z).clamp(-5, 2)
        return logpi, mu, logsig, self.reward(out).squeeze(-1), self.done(out).squeeze(-1), hidden


def mdn_loss(logpi, mu, logsig, target):
    target = target.unsqueeze(-2)  # (..., 1, Z)
    logp = -0.5 * (((target - mu) / logsig.exp()) ** 2) - logsig - 0.5 * np.log(2 * np.pi)
    logp = logp.sum(-1) + logpi     # (..., G)
    return -torch.logsumexp(logp, -1).mean()


def sample_mdn(logpi, mu, logsig, temperature=1.0):
    """Sample z_{t+1} from the mixture. Shapes: (B,G), (B,G,Z), (B,G,Z)."""
    pi = F.softmax(logpi / temperature, -1)
    k = torch.multinomial(pi, 1).squeeze(-1)
    idx = torch.arange(mu.shape[0])
    m, s = mu[idx, k], logsig[idx, k].exp()
    return m + s * torch.randn_like(m) * np.sqrt(temperature)


# ---------------- C: Controller ----------------
class Controller:
    """Linear stochastic policy: action ~ softmax(W [z, h] + b). Trained by CMA-ES.
    (A deterministic argmax policy gets stuck in loops in grid worlds.)"""
    in_dim = Z_DIM + H_DIM

    def __init__(self, params):
        n = self.in_dim * N_ACTIONS
        self.W = params[:n].reshape(N_ACTIONS, self.in_dim)
        self.b = params[n:]

    @classmethod
    def n_params(cls):
        return cls.in_dim * N_ACTIONS + N_ACTIONS

    def act(self, z, h, rng=np.random, temperature=1.0):
        logits = (self.W @ np.concatenate([z, h]) + self.b) / temperature
        p = np.exp(logits - logits.max()); p /= p.sum()
        return int(rng.choice(len(p), p=p))
