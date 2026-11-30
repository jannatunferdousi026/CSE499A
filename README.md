# NSU BRO – Wayfinding via Internal World Imagination (starter code)

> **Gazebo 3D demo er jonno `README_GAZEBO.md` dekho.** Niche MiniGrid (2D) version er guide.

Ha & Schmidhuber (2018) "World Models" (V + M + C) er chhoto version, 4GB GPU (RTX 2050) + 16GB RAM er jonno.
Task: MiniGrid map e agent ke green goal square khuje ber korte hobe (wayfinding).

```
V (VAE)      : 64x64 frame  -> z (32-dim latent)
M (MDN-RNN)  : (z_t, action) -> z_{t+1} er distribution + reward + done   <- "internal world"
C (Controller): [z, h] -> action, CMA-ES diye train
```

## Files
| File | Kaj |
|---|---|
| `common.py` | Environment, VAE, MDN-RNN, Controller, config |
| `1_collect.py` | Random policy diye real env theke data collect |
| `2_train_vae.py` | V train (sample image `samples/` e save hoy) |
| `3_train_mdnrnn.py` | M train |
| `4_imagine.py` | Imagination GIF: bame real, dane model er kolpona |
| `5_train_controller.py` | C train (`--mode real` default, `--mode dream` experimental) |

---

## Step-by-step (Windows, native – WSL lagbe na)

### Step 1: Python + project folder
1. Python **3.11** install koro (python.org theke, "Add to PATH" tick diye).
2. Ei folder ta unzip koro, terminal (PowerShell) e folder e jao:
```powershell
cd path\to\nsu_bro_worldmodel
python -m venv venv
venv\Scripts\activate
```

### Step 2: PyTorch (CUDA) install
NVIDIA driver updated rakho. Tarpor https://pytorch.org/get-started/locally/ e giye
Windows + Pip + Python + CUDA select kore je command dey seta run koro. Udaharon (version page e check kore nio):
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
```
Check:
```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
`True  NVIDIA GeForce RTX 2050` dekhale GPU ready. `False` hole driver/CUDA build check koro (CPU tei code cholbe, shudhu slow).

### Step 3: Baki package
```powershell
pip install -r requirements.txt
```

### Step 4: Data collect (~1 min)
```powershell
python 1_collect.py --episodes 1000
```

### Step 5: V (VAE) train
```powershell
python 2_train_vae.py --epochs 10
```
`samples/vae_epochN.png` khulo: upore real frame, niche reconstruction. Deyal/rasta/goal chena gele thik ache.

### Step 6: M (MDN-RNN) train
```powershell
python 3_train_mdnrnn.py --epochs 20
```
`z` loss negative hoye kome jawa normal (eta negative log-likelihood).

### Step 7: Imagination dekho
```powershell
python 4_imagine.py --steps 40
```
`samples/imagination.gif`: bame real environment, dane model shudhu prothom frame dekhe baki ta nije kolpona korche.

### Step 8: Controller train
```powershell
python 5_train_controller.py --mode real --generations 30
```
Output e `uniform-random baseline` ar `REAL env eval` compare koro.

### Step 9: Kothin map (optional)
```powershell
$env:WM_ENV="MiniGrid-FourRooms-v0"
```
tarpor Step 4 theke abar run koro (purono `data/`, `checkpoints/` delete kore).

---

## Amar test result (cloud CPU, kono GPU chhara, choto setting)
Settings: 300 episodes, VAE 3 epoch, MDN-RNN 10 epoch, Controller 20 generation, Empty-8x8.

| Policy | Avg reward, 20 unseen maps |
|---|---|
| Uniform random | 0.207 |
| World-model controller (`--mode real`) | **0.906** |

Puro pipeline CPU te ~6–7 min laglo. RTX 2050 te ami test kori nai. Model gula khub chhoto,
tai 4GB VRAM e somossa howar kotha na (estimate, verified na). OOM hole `--batch` komao.

## Honest limitations (report e likhar moto)
1. **`--mode dream` ekhono kaj kore na.** Purapuri imagination e train korle dream reward bare, kintu real env e 0.
   Karon: goal-reward sparse, ar M er "done" prediction miscalibrated, tai controller model er bhul exploit kore
   (Ha & Schmidhuber paper e eta "cheating the world model" hisebe ache). **Eta-i tomader 499 er real research problem:**
   dream-to-real gap komano (better reward/done head, temperature, DreamerV3 style RSSM, ensemble etc.).
2. **Imagination drift kore:** GIF e dekhba prothom koyek step thik, tarpor jhapsha. Long-horizon compounding error.
3. **FourRooms e ami controller test kori nai** shudhu M/V train korechi; oikhane sparse reward aro kothin.
4. Eta Ha-style baseline. DreamerV3 er moto state-of-the-art na.

## Reference
- Ha & Schmidhuber, *World Models*, 2018 – https://arxiv.org/abs/1803.10122
- ctallec/world-models (PyTorch reimplementation) – https://github.com/ctallec/world-models
- MiniGrid – https://minigrid.farama.org
