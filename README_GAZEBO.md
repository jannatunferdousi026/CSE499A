# NSU BRO: Gazebo 3D demo (robot room theke ber hoy)

Setup: WSL2 Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic + RTX 2050.

## Ki hocche
- `maze.py`-e map: **4 ta room** (uttore 2 ta, dokkhine 2 ta), majhe ekta east-west corridor. Protita room-er nijer 2 rong-er deyal (landmark), tai robot bujhte pare kon room-e ache. Protita room-er darja corridor-e khole, corridor-er east matha-y **green goal**.
  - Room 1 (NW): lal + holud, Room 2 (NE): beguni + cyan, Room 3 (SW): nil + komla, Room 4 (SE): golapi + sada
- Robot-er samne ekta **64×64 camera** (Gazebo render kore).
- Actions: bame ghoro, dane ghoro, ek cell samne.
- Pipeline: Gazebo theke shob (cell, direction)-er camera view **ekbar** render → shei Gazebo image diye V (VAE) + M (MDN-RNN) + C (controller) train → trained robot **live Gazebo-te** chole.

Honest note (report-e likho): robot-ke `set_pose` diye move kora hoy. Gazebo ekhane 3D camera renderer, wheel/physics driving nai.

---

## SHORTCUT: ek command-e Gazebo + live demo (training age theke kora thakle)
```bash
cd ~/nsu_bro_worldmodel
./run_demo.sh            # 3 episode
./run_demo.sh 5          # 5 episode
./run_demo.sh 5 --seed 42  # onno start position
```
Gazebo nije khulbe, robot goal-e jabe, demo shesh holeo Gazebo khola thakbe. Bondho korte Ctrl+C.

---

## Terminal 1: Gazebo chalao
```bash
cd ~/nsu_bro_worldmodel
./start_sim.sh
```
3D window khulbe: room, green goal, nil robot. "Gazebo + bridges running" lekha ashle porer terminal-e jao. **Ei terminal bondho korba na.**

## Terminal 2: Python (VS Code-e `+` diye notun terminal, tarpor `wsl`)
Protibar notun terminal-e ei 4 line age dite hobe:
```bash
cd ~/nsu_bro_worldmodel
source /opt/ros/jazzy/setup.bash
source venv/bin/activate
export WM_ENV=gazebo-maze
```

### Step 0: Gazebo theke camera view render (~1 min)
```bash
python 0_render_views.py
```
Tarpor `samples/views_sheet.png` khule dekho: robot-er chokhe deyal/darja/green goal dekha jacche kina.

### Step 1–5: Train
```bash
python 1_collect.py --episodes 800
python 2_train_vae.py --epochs 8
python 3_train_mdnrnn.py --epochs 15
python 4_imagine.py --steps 30
python 5_train_controller.py --mode real --generations 80 --popsize 16 --rollouts 4
```
Shesh-e `REAL env eval` number `uniform-random baseline`-er cheye beshi hole kaj hoyeche.
(4 room-er map boro, tai age-r 1 room-er cheye beshi episode/generation lagbe. Result kharap hole `--generations` aro barao.)

**Purono test (1 room-er map, Python renderer):** random 0.085 → trained 0.813. 4 room-er map-e ekhono train kore test kora hoy nai, number alada hobe.

### Step 6: LIVE DEMO (sir-ke eta dekhabe)
Gazebo window-ta upor theke dekhar moto kore zoom/rotate koro (mouse scroll + drag), tarpor:
```bash
python 6_demo_gazebo.py --episodes 3 --temperature 0.5
```
Robot room-er random jayga theke shuru kore darja diye ber hoye green goal-e jabe. Terminal-e protita episode-er result ashbe. Robot-er chokher view `samples/gazebo_demo.gif`-e save hobe.
- Robot beshi ghuraghuri korle `--temperature 0.3` try koro.
- Aste dekhate `--delay 0.06`.

---

## Problem hole
| Error | Fix |
|---|---|
| `set_pose not found` | Terminal 1-e `./start_sim.sh` cholche kina dekho. |
| `no image on /robot_cam` | Gazebo window-er niche-bame ▶ (play) chapo. Simulation pause thakle camera image dey na. |
| `ModuleNotFoundError: rclpy` | Terminal 2-e `source /opt/ros/jazzy/setup.bash` dao nai. |
| numpy related error | `pip install "numpy<2"` |
| `Permission denied: ./start_sim.sh` | `chmod +x start_sim.sh` |
| Gazebo atke gele | `pkill -f "gz sim"` diye abar `./start_sim.sh` |

## Map bodlate
`maze.py`-te `MAZE` edit koro (`#` deyal, `R/B/Y/P` rongin deyal, `.` floor, `G` goal), tarpor Step 0 theke abar.
