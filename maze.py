"""
Grid maze used for the Gazebo version.
 - MAZE      : the map (edit this to design your own, e.g. an NSU-like floor)
 - MazeLogic : pure-Python state machine (cell + heading), identical in training and in Gazebo
 - CachedMazeEnv : gym-like env whose observations are pre-rendered camera views
 - raycast_view  : simple Python renderer, ONLY for testing without Gazebo
"""
import numpy as np

# '#' grey wall, coloured walls = landmarks:
#   'R' red, 'B' blue, 'Y' yellow, 'P' purple, 'O' orange, 'C' cyan, 'W' white, 'K' pink
# '.' free floor, 'G' goal (green block)
# 4 rooms (2 north, 2 south) around a central east-west corridor.
# Every room has its own 2 wall colours (landmarks), so the robot can tell rooms apart.
# Each room has a door onto the corridor; the green goal is at the east end of the corridor.
# Task: get OUT of whichever room you start in and reach the green goal.
#
#   room 1 (NW): red top,    yellow left      room 2 (NE): purple top, cyan right
#   room 3 (SW): blue bottom, orange left     room 4 (SE): pink bottom, white right
MAZE = [
    "#RRRRR#PPPPP###",
    "Y.....#.....C##",
    "Y.....#.....C##",
    "Y.....#.....C##",
    "###.#####.#####",
    "#............G#",
    "###.#####.#####",
    "O.....#.....W##",
    "O.....#.....W##",
    "O.....#.....W##",
    "#BBBBB#KKKKK###",
]
CELL = 1.0            # metres per cell in Gazebo
MAX_STEPS = 200       # bigger map -> longer episodes allowed
WALLS = set("#RBYPOCWK")
COLORS = {  # RGB 0..1 (used for Gazebo materials and the test renderer)
    "#": (0.55, 0.55, 0.55), "R": (0.8, 0.15, 0.15), "B": (0.15, 0.3, 0.85),
    "Y": (0.9, 0.8, 0.1), "P": (0.6, 0.2, 0.7), "G": (0.1, 0.85, 0.2),
    "O": (0.95, 0.5, 0.05), "C": (0.1, 0.8, 0.85), "W": (0.95, 0.95, 0.95),
    "K": (0.95, 0.45, 0.7),
}
assert len({len(row) for row in MAZE}) == 1, "all MAZE rows must have the same length"
# heading 0=east(+x), 1=north(+y), 2=west(-x), 3=south(-y); rows grow southwards
DR = {0: 0, 1: -1, 2: 0, 3: 1}
DC = {0: 1, 1: 0, 2: -1, 3: 0}


def free_cells():
    return [(r, c) for r, row in enumerate(MAZE) for c, ch in enumerate(row) if ch == "."]


def goal_cell():
    return next((r, c) for r, row in enumerate(MAZE) for c, ch in enumerate(row) if ch == "G")


def all_states():
    """Every (row, col, heading) the agent can be in (incl. standing on the goal)."""
    return [(r, c, h) for (r, c) in free_cells() + [goal_cell()] for h in range(4)]


def cell_to_xy(r, c):
    return c * CELL, -r * CELL


class MazeLogic:
    """Actions: 0 = turn left, 1 = turn right, 2 = forward one cell."""
    def __init__(self, max_steps=MAX_STEPS):
        self.max_steps = max_steps
        self.goal = goal_cell()
        self.free = free_cells()

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        r, c = self.free[rng.integers(len(self.free))]
        self.state = (r, c, int(rng.integers(4)))
        self.t = 0
        return self.state

    def step(self, a):
        r, c, h = self.state
        if a == 0:
            h = (h + 1) % 4
        elif a == 1:
            h = (h - 1) % 4
        else:
            nr, nc = r + DR[h], c + DC[h]
            if MAZE[nr][nc] not in WALLS:
                r, c = nr, nc
        self.state = (r, c, h)
        self.t += 1
        term = (r, c) == self.goal
        reward = 1 - 0.9 * self.t / self.max_steps if term else 0.0
        trunc = self.t >= self.max_steps and not term
        return self.state, reward, term, trunc


class _Spec:
    def __init__(self, id):
        self.id = id


class CachedMazeEnv:
    """Gym-like env: same API as the MiniGrid env used by the training scripts."""
    def __init__(self, views_path="data/views.npz", max_steps=MAX_STEPS):
        d = np.load(views_path)
        self.views = {tuple(s): img for s, img in zip(d["states"], d["images"])}
        self.logic = MazeLogic(max_steps)
        self.spec = _Spec("gazebo-maze (cached Gazebo views)")

    def reset(self, seed=None):
        return self.views[self.logic.reset(seed)], {}

    def step(self, a):
        s, r, term, trunc = self.logic.step(int(a))
        return self.views[s], r, term, trunc, {}


# ---------------- test-only renderer (no Gazebo) ----------------
def raycast_view(state, size=64, fov=np.pi / 2):
    """Very simple first-person raycaster, to test the pipeline without Gazebo."""
    r, c, h = state
    px, py = c + 0.5, r + 0.5                      # grid coords (y grows south)
    yaw = h * np.pi / 2
    img = np.zeros((size, size, 3), np.float32)
    img[: size // 2] = (0.75, 0.85, 0.95)          # sky
    img[size // 2:] = (0.35, 0.35, 0.35)           # floor
    for x in range(size):
        ang = yaw + np.arctan((1 - 2 * (x + 0.5) / size) * np.tan(fov / 2))
        dx, dy = np.cos(ang), -np.sin(ang)
        mx, my = int(px), int(py)
        ddx = abs(1 / dx) if dx else 1e9
        ddy = abs(1 / dy) if dy else 1e9
        sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
        tx = ((mx + 1 - px) if dx > 0 else (px - mx)) * ddx
        ty = ((my + 1 - py) if dy > 0 else (py - my)) * ddy
        for _ in range(40):
            if tx < ty:
                tx += ddx; mx += sx; side = 0
            else:
                ty += ddy; my += sy; side = 1
            ch = MAZE[my][mx]
            if ch in WALLS or ch == "G":
                dist = (tx - ddx if side == 0 else ty - ddy) * np.cos(ang - yaw)
                hgt = min(size, int(size / max(dist, 1e-3) * 0.7))
                col = np.array(COLORS[ch]) * (1.0 if side == 0 else 0.75)
                img[size // 2 - hgt // 2: size // 2 + hgt // 2, x] = col
                break
    return (img * 255).astype(np.uint8)
