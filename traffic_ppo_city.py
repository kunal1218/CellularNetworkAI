import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Tuple, Dict

import numpy as np
import pygame
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# =============================
# Config
# =============================
SEED = 7
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FPS = 60

GRID_W = 4
GRID_H = 4

CELL_SPACING = 140
MARGIN = 80
ROAD_WIDTH = 26

PANE_W = MARGIN * 2 + (GRID_W - 1) * CELL_SPACING + 1
PANE_H = MARGIN * 2 + (GRID_H - 1) * CELL_SPACING + 1
DIVIDER_W = 10

SCREEN_W = PANE_W * 2 + DIVIDER_W
SCREEN_H = PANE_H

CAR_RADIUS = 4
CAR_SPEED = 60.0  # pixels/sec

SPAWN_PROB_PER_SEC = 0.35
DT = 1.0 / 15.0

# Actions:
# 0 = KEEP current phase
# 1 = SWITCH phase (if min green satisfied)
N_ACTIONS = 2
MIN_GREEN = 2.0  # seconds (critical)

# PPO tuning
GAMMA = 0.99
LAMBDA = 0.95
PPO_CLIP = 0.2
ENTROPY_COEF = 0.005
VALUE_COEF = 0.5
LR = 2.5e-4

ROLLOUT_STEPS = 256
TRAIN_UPDATES_PER_ROLLOUT = 5

# Reward weights (absolute congestion)
W_LOCAL_QUEUE = 1.0
W_NEIGH_QUEUE = 0.35
W_SPILLBACK = 2.0
W_GLOBAL_QUEUE = 0.05

# Reward scaling/clipping (stabilize critic)
REWARD_SCALE = 0.02
REWARD_CLIP = 5.0

# =============================
# Automation
# =============================
AUTO_EVAL = True
EVAL_SEED = 123
EVAL_SECONDS = 60.0
EVAL_EVERY_ROLLOUTS = 3          # auto-eval every N rollouts
WIN_STREAK_REQUIRED = 5          # stop once PPO wins K evals in a row

SAVE_DIR = Path("checkpoints")
SAVE_DIR.mkdir(exist_ok=True)
BEST_CKPT = SAVE_DIR / "best_ppo.pt"
BEST_LOG = SAVE_DIR / "best_eval.txt"
LATEST_CKPT = SAVE_DIR / "latest_ppo.pt"


# =============================
# Geometry helpers
# =============================
def intersection_pos(ix: int, iy: int) -> Tuple[int, int]:
    x = MARGIN + ix * CELL_SPACING
    y = MARGIN + iy * CELL_SPACING
    return x, y


def clamp(x, a, b):
    return max(a, min(b, x))


# =============================
# Traffic world
# =============================
@dataclass
class Car:
    x: float
    y: float
    vx: float
    vy: float
    lane: str  # "N","S","E","W"
    alive: bool = True
    wait_time: float = 0.0
    stopped: bool = False


class CityEnv:
    def __init__(self, grid_w: int, grid_h: int):
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.n_agents = grid_w * grid_h
        self.neighbors = self._build_neighbors()
        self.reset()

    def _build_neighbors(self) -> List[List[int]]:
        nbrs = [[] for _ in range(self.grid_w * self.grid_h)]

        def idx(x, y): return y * self.grid_w + x

        for y in range(self.grid_h):
            for x in range(self.grid_w):
                i = idx(x, y)
                if x > 0:
                    nbrs[i].append(idx(x - 1, y))
                if x < self.grid_w - 1:
                    nbrs[i].append(idx(x + 1, y))
                if y > 0:
                    nbrs[i].append(idx(x, y - 1))
                if y < self.grid_h - 1:
                    nbrs[i].append(idx(x, y + 1))
        return nbrs

    def reset(self):
        self.t = 0.0
        self.cars: List[Car] = []
        self.phase = np.zeros((self.n_agents,), dtype=np.int64)  # 0 initially (NS green)
        self.green_timer = np.zeros((self.n_agents,), dtype=np.float32)

        self.local_queue = np.zeros((self.n_agents,), dtype=np.float32)
        self.spillback = np.zeros((self.n_agents,), dtype=np.float32)
        return self._get_obs()

    def add_car(self, car: Car):
        self.cars.append(car)

    def _agent_index_near(self, x: float, y: float) -> int:
        gx = int(round((x - MARGIN) / CELL_SPACING))
        gy = int(round((y - MARGIN) / CELL_SPACING))
        gx = clamp(gx, 0, self.grid_w - 1)
        gy = clamp(gy, 0, self.grid_h - 1)
        return gy * self.grid_w + gx

    def _is_red_for_car(self, agent_id: int, car: Car) -> bool:
        ph = self.phase[agent_id]
        if ph == 0:  # NS green
            return car.lane in ("E", "W")
        else:        # EW green
            return car.lane in ("N", "S")

    def _intersection_stop_line(self, agent_id: int, car: Car) -> Tuple[float, float]:
        ix = agent_id % self.grid_w
        iy = agent_id // self.grid_w
        cx, cy = intersection_pos(ix, iy)
        offset = 14.0
        if car.lane == "E":
            return cx - offset, cy
        if car.lane == "W":
            return cx + offset, cy
        if car.lane == "S":
            return cx, cy - offset
        return cx, cy + offset  # "N"

    def _distance_to_stop_line(self, car: Car, stopx: float, stopy: float) -> float:
        if abs(car.vx) > 0:
            return (stopx - car.x) if car.vx > 0 else (car.x - stopx)
        else:
            return (stopy - car.y) if car.vy > 0 else (car.y - stopy)

    def step(self, actions: np.ndarray, dt: float):
        """
        actions: (N,) values:
          0 = KEEP phase
          1 = SWITCH phase (only if green_timer >= MIN_GREEN)
        """
        self.t += dt

        # apply switch requests with min green
        self.green_timer += dt
        for i in range(self.n_agents):
            if int(actions[i]) == 1 and self.green_timer[i] >= MIN_GREEN:
                self.phase[i] = 1 - self.phase[i]
                self.green_timer[i] = 0.0

        self.local_queue[:] = 0.0
        self.spillback[:] = 0.0

        lane_buckets: Dict[Tuple[str, int], List[int]] = {}

        def lane_key(car: Car) -> Tuple[str, int]:
            if car.lane in ("E", "W"):
                row = int(round((car.y - MARGIN) / CELL_SPACING))
                return ("H", clamp(row, 0, self.grid_h - 1))
            else:
                col = int(round((car.x - MARGIN) / CELL_SPACING))
                return ("V", clamp(col, 0, self.grid_w - 1))

        for i, car in enumerate(self.cars):
            if not car.alive:
                continue
            lane_buckets.setdefault(lane_key(car), []).append(i)

        min_gap = 2.2 * CAR_RADIUS

        for _, idxs in lane_buckets.items():
            vx_sum = sum(self.cars[i].vx for i in idxs)
            vy_sum = sum(self.cars[i].vy for i in idxs)

            if abs(vx_sum) > abs(vy_sum):
                forward = (vx_sum > 0)
                idxs_sorted = sorted(idxs, key=lambda i: self.cars[i].x, reverse=forward)
            else:
                forward = (vy_sum > 0)
                idxs_sorted = sorted(idxs, key=lambda i: self.cars[i].y, reverse=forward)

            leader_pos = None
            for i in idxs_sorted:
                car = self.cars[i]
                if not car.alive:
                    continue

                agent_id = self._agent_index_near(car.x, car.y)
                stopx, stopy = self._intersection_stop_line(agent_id, car)
                dist = self._distance_to_stop_line(car, stopx, stopy)
                stopping_for_light = (0 <= dist <= 18.0) and self._is_red_for_car(agent_id, car)

                stopping_for_car = False
                if leader_pos is not None:
                    if abs(car.vx) > 0:
                        gap = abs(leader_pos[0] - car.x)
                    else:
                        gap = abs(leader_pos[1] - car.y)
                    if gap < min_gap:
                        stopping_for_car = True

                if stopping_for_light or stopping_for_car:
                    car.stopped = True
                    car.wait_time += dt
                    self.local_queue[agent_id] += 1.0

                    ix = agent_id % self.grid_w
                    iy = agent_id // self.grid_w
                    cx, cy = intersection_pos(ix, iy)
                    if abs(car.x - cx) < 10 and abs(car.y - cy) < 10:
                        self.spillback[agent_id] += 1.0
                else:
                    car.stopped = False
                    car.x += car.vx * dt
                    car.y += car.vy * dt

                leader_pos = (car.x, car.y)

        # remove cars that exit the pane bounds
        for car in self.cars:
            if not car.alive:
                continue
            if (car.x < -2 * MARGIN or car.x > PANE_W + 2 * MARGIN or
                    car.y < -2 * MARGIN or car.y > PANE_H + 2 * MARGIN):
                car.alive = False
        self.cars = [c for c in self.cars if c.alive]

        obs = self._get_obs()
        info = {
            "local_queue": self.local_queue.copy(),
            "spillback": self.spillback.copy(),
            "n_cars": np.array([len(self.cars)], dtype=np.int32),
        }
        return obs, info

    def _get_obs(self) -> np.ndarray:
        neigh_q = np.zeros((self.n_agents,), dtype=np.float32)
        for i in range(self.n_agents):
            if self.neighbors[i]:
                neigh_q[i] = float(sum(self.local_queue[j] for j in self.neighbors[i]))

        q_norm = self.local_queue / 20.0
        nq_norm = neigh_q / 40.0
        sp_norm = self.spillback / 10.0
        ph = self.phase.astype(np.float32)

        obs = np.stack([q_norm, sp_norm, nq_norm, ph], axis=1).astype(np.float32)  # (N,4)
        return obs


# =============================
# Shared spawner (identical arrivals if rng shared)
# =============================
def sample_spawns(dt: float, rng: random.Random) -> List[Car]:
    p = 1.0 - math.exp(-SPAWN_PROB_PER_SEC * dt)
    new_cars: List[Car] = []

    for y in range(GRID_H):
        x_left, cy = intersection_pos(0, y)
        x_right, _ = intersection_pos(GRID_W - 1, y)
        if rng.random() < p:
            new_cars.append(Car(x=float(x_left - MARGIN), y=float(cy), vx=CAR_SPEED, vy=0.0, lane="E"))
        if rng.random() < p:
            new_cars.append(Car(x=float(x_right + MARGIN), y=float(cy), vx=-CAR_SPEED, vy=0.0, lane="W"))

    for x in range(GRID_W):
        cx, y_top = intersection_pos(x, 0)
        _, y_bot = intersection_pos(x, GRID_H - 1)
        if rng.random() < p:
            new_cars.append(Car(x=float(cx), y=float(y_top - MARGIN), vx=0.0, vy=CAR_SPEED, lane="S"))
        if rng.random() < p:
            new_cars.append(Car(x=float(cx), y=float(y_bot + MARGIN), vx=0.0, vy=-CAR_SPEED, lane="N"))

    return new_cars


# =============================
# Reward + Advantage
# =============================
def sum_neighbor_metric(metric: np.ndarray, neighbors: List[List[int]]) -> np.ndarray:
    T, N = metric.shape
    out = np.zeros_like(metric, dtype=np.float32)
    for i in range(N):
        nbrs = neighbors[i]
        if nbrs:
            out[:, i] = metric[:, nbrs].sum(axis=1)
    return out


def compute_rewards_absolute(local_queue_trace: np.ndarray, spill_trace: np.ndarray,
                            neighbors: List[List[int]]) -> np.ndarray:
    """
    Stable reward at each step (not deltas), then SCALE + CLIP.
    local_queue_trace: (T+1, N) -> use first T rows
    returns: (T, N)
    """
    local_q = local_queue_trace[:-1]
    spill = spill_trace[:-1]
    neigh_q = sum_neighbor_metric(local_q, neighbors)
    global_q = local_q.sum(axis=1)[:, None]

    rewards = -(W_LOCAL_QUEUE * local_q +
                W_NEIGH_QUEUE * neigh_q +
                W_SPILLBACK * spill +
                W_GLOBAL_QUEUE * global_q).astype(np.float32)

    rewards *= REWARD_SCALE
    rewards = np.clip(rewards, -REWARD_CLIP, REWARD_CLIP).astype(np.float32)
    return rewards


def gae_advantages(
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        gamma: float = GAMMA,
        lam: float = LAMBDA,
        normalize: bool = True
):
    T, N = rewards.shape
    adv = np.zeros((T, N), dtype=np.float32)

    for t in reversed(range(T)):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * not_done - values[t]
        adv[t] = delta + gamma * lam * not_done * (adv[t + 1] if t + 1 < T else 0.0)

    returns = adv + values[:-1]

    if normalize:
        m = adv.mean()
        s = adv.std() + 1e-8
        adv = (adv - m) / s

    return adv, returns


# =============================
# Shared Policy
# =============================
class SharedActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, n_agents: int,
                 id_embed_dim: int = 8, hidden: int = 128):
        super().__init__()
        self.id_emb = nn.Embedding(n_agents, id_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(obs_dim + id_embed_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor, agent_ids: torch.Tensor):
        x = torch.cat([obs, self.id_emb(agent_ids)], dim=1)
        h = self.net(x)
        logits = self.pi(h)
        value = self.v(h).squeeze(-1)
        return logits, value


# =============================
# PPO update
# =============================
def ppo_update(model, optimizer, batch, clip_eps=PPO_CLIP):
    obs = batch["obs"]
    agent_ids = batch["agent_ids"]
    actions = batch["actions"]
    old_logp = batch["logp"]
    adv = batch["adv"]
    ret = batch["ret"]
    agent_index_for_stats = batch["agent_index_for_stats"]

    logits, val = model(obs, agent_ids)
    dist = torch.distributions.Categorical(logits=logits)

    logp = dist.log_prob(actions)
    entropy = dist.entropy()

    ratio = torch.exp(logp - old_logp)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    policy_loss = -(torch.min(ratio * adv, clipped * adv)).mean()
    value_loss = F.smooth_l1_loss(val, ret)  # Huber
    entropy_loss = -entropy.mean()

    loss = policy_loss + VALUE_COEF * value_loss + ENTROPY_COEF * entropy_loss

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    # per-agent proxies for display
    with torch.no_grad():
        B = adv.shape[0]
        n_agents = int(agent_index_for_stats.max().item()) + 1
        per_agent_adv_abs = torch.zeros(n_agents, device=adv.device)
        per_agent_count = torch.zeros(n_agents, device=adv.device) + 1e-6

        contrib = -torch.min(ratio * adv, clipped * adv)
        per_agent_polmag = torch.zeros(n_agents, device=adv.device)

        for i in range(B):
            a = int(agent_index_for_stats[i].item())
            per_agent_adv_abs[a] += adv[i].abs()
            per_agent_polmag[a] += contrib[i].abs()
            per_agent_count[a] += 1.0

        per_agent_adv_abs = (per_agent_adv_abs / per_agent_count).cpu().numpy()
        per_agent_polmag = (per_agent_polmag / per_agent_count).cpu().numpy()

    return {
        "loss": float(loss.item()),
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
        "entropy": float(entropy.mean().item()),
        "per_agent_adv_abs": per_agent_adv_abs,
        "per_agent_policy_mag": per_agent_polmag,
    }


# =============================
# Baseline controller (switch requests)
# =============================
class BaselineController:
    """
    Produces SWITCH requests; env enforces MIN_GREEN.
    Uses its own RNG so behavior can be reproducible.
    """

    def __init__(self, n_agents: int, grid_w: int, grid_h: int, seed: int = 0):
        self.n_agents = n_agents
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.timer = np.zeros((n_agents,), dtype=np.float32)
        self.min_green = MIN_GREEN
        self.max_green = 7.0
        self.queue_switch_threshold = 4.0
        self.rng = random.Random(seed)

    def act(self, env: CityEnv, dt: float) -> np.ndarray:
        self.timer += dt
        t = env.t
        base_cycle = 10.0
        actions = np.zeros((self.n_agents,), dtype=np.int64)  # 0 keep, 1 switch

        for i in range(self.n_agents):
            local_q = env.local_queue[i]
            neigh_q = sum(env.local_queue[j] for j in env.neighbors[i]) if env.neighbors[i] else 0.0
            pressure = local_q + 0.3 * neigh_q

            if self.timer[i] >= self.min_green:
                if pressure >= self.queue_switch_threshold:
                    actions[i] = 1
                    self.timer[i] = 0.0
                elif self.timer[i] >= self.max_green:
                    actions[i] = 1
                    self.timer[i] = 0.0
                else:
                    x = i % self.grid_w
                    y = i // self.grid_w
                    offset = (y * 0.7 + x * 0.3)
                    wave = math.sin(2 * math.pi * (t + offset) / base_cycle)
                    preferred_phase = 1 if wave > 0 else 0
                    if preferred_phase != env.phase[i] and self.rng.random() < 0.05:
                        actions[i] = 1
                        self.timer[i] = 0.0

        return actions


# =============================
# Visualization helpers
# =============================
def coordination_score(env: CityEnv) -> float:
    score = 0.0
    for y in range(env.grid_h):
        row = [env.phase[y * env.grid_w + x] for x in range(env.grid_w)]
        frac_ew = sum(1 for p in row if p == 1) / env.grid_w
        score += max(frac_ew - 0.5, 0.0)
    for x in range(env.grid_w):
        col = [env.phase[y * env.grid_w + x] for y in range(env.grid_h)]
        frac_ns = sum(1 for p in col if p == 0) / env.grid_h
        score += max(frac_ns - 0.5, 0.0)
    return float(score)


def draw_env_pane(screen, env: CityEnv, pane_x: int, title: str,
                  font_small, font_big, per_agent_text: List[str], header_text: str):
    screen.fill((15, 16, 20), rect=pygame.Rect(pane_x, 0, PANE_W, PANE_H))

    road_color = (40, 40, 48)
    # horizontal roads
    for y in range(env.grid_h):
        x0, cy = intersection_pos(0, y)
        x1, _ = intersection_pos(env.grid_w - 1, y)
        rect = pygame.Rect(pane_x + (x0 - MARGIN), cy - ROAD_WIDTH // 2, (x1 - x0) + 2 * MARGIN, ROAD_WIDTH)
        pygame.draw.rect(screen, road_color, rect)

    # vertical roads
    for x in range(env.grid_w):
        cx, y0 = intersection_pos(x, 0)
        _, y1 = intersection_pos(x, env.grid_h - 1)
        rect = pygame.Rect(pane_x + (cx - ROAD_WIDTH // 2), y0 - MARGIN, ROAD_WIDTH, (y1 - y0) + 2 * MARGIN)
        pygame.draw.rect(screen, road_color, rect)

    # "green wave" overlay
    overlay = pygame.Surface((PANE_W, PANE_H), pygame.SRCALPHA)
    for y in range(env.grid_h):
        row = [env.phase[y * env.grid_w + x] for x in range(env.grid_w)]
        frac_ew = sum(1 for p in row if p == 1) / env.grid_w
        if frac_ew >= 0.75:
            x0, cy = intersection_pos(0, y)
            x1, _ = intersection_pos(env.grid_w - 1, y)
            pygame.draw.rect(
                overlay, (80, 220, 140, 35),
                pygame.Rect((x0 - MARGIN), cy - ROAD_WIDTH // 2, (x1 - x0) + 2 * MARGIN, ROAD_WIDTH)
            )

    for x in range(env.grid_w):
        col = [env.phase[y * env.grid_w + x] for y in range(env.grid_h)]
        frac_ns = sum(1 for p in col if p == 0) / env.grid_h
        if frac_ns >= 0.75:
            cx, y0 = intersection_pos(x, 0)
            _, y1 = intersection_pos(x, env.grid_h - 1)
            pygame.draw.rect(
                overlay, (80, 220, 140, 35),
                pygame.Rect((cx - ROAD_WIDTH // 2), y0 - MARGIN, ROAD_WIDTH, (y1 - y0) + 2 * MARGIN)
            )
    screen.blit(overlay, (pane_x, 0))

    # intersections and lights
    for y in range(env.grid_h):
        for x in range(env.grid_w):
            idx = y * env.grid_w + x
            cx, cy = intersection_pos(x, y)

            pygame.draw.circle(screen, (75, 78, 92), (pane_x + cx, cy), 10)

            ph = env.phase[idx]
            ns = (60, 220, 120) if ph == 0 else (240, 70, 70)
            ew = (60, 220, 120) if ph == 1 else (240, 70, 70)
            pygame.draw.circle(screen, ns, (pane_x + cx, cy - 18), 6)
            pygame.draw.circle(screen, ew, (pane_x + cx + 18, cy), 6)

            if per_agent_text:
                txt = font_small.render(per_agent_text[idx], True, (220, 220, 230))
                screen.blit(txt, (pane_x + cx + 14, cy + 8))

    # cars
    for car in env.cars:
        color = (235, 235, 240) if not car.stopped else (235, 200, 120)
        pygame.draw.circle(screen, color, (int(pane_x + car.x), int(car.y)), CAR_RADIUS)

    # headers
    title_txt = font_big.render(title, True, (240, 240, 250))
    screen.blit(title_txt, (pane_x + 12, 10))
    if header_text:
        txt = font_small.render(header_text, True, (220, 220, 230))
        screen.blit(txt, (pane_x + 12, 34))


# =============================
# Checkpoint helpers
# =============================
def save_checkpoint(path: Path, model: nn.Module, optimizer: optim.Optimizer, meta: dict):
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "meta": meta,
    }
    torch.save(payload, str(path))


def load_checkpoint(path: Path, model: nn.Module, optimizer: optim.Optimizer = None) -> dict:
    payload = torch.load(str(path), map_location=DEVICE)
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload.get("meta", {})


# =============================
# Deterministic eval (fixed spawns)
# =============================
@torch.no_grad()
def evaluate_fixed(env_base: CityEnv, env_rl: CityEnv, model: SharedActorCritic,
                   eval_seed: int = EVAL_SEED, seconds: float = EVAL_SECONDS,
                   *, on_step: Callable[[int, int], None] | None = None) -> dict:
    was_training = model.training
    model.eval()
    try:
        env_base.reset()
        env_rl.reset()

        # IMPORTANT: fresh baseline so eval doesn't mutate training baseline timers
        baseline_eval = BaselineController(env_base.n_agents, env_base.grid_w, env_base.grid_h, seed=99999)

        rng = random.Random(eval_seed)
        steps = int(seconds / DT)
        n_agents = env_rl.n_agents
        agent_ids = torch.arange(n_agents, device=DEVICE, dtype=torch.long)
        arrivals = 0

        base_totalQ_sum = 0.0
        rl_totalQ_sum = 0.0
        base_stopped_sum = 0.0
        rl_stopped_sum = 0.0

        for step in range(1, steps + 1):
            spawns = sample_spawns(DT, rng)
            arrivals += len(spawns)
            for c in spawns:
                env_base.add_car(Car(**c.__dict__))
                env_rl.add_car(Car(**c.__dict__))

            base_actions = baseline_eval.act(env_base, DT)
            env_base.step(base_actions, DT)

            obs = env_rl._get_obs()
            obs_t = torch.as_tensor(obs, device=DEVICE, dtype=torch.float32)
            logits, _ = model(obs_t, agent_ids)
            actions = torch.argmax(logits, dim=1).cpu().numpy()
            env_rl.step(actions, DT)

            base_totalQ_sum += float(env_base.local_queue.sum())
            rl_totalQ_sum += float(env_rl.local_queue.sum())
            base_stopped_sum += sum(1 for car in env_base.cars if car.stopped)
            rl_stopped_sum += sum(1 for car in env_rl.cars if car.stopped)
            if on_step is not None:
                on_step(step, arrivals)

        return {
            "baseline_avg_totalQ": base_totalQ_sum / steps,
            "ppo_avg_totalQ": rl_totalQ_sum / steps,
            "baseline_avg_stopped": base_stopped_sum / steps,
            "ppo_avg_stopped": rl_stopped_sum / steps,
            "eval_seed": eval_seed,
            "seconds": seconds,
        }
    finally:
        if was_training:
            model.train()


# =============================
# Main
# =============================
def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Baseline vs PPO - Traffic Grid (Side-by-side)")
    clock = pygame.time.Clock()
    font_small = pygame.font.SysFont("menlo", 14)
    font_big = pygame.font.SysFont("menlo", 18)

    rng_live = random.Random(999)  # deterministic-ish spawns (shared by both panes)

    env_base = CityEnv(GRID_W, GRID_H)
    env_rl = CityEnv(GRID_W, GRID_H)

    baseline = BaselineController(env_base.n_agents, GRID_W, GRID_H, seed=4242)

    obs_dim = 4
    n_agents = env_rl.n_agents
    model = SharedActorCritic(obs_dim, N_ACTIONS, n_agents).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # UI text buffers
    per_agent_lines_rl = [""] * n_agents
    per_agent_lines_base = [""] * n_agents
    header_base = ""
    header_rl = ""

    # PPO helpers (no terminal states in this continuous sim)
    done_zero = np.zeros((ROLLOUT_STEPS, n_agents), dtype=np.float32)

    # automation state
    last_eval_result = None
    best_ppo_q = float("inf")
    win_streak = 0
    rollout_count = 0

    # modes
    view_mode = False  # if True: no training, PPO runs greedy (for watching)
    loaded_best = False

    # pre-load best if you want (optional)
    if BEST_CKPT.exists():
        try:
            _ = load_checkpoint(BEST_CKPT, model, optimizer=None)
            loaded_best = True
        except Exception:
            loaded_best = False

    running = True
    sim_accum = 0.0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                # E = manual eval
                if event.key == pygame.K_e:
                    last_eval_result = evaluate_fixed(env_base, env_rl, model, eval_seed=EVAL_SEED, seconds=EVAL_SECONDS)
                    print("=== EVAL (fixed spawns) ===")
                    print(last_eval_result)

                # L = load best checkpoint
                if event.key == pygame.K_l:
                    if BEST_CKPT.exists():
                        meta = load_checkpoint(BEST_CKPT, model, optimizer=None)
                        loaded_best = True
                        print(f"Loaded BEST checkpoint from {BEST_CKPT}. meta={meta}")
                    else:
                        print(f"No best checkpoint found at {BEST_CKPT}")

                # V = toggle view mode (no training; PPO greedy)
                if event.key == pygame.K_v:
                    view_mode = not view_mode
                    print(f"VIEW MODE = {view_mode} (training {'OFF' if view_mode else 'ON'})")

                # R = reset both envs (useful for visuals)
                if event.key == pygame.K_r:
                    env_base.reset()
                    env_rl.reset()
                    baseline = BaselineController(env_base.n_agents, GRID_W, GRID_H, seed=4242)
                    rng_live = random.Random(999)
                    print("Reset envs + baseline + rng_live")

        frame_dt = clock.tick(FPS) / 1000.0
        sim_accum += frame_dt

        # fixed simulation steps
        while sim_accum >= DT:
            sim_accum -= DT

            # -------------------------
            # VIEW MODE: single-step sim (no training)
            # -------------------------
            if view_mode:
                spawns = sample_spawns(DT, rng_live)
                for c in spawns:
                    env_base.add_car(Car(**c.__dict__))
                    env_rl.add_car(Car(**c.__dict__))

                base_actions = baseline.act(env_base, DT)
                env_base.step(base_actions, DT)

                obs = env_rl._get_obs()
                obs_t = torch.as_tensor(obs, device=DEVICE, dtype=torch.float32)
                agent_ids = torch.arange(n_agents, device=DEVICE, dtype=torch.long)
                with torch.no_grad():
                    logits, _ = model(obs_t, agent_ids)
                    actions = torch.argmax(logits, dim=1).cpu().numpy()
                env_rl.step(actions, DT)

                # update overlays
                for i in range(n_agents):
                    per_agent_lines_base[i] = f"q {env_base.local_queue[i]:.0f} sp {env_base.spillback[i]:.0f}"
                    per_agent_lines_rl[i] = f"q {env_rl.local_queue[i]:.0f} sp {env_rl.spillback[i]:.0f}"

                base_city_q = float(env_base.local_queue.sum())
                base_wave = coordination_score(env_base)
                header_base = f"cars={len(env_base.cars)} totalQ={base_city_q:.0f} wave={base_wave:.2f}"

                rl_city_q = float(env_rl.local_queue.sum())
                rl_wave = coordination_score(env_rl)
                header_rl = f"[VIEW] cars={len(env_rl.cars)} totalQ={rl_city_q:.0f} wave={rl_wave:.2f} (L load best, V toggle)"

                # draw
                screen.fill((12, 12, 14))
                pygame.draw.rect(screen, (22, 22, 26), pygame.Rect(PANE_W, 0, DIVIDER_W, SCREEN_H))
                draw_env_pane(screen, env_base, 0, "BASELINE", font_small, font_big, per_agent_lines_base, header_base)
                draw_env_pane(screen, env_rl, PANE_W + DIVIDER_W, "PPO (VIEW)", font_small, font_big, per_agent_lines_rl, header_rl)
                pygame.display.flip()
                break

            # -------------------------
            # TRAIN MODE: PPO rollout + update
            # -------------------------
            obs_buf = np.zeros((ROLLOUT_STEPS + 1, n_agents, obs_dim), dtype=np.float32)
            act_buf = np.zeros((ROLLOUT_STEPS, n_agents), dtype=np.int64)
            logp_buf = np.zeros((ROLLOUT_STEPS, n_agents), dtype=np.float32)
            val_buf = np.zeros((ROLLOUT_STEPS + 1, n_agents), dtype=np.float32)

            local_q_trace = np.zeros((ROLLOUT_STEPS + 1, n_agents), dtype=np.float32)
            spill_trace = np.zeros((ROLLOUT_STEPS + 1, n_agents), dtype=np.float32)

            obs = env_rl._get_obs()
            obs_buf[0] = obs
            local_q_trace[0] = env_rl.local_queue.copy()
            spill_trace[0] = env_rl.spillback.copy()

            for t in range(ROLLOUT_STEPS):
                # identical spawns for both panes
                spawns2 = sample_spawns(DT, rng_live)
                for c in spawns2:
                    env_base.add_car(Car(**c.__dict__))
                    env_rl.add_car(Car(**c.__dict__))

                # baseline continues in background so visuals remain comparable
                base_actions = baseline.act(env_base, DT)
                env_base.step(base_actions, DT)

                # RL action sample
                obs_t = torch.as_tensor(obs, device=DEVICE, dtype=torch.float32)
                agent_ids = torch.arange(n_agents, device=DEVICE, dtype=torch.long)

                with torch.no_grad():
                    logits, vals = model(obs_t, agent_ids)
                    dist = torch.distributions.Categorical(logits=logits)
                    actions = dist.sample()
                    logp = dist.log_prob(actions)

                actions_np = actions.cpu().numpy()
                obs, info = env_rl.step(actions_np, DT)

                obs_buf[t + 1] = obs
                act_buf[t] = actions_np
                logp_buf[t] = logp.cpu().numpy()
                val_buf[t] = vals.cpu().numpy()

                local_q_trace[t + 1] = info["local_queue"]
                spill_trace[t + 1] = info["spillback"]

            # bootstrap last value
            obs_last = torch.as_tensor(obs_buf[-1], device=DEVICE, dtype=torch.float32)
            agent_ids = torch.arange(n_agents, device=DEVICE, dtype=torch.long)
            with torch.no_grad():
                _, v_last = model(obs_last, agent_ids)
            val_buf[-1] = v_last.cpu().numpy()

            rewards = compute_rewards_absolute(local_q_trace, spill_trace, env_rl.neighbors)
            adv, ret = gae_advantages(rewards=rewards, values=val_buf, dones=done_zero, normalize=True)

            # flatten
            T = ROLLOUT_STEPS
            B = T * n_agents
            flat_obs = obs_buf[:-1].reshape(B, obs_dim)
            flat_actions = act_buf.reshape(B)
            flat_logp = logp_buf.reshape(B)
            flat_adv = adv.reshape(B)
            flat_ret = ret.reshape(B)
            flat_agent_ids = np.tile(np.arange(n_agents, dtype=np.int64), T)
            flat_agent_index = flat_agent_ids.copy()

            batch = {
                "obs": torch.as_tensor(flat_obs, device=DEVICE, dtype=torch.float32),
                "actions": torch.as_tensor(flat_actions, device=DEVICE, dtype=torch.long),
                "logp": torch.as_tensor(flat_logp, device=DEVICE, dtype=torch.float32),
                "adv": torch.as_tensor(flat_adv, device=DEVICE, dtype=torch.float32),
                "ret": torch.as_tensor(flat_ret, device=DEVICE, dtype=torch.float32),
                "agent_ids": torch.as_tensor(flat_agent_ids, device=DEVICE, dtype=torch.long),
                "agent_index_for_stats": torch.as_tensor(flat_agent_index, device=DEVICE, dtype=torch.long),
            }

            stats = None
            for _ in range(TRAIN_UPDATES_PER_ROLLOUT):
                stats = ppo_update(model, optimizer, batch)

            rollout_count += 1

            # save "latest" checkpoint each rollout (so you can resume)
            save_checkpoint(
                LATEST_CKPT,
                model,
                optimizer,
                meta={"rollout": rollout_count, "time": time.time(), "note": "latest"},
            )

            # overlays
            for i in range(n_agents):
                per_agent_lines_base[i] = f"q {env_base.local_queue[i]:.0f} sp {env_base.spillback[i]:.0f}"
                if stats is not None:
                    per_agent_lines_rl[i] = f"|A| {stats['per_agent_adv_abs'][i]:.2f} pol {stats['per_agent_policy_mag'][i]:.2f}"
                else:
                    per_agent_lines_rl[i] = ""

            base_city_q = float(env_base.local_queue.sum())
            base_wave = coordination_score(env_base)
            header_base = f"cars={len(env_base.cars)} totalQ={base_city_q:.0f} wave={base_wave:.2f}"

            rl_city_q = float(env_rl.local_queue.sum())
            rl_wave = coordination_score(env_rl)
            if stats is not None:
                header_rl = (
                    f"roll={rollout_count} "
                    f"loss={stats['loss']:.3f} "
                    f"pi={stats['policy_loss']:.3f} "
                    f"v={stats['value_loss']:.3f} "
                    f"ent={stats['entropy']:.3f} "
                    f"cars={len(env_rl.cars)} totalQ={rl_city_q:.0f} wave={rl_wave:.2f}"
                )
            else:
                header_rl = f"roll={rollout_count} cars={len(env_rl.cars)} totalQ={rl_city_q:.0f} wave={rl_wave:.2f}"

            # auto-eval / save-best / stop-on-win-streak
            if AUTO_EVAL and (rollout_count % EVAL_EVERY_ROLLOUTS == 0):
                last_eval_result = evaluate_fixed(env_base, env_rl, model, eval_seed=EVAL_SEED, seconds=EVAL_SECONDS)
                bq = float(last_eval_result["baseline_avg_totalQ"])
                pq = float(last_eval_result["ppo_avg_totalQ"])
                print("=== AUTO EVAL (fixed spawns) ===")
                print(last_eval_result)

                # checkpoint if best
                if pq < best_ppo_q:
                    best_ppo_q = pq
                    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
                    meta = {
                        "rollout": rollout_count,
                        "time": time.time(),
                        "stamp": stamp,
                        "eval": last_eval_result,
                    }
                    save_checkpoint(BEST_CKPT, model, optimizer, meta=meta)

                    BEST_LOG.write_text(
                        f"[{stamp}] NEW BEST\n"
                        f"rollout={rollout_count}\n"
                        f"baseline_avg_totalQ={bq:.4f}\n"
                        f"ppo_avg_totalQ={pq:.4f}\n"
                        f"baseline_avg_stopped={float(last_eval_result['baseline_avg_stopped']):.4f}\n"
                        f"ppo_avg_stopped={float(last_eval_result['ppo_avg_stopped']):.4f}\n"
                        f"seed={last_eval_result['eval_seed']} seconds={last_eval_result['seconds']}\n"
                        f"saved={BEST_CKPT}\n"
                    )
                    print(f"✅ NEW BEST saved to {BEST_CKPT} (ppo_avg_totalQ={pq:.3f})")

                # win streak logic
                if pq < bq:
                    win_streak += 1
                else:
                    win_streak = 0

                # show eval summary in headers
                header_base += f" | EVAL avgQ={bq:.1f} (E)"
                header_rl += f" | EVAL avgQ={pq:.1f} best={best_ppo_q:.1f} streak={win_streak}/{WIN_STREAK_REQUIRED}"

                if win_streak >= WIN_STREAK_REQUIRED:
                    print(f"🏁 PPO beat baseline for {WIN_STREAK_REQUIRED} evals in a row. Best saved to {BEST_CKPT}. Exiting.")
                    running = False

            else:
                if last_eval_result is not None:
                    header_base += f" | EVAL avgQ={float(last_eval_result['baseline_avg_totalQ']):.1f} (E)"
                    header_rl += f" | EVAL avgQ={float(last_eval_result['ppo_avg_totalQ']):.1f} best={best_ppo_q:.1f}"
                else:
                    header_base += " | (E eval)"
                    header_rl += f" | (E eval) (V view) best={best_ppo_q:.1f}"

            # draw both panes
            screen.fill((12, 12, 14))
            pygame.draw.rect(screen, (22, 22, 26), pygame.Rect(PANE_W, 0, DIVIDER_W, SCREEN_H))
            draw_env_pane(screen, env_base, 0, "BASELINE", font_small, font_big, per_agent_lines_base, header_base)
            draw_env_pane(screen, env_rl, PANE_W + DIVIDER_W, "PPO (TRAINING)", font_small, font_big, per_agent_lines_rl, header_rl)
            pygame.display.flip()

            # keep UI responsive (we did a full rollout)
            break

    pygame.quit()

if __name__ == "__main__":
    main()
