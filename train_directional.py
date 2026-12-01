"""Train a direction-aware PPO controller without launching the desktop UI."""

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import traffic_ppo_city as traffic
from directional_policy import (
    DirectionalCityEnv, DirectionalPolicy, OBS_SIZE, PROFILE, SWITCH_LEGAL, actuated_actions,
)

ROOT = Path(__file__).resolve().parent
TRAIN_RANGE = (10000, 30000)
VALIDATION_SEEDS = tuple(range(42001, 42007))
EPISODE_STEPS = 900
N_ENVS = 3
ROLLOUT_STEPS = 160
BATCH_SIZE = 768
TEACHER_BIAS = .35


class TrainingStream:
    def __init__(self, seeds):
        self.seeds = seeds
        self.env = DirectionalCityEnv(traffic.GRID_W, traffic.GRID_H)
        self.reset()

    def reset(self):
        self.env.reset()
        self.spawns = random.Random(self.seeds.randrange(*TRAIN_RANGE))
        self.age = 0

    def observe(self):
        for car in traffic.sample_spawns(traffic.DT, self.spawns):
            self.env.add_car(car)
        return self.env._get_obs()

    def act(self, actions):
        self.env.step(actions, traffic.DT)
        local_q = self.env.local_queue
        neighbor_q = self.neighbors @ local_q
        reward = -.065 * (local_q + .30 * neighbor_q + self.env.spillback + .04 * local_q.sum())
        reward -= .01 * actions
        self.age += 1
        done = self.age == EPISODE_STEPS
        if done:
            self.reset()
        return reward, done

    @property
    def neighbors(self):
        if not hasattr(self, "_neighbors"):
            self._neighbors = np.zeros((self.env.n_agents, self.env.n_agents), dtype=np.float32)
            for i, neighbors in enumerate(self.env.neighbors):
                self._neighbors[i, neighbors] = 1
        return self._neighbors


def tensor(data, dtype=None):
    return torch.as_tensor(data, device=traffic.DEVICE, dtype=dtype)


def warm_start(model, optimizer, agent_ids, seeds):
    stream = TrainingStream(seeds)
    observations, teachers = [], []
    for _ in range(8):
        stream.reset()
        for _ in range(600):
            obs = stream.observe()
            actions = actuated_actions(obs, TEACHER_BIAS)
            observations.append(obs)
            teachers.append(actions)
            stream.act(actions)

    obs = tensor(np.concatenate(observations))
    actions = tensor(np.concatenate(teachers))
    ids = agent_ids.repeat(len(observations))
    eligible = torch.where(obs[:, SWITCH_LEGAL] > .5)[0]
    for _ in range(14):
        indices = eligible[torch.randperm(len(eligible), device=traffic.DEVICE)]
        for batch in indices.split(BATCH_SIZE):
            logits, _ = model(obs[batch], ids[batch])
            loss = F.cross_entropy(logits, actions[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def collect(model, streams, first_obs, agent_ids):
    count = len(agent_ids)
    obs = np.empty((ROLLOUT_STEPS + 1, count, OBS_SIZE), dtype=np.float32)
    values = np.empty((ROLLOUT_STEPS + 1, count), dtype=np.float32)
    rewards = np.empty((ROLLOUT_STEPS, count), dtype=np.float32)
    done = np.zeros_like(rewards)
    actions = np.empty((ROLLOUT_STEPS, count), dtype=np.int64)
    logp = np.empty_like(rewards)
    obs[0] = first_obs
    with torch.no_grad():
        for step in range(ROLLOUT_STEPS):
            logits, value = model(tensor(obs[step]), agent_ids)
            distribution = torch.distributions.Categorical(logits=logits)
            selected = distribution.sample()
            actions[step] = selected.cpu().numpy()
            values[step] = value.cpu().numpy()
            logp[step] = distribution.log_prob(selected).cpu().numpy()
            for index, stream in enumerate(streams):
                start = index * stream.env.n_agents
                end = start + stream.env.n_agents
                reward, terminal = stream.act(actions[step, start:end])
                rewards[step, start:end] = reward
                done[step, start:end] = terminal
                obs[step + 1, start:end] = stream.observe()
        _, value = model(tensor(obs[-1]), agent_ids)
        values[-1] = value.cpu().numpy()

    advantage, returns = traffic.gae_advantages(rewards, values, done, gamma=.995, lam=.97, normalize=False)
    flat_obs = obs[:-1].reshape(-1, OBS_SIZE)
    eligible = flat_obs[:, SWITCH_LEGAL] > .5
    advantage = advantage.flatten()
    if eligible.any():
        advantage = (advantage - advantage[eligible].mean()) / (advantage[eligible].std() + 1e-8)
    batch = (
        tensor(flat_obs), agent_ids.repeat(ROLLOUT_STEPS), tensor(actions.flatten()), tensor(logp.flatten()),
        tensor(advantage), tensor(returns.flatten()), tensor(actuated_actions(flat_obs, TEACHER_BIAS)),
    )
    return batch, obs[-1].copy()


def optimize(model, anchor, optimizer, batch):
    observations, ids, actions, old_logp, advantage, returns, expert = batch
    for _ in range(2):
        for indices in torch.randperm(len(ids), device=traffic.DEVICE).split(BATCH_SIZE):
            obs = observations[indices]
            logits, value = model(obs, ids[indices])
            allowed = obs[:, SWITCH_LEGAL] > .5
            loss = .5 * F.smooth_l1_loss(value, returns[indices])
            if allowed.any():
                active = indices[allowed]
                dist = torch.distributions.Categorical(logits=logits[allowed])
                ratio = (dist.log_prob(actions[active]) - old_logp[active]).exp()
                adv = advantage[active]
                policy = -torch.minimum(ratio * adv, ratio.clamp(.85, 1.15) * adv).mean()
                # Keep fine-tuning close to the warm start while learning from PPO returns.
                prior = F.cross_entropy(logits[allowed], expert[active])
                with torch.no_grad():
                    anchor_logits, _ = anchor(obs[allowed], ids[active])
                drift = F.kl_div(F.log_softmax(logits[allowed], dim=1),
                                 F.softmax(anchor_logits, dim=1), reduction="batchmean")
                loss = loss + policy - .005 * dist.entropy().mean() + .15 * prior + 1.25 * drift
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .7)
            optimizer.step()


def validation(model):
    results = [
        traffic.evaluate_fixed(traffic.CityEnv(traffic.GRID_W, traffic.GRID_H),
                               DirectionalCityEnv(traffic.GRID_W, traffic.GRID_H), model, seed)
        for seed in VALIDATION_SEEDS
    ]
    return tuple(float(np.mean([result[key] for result in results]))
                 for key in ("baseline_avg_totalQ", "ppo_avg_totalQ"))


def train(updates, seed, output):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train_seeds = random.Random(seed)
    n_agents = traffic.GRID_W * traffic.GRID_H
    ids = torch.arange(n_agents, device=traffic.DEVICE)
    model = DirectionalPolicy(n_agents).to(traffic.DEVICE)
    warm_start(model, torch.optim.Adam(model.parameters(), lr=.002), ids, train_seeds)
    base_mean, warm_mean = validation(model)
    print(f"Warm start validation: control={base_mean:.3f} policy={warm_mean:.3f}", flush=True)

    anchor = copy.deepcopy(model).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=.00007)
    streams = [TrainingStream(train_seeds) for _ in range(N_ENVS)]
    obs = np.concatenate([stream.observe() for stream in streams])
    agents = ids.repeat(N_ENVS)
    best = float("inf")
    for update in range(1, updates + 1):
        batch, obs = collect(model, streams, obs, agents)
        optimize(model, anchor, optimizer, batch)
        if update % 4 and update != updates:
            continue
        control, candidate = validation(model)
        print(f"PPO {update:3d}: control={control:.3f} policy={candidate:.3f}", flush=True)
        if candidate < best:
            best = candidate
            output.parent.mkdir(parents=True, exist_ok=True)
            traffic.save_checkpoint(output, model, optimizer, {
                "profile": PROFILE, "updates": update, "training_rng_seed": seed,
                "validation_seeds": list(VALIDATION_SEEDS), "validation_mean_queue": candidate,
                "warm_start_mean_queue": warm_mean,
            })
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/directional_ppo.pt")
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    train(args.updates, args.seed, args.output)
