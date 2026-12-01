"""Directional observations and checkpoint loading for the traffic controllers."""

import math

import numpy as np
import torch

import traffic_ppo_city as traffic


PROFILE = "directional-v1"
OBS_SIZE = 12
# Observation columns after the four desktop observations:
# stopped pair, near arrivals pair, approaching arrivals pair, phase age, switch legal.
SWITCH_LEGAL = 11


class DirectionalCityEnv(traffic.CityEnv):
    def _get_obs(self):
        obs = np.zeros((self.n_agents, OBS_SIZE), dtype=np.float32)
        obs[:, :4] = super()._get_obs()
        spacing = traffic.CELL_SPACING
        margin = traffic.MARGIN

        for car in self.cars:
            horizontal = car.lane in ("E", "W")
            position, across = (car.x, car.y) if horizontal else (car.y, car.x)
            direction = 1 if car.lane in ("E", "S") else -1
            length = self.grid_w if horizontal else self.grid_h
            axis = round((across - margin) / spacing)
            raw = (position + direction * 14 - margin) / spacing
            next_light = math.ceil(raw - 1e-7) if direction == 1 else math.floor(raw + 1e-7)
            if not 0 <= next_light < length:
                continue
            distance = direction * (margin + next_light * spacing - position) - 14
            if distance > 105:
                continue
            index = axis * self.grid_w + next_light if horizontal else next_light * self.grid_w + axis
            route = int(horizontal)
            if car.stopped:
                obs[index, 4 + route] += .25
            if distance <= 26:
                obs[index, 6 + route] += .25
            obs[index, 8 + route] += .25 * (1 - max(distance, 0) / 105)

        obs[:, 10] = np.minimum(self.green_timer / 7, 2)
        obs[:, SWITCH_LEGAL] = self.green_timer + traffic.DT >= traffic.MIN_GREEN
        return obs


class DirectionalPolicy(traffic.SharedActorCritic):
    def __init__(self, n_agents):
        super().__init__(OBS_SIZE, traffic.N_ACTIONS, n_agents, hidden=64)

    def forward(self, obs, agent_ids):
        logits, value = super().forward(obs, agent_ids)
        keep, switch = logits.unbind(dim=1)
        switch = switch.masked_fill(obs[:, SWITCH_LEGAL] < .5, -1e9)
        return torch.stack((keep, switch), dim=1), value


def load_policy(path):
    """Return a policy and its matching environment without changing the legacy checkpoint."""
    checkpoint = torch.load(path, map_location=traffic.DEVICE, weights_only=True)
    profile = checkpoint.get("meta", {}).get("profile", "legacy")
    agents = traffic.GRID_W * traffic.GRID_H
    if profile == PROFILE:
        model, env_type = DirectionalPolicy(agents), DirectionalCityEnv
    elif profile == "legacy":
        model, env_type = traffic.SharedActorCritic(4, traffic.N_ACTIONS, agents), traffic.CityEnv
    else:
        raise ValueError(f"Unsupported policy profile: {profile}")
    model = model.to(traffic.DEVICE)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), env_type, profile


def actuated_actions(obs, bias=.20):
    """Teacher policy: keep green for active demand and switch toward stranded queues."""
    rows = np.arange(len(obs))
    green = obs[:, 3].astype(int)
    red = 1 - green
    stopped = obs[:, 4:6]
    near = obs[:, 6:8]
    approaching = obs[:, 8:10]
    age = obs[:, 10]
    red_demand = stopped[rows, red] + near[rows, red] + approaching[rows, red] * .5
    green_demand = near[rows, green] * 1.2 + approaching[rows, green] * .65
    empty_green = near[rows, green] + approaching[rows, green] < .13
    favor_red = red_demand > green_demand + bias
    max_wait = (age >= 1) & (red_demand > .23)
    return ((obs[:, SWITCH_LEGAL] > .5) & ((empty_green & (red_demand > .19)) | favor_red | max_wait)).astype('int64')
