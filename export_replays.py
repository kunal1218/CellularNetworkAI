"""Record browser replays from the same evaluation loop as the desktop demo."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

import traffic_ppo_city as traffic

ROOT = Path(__file__).resolve().parent
HEADINGS = {"E": 0, "S": 1, "W": 2, "N": 3}
SAMPLE_EVERY = 3


class Recorder:
    def __init__(self, env):
        self.env = env
        # Hold a reference so Python cannot reuse a car's identity during playback.
        self.identities = {}

    def snapshot(self, arrivals):
        env = self.env
        cars = []
        for car in env.cars:
            if not (-8 <= car.x <= traffic.PANE_W + 8 and -8 <= car.y <= traffic.PANE_H + 8):
                continue
            if id(car) not in self.identities:
                self.identities[id(car)] = (len(self.identities), car)
            car_id = self.identities[id(car)][0]
            cars.append([car_id, round(car.x, 2), round(car.y, 2), HEADINGS[car.lane], int(car.stopped)])
        phases = sum(int(phase) << i for i, phase in enumerate(env.phase))
        return [int(env.local_queue.sum()), arrivals - len(env.cars), phases, cars]


def save_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")


def export(args):
    torch.set_num_threads(1)
    model = traffic.SharedActorCritic(4, traffic.N_ACTIONS, traffic.GRID_W * traffic.GRID_H).to(traffic.DEVICE)
    checkpoint = torch.load(args.checkpoint, map_location=traffic.DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model"])

    intersections = [
        traffic.intersection_pos(x, y)
        for y in range(traffic.GRID_H)
        for x in range(traffic.GRID_W)
    ]

    args.output.mkdir(parents=True, exist_ok=True)
    steps = int(args.seconds / traffic.DT)
    runs = []
    for seed in dict.fromkeys(args.seeds):
        base = Recorder(traffic.CityEnv(traffic.GRID_W, traffic.GRID_H))
        ppo = Recorder(traffic.CityEnv(traffic.GRID_W, traffic.GRID_H))
        frames = []

        def capture(step, arrivals):
            if step % SAMPLE_EVERY == 0 or step == steps:
                frames.append([step, arrivals, base.snapshot(arrivals), ppo.snapshot(arrivals)])

        capture(0, 0)
        result = traffic.evaluate_fixed(base.env, ppo.env, model, eval_seed=seed, seconds=args.seconds, on_step=capture)
        values = {
            "control": round(result["baseline_avg_totalQ"], 3),
            "ppo": round(result["ppo_avg_totalQ"], 3),
        }
        filename = f"seed-{seed}.json"
        save_json(args.output / filename, {"frames": frames, "meanQueue": values})
        runs.append({"seed": seed, "file": filename})
        print(f"Seed {seed}: {len(frames)} frames, mean stopped {values['control']:.2f} control / {values['ppo']:.2f} PPO")

    manifest = {
        "dt": traffic.DT,
        "steps": steps,
        "width": traffic.PANE_W,
        "height": traffic.PANE_H,
        "roadWidth": traffic.ROAD_WIDTH,
        "intersections": intersections,
        "checkpoint": args.checkpoint.name,
        "checkpointSha": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "evaluationSeed": traffic.EVAL_SEED,
        "runs": runs,
    }
    save_json(args.output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[traffic.EVAL_SEED, 42, 2026])
    parser.add_argument("--seconds", type=float, default=traffic.EVAL_SECONDS)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best_ppo.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "web" / "data")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < traffic.DT:
        parser.error(f"--seconds must be finite and at least {traffic.DT}")
    export(args)


if __name__ == "__main__":
    main()
