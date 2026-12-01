"""Evaluate the control, original PPO, and directional PPO on paired holdout runs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import traffic_ppo_city as traffic
from directional_policy import load_policy

ROOT = Path(__file__).resolve().parent
HOLDOUT_SEEDS = tuple(range(52001, 52025))


def run_episode(seed, model, env_type):
    baseline = traffic.CityEnv(traffic.GRID_W, traffic.GRID_H)
    ppo = env_type(traffic.GRID_W, traffic.GRID_H)
    arrivals = 0

    def capture(_, count):
        nonlocal arrivals
        arrivals = count

    metrics = traffic.evaluate_fixed(baseline, ppo, model, eval_seed=seed, on_step=capture)
    return (
        metrics["baseline_avg_totalQ"], metrics["ppo_avg_totalQ"],
        arrivals - len(baseline.cars), arrivals - len(ppo.cars), arrivals,
    )


def benchmark(candidate, legacy, output):
    torch.set_num_threads(1)
    original, original_env, _ = load_policy(legacy)
    improved, improved_env, _ = load_policy(candidate)
    runs = []
    for seed in HOLDOUT_SEEDS:
        control_q, old_q, control_exits, old_exits, original_arrivals = run_episode(seed, original, original_env)
        repeated_control_q, new_q, repeated_control_exits, new_exits, candidate_arrivals = run_episode(seed, improved, improved_env)
        if (control_q, control_exits, original_arrivals) != (repeated_control_q, repeated_control_exits, candidate_arrivals):
            raise RuntimeError(f"Control or traffic changed between matched runs at seed {seed}")
        runs.append({
            "seed": seed, "arrivals": original_arrivals,
            "meanStopped": {"control": control_q, "legacy": old_q, "directional": new_q},
            "exited": {"control": control_exits, "legacy": old_exits, "directional": new_exits},
        })

    methods = ("control", "legacy", "directional")
    queue = np.array([[run["meanStopped"][name] for name in methods] for run in runs])
    exited = np.array([[run["exited"][name] for name in methods] for run in runs])
    mean_queue = queue.mean(axis=0)
    mean_exited = exited.mean(axis=0)
    means = {
        key: {"meanStopped": float(mean_queue[i]), "meanExited": float(mean_exited[i])}
        for i, key in enumerate(methods)
    }
    replicates = np.random.default_rng(911).integers(0, len(queue), (5000, len(queue)))
    paired = queue[replicates].mean(axis=1)
    effect = 100 * (1 - paired[:, 2] / paired[:, 0])
    improvement = 100 * (1 - mean_queue[2] / mean_queue[0])

    result = {
        "candidateSha": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "legacySha": hashlib.sha256(legacy.read_bytes()).hexdigest(),
        "secondsPerRun": traffic.EVAL_SECONDS,
        "winsAgainstControl": int(np.sum(queue[:, 2] < queue[:, 0])),
        "winsAgainstLegacy": int(np.sum(queue[:, 2] < queue[:, 1])),
        "reductionVsControl": float(improvement),
        "pairedBootstrap95": np.quantile(effect, [.025, .975]).tolist(),
        "means": means,
        "runs": runs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, stats in means.items():
        print(f"{name:11s}  stopped {stats['meanStopped']:.3f}  exited {stats['meanExited']:.2f}")
    print(f"Control reduction {improvement:.2f}% ({result['winsAgainstControl']}/{len(runs)} seeds)")
    print(f"Legacy wins {result['winsAgainstLegacy']}/{len(runs)} seeds")
    print("Paired bootstrap 95% interval:", result["pairedBootstrap95"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=ROOT / "checkpoints" / "directional_ppo.pt")
    parser.add_argument("--legacy", type=Path, default=ROOT / "checkpoints" / "best_ppo.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "web" / "data" / "benchmark.json")
    args = parser.parse_args()
    benchmark(args.candidate, args.legacy, args.output)
