# CellularNetworkAI

Compare a rule-based traffic controller with a trained PPO policy on the same city grid.

## Run the website locally

```sh
python3 -m http.server 8000 --directory web
```

Open `http://localhost:8000`. The maps, playback controls and queue chart share a timeline. Each seed gives the two controllers identical arrivals, with the same empty grid and minimum green time. **Mean stopped** is the average over all simulation ticks for that run.

## Deploy

Import this repository into Vercel with the **Other** framework preset and the repository root as the project root. The checked-in `vercel.json` serves `web/` as the output directory. The site needs no build command, Python runtime, or environment variables. Any static host can also serve the contents of `web/` directly.

## Regenerate replays or run the desktop simulation

With Python 3.12 installed, run from the repository root:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python export_replays.py
python traffic_ppo_city.py
```

The exporter loads `checkpoints/best_ppo.pt` and records the original Python evaluator for seeds 123, 42, and 2026. It uses the greedy policy and samples the maps and chart every three ticks, while computing the reported means over all ticks. Seed 123 was used for training evaluation. These examples do not establish that one controller is generally better. To regenerate after training, run the exporter again and commit the updated `web/data/` files. Run `python export_replays.py --help` for custom seeds, duration, or checkpoint.
