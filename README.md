# CellularNetworkAI

Compare the rule-based traffic controller with a direction-aware PPO policy on the same city grid. The policy sees stopped and approaching vehicles separately for north/south and east/west, as well as phase age. Training uses an actuated rule for the warm start and PPO fine-tuning with a penalty for drifting away from that warm start.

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
python train_directional.py
python export_replays.py
python benchmark_policies.py
```

The trainer saves `checkpoints/directional_ppo.pt` and leaves the original checkpoint intact. The exporter loads the directional policy by default and records the original Python evaluation loop for seeds 123, 42, and 2026. It samples the maps and chart every three ticks and computes the displayed means over all ticks.

Training draws traffic seeds from 10000–29999. Six separate validation seeds (42001–42006) select the checkpoint based on mean stopped vehicles. The benchmark evaluates Control, original PPO, and directional PPO on another 24 seeds (52001–52024), using identical arrivals for each matched set. The interval resamples whole matched runs. All results are from this simulator and its configured traffic distribution.

Run `python export_replays.py --checkpoint checkpoints/best_ppo.pt` to export the original policy, or `python traffic_ppo_city.py` for the original desktop training demo. Run `python export_replays.py --help` for other export settings.
