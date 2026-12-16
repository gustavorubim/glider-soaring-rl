# World pilot

Use **`wide.pt`** for new simulator research. It continues the seed 4 pilot for eight PPO updates
under a mixture of ordinary and perturbed flight conditions. In the
[locked 2022 comparison](../../docs/world/robustness/README.md), that checkpoint finished
82.13% of normal tasks and 26.95% of stress tasks. All five continuations improved stress completion.
The stress test uses the same altered settings as the training, so it says little about other kinds of bad weather.
Ground calibration remains an optional simulation setting. Both pilots use the shared diversion controller.

The original `pilot.pt` picks a plan every 10 seconds from 215 values a real cockpit could supply.
On the locked 2026 test it finished 74.0% of tasks, against 61.5% for a tuned conventional pilot.
[Results and limits](../../docs/world/README.md).

This is simulator research. It does not provide real-flight guidance.

| File | What it is |
|---|---|
| `wide.pt` | Recommended checkpoint. Same architecture, observation vector, lift map and plan cadence as the original. [Weight digest](../../docs/world/robustness/freeze.json) under `wide-4` |
| `pilot.pt` | The pilot: 232,590 weights (909 kB) plus the larger critic used only in training |
| `lift.pt` | The lift map: 101,930 weights. It is an input to the pilot, but a pilot trained without it finished just as often |

**It decides:** cruise, circle left, circle right or head for a field, with a heading, speed setting, bank and circle shift.
A simple autopilot flies the plan once a second.

**It sees:** task and time, airspeed, height, a modelled variometer, estimated wind, the glider's polar, its last climbs, a
forecast issued before launch, nearby landing fields and the lift map. [Exact list](../../soaring_rl/world/cockpit.py).

**It costs** 0.2 ms per decision on one desktop CPU thread, and 2 to 9 ms per lift map every four minutes. Not tested on a Raspberry Pi.

## Set up the weather

The simulator needs `data/world/hrrr.npz` (about 300 MB), which is too large for this repository. This rebuilds it from public NOAA
data. It leaves about 19 GB of downloads in `experiments/results/world/hrrr`, which you can delete afterwards.

```bash
uv sync --dev
uv pip install --target experiments/results/flight-archive/deps --no-deps numcodecs==0.16.3 pyproj==3.7.2
uv run python -m soaring_rl.world.hrrr
```

## Fly it

Run these from the repository root with `PYTHONPATH` set to `.;experiments` on Windows or `.:experiments` elsewhere.

```bash
uv run python experiments/world_tools.py models/world/wide.pt 1024
uv run python experiments/world_media.py flight --pilot models/world/wide.pt --seed 927000001 --split val --every 24 --out my-flight
```

The first scores 1,024 validation flights by condition. The second draws one as a GIF in `docs/media/world`. The lift map
needs an NVIDIA card by default.

## Train it again

The commands below reproduce the original training recipe. See the
[continuation protocol](../../docs/world/robustness/reproduction.md) for the follow-up study.

```bash
uv run python experiments/world_les.py train 10
uv run python experiments/world_les.py val 4
uv run python experiments/world_lift.py collect
uv run python experiments/world_lift.py train
uv run python experiments/world_train.py --name world --seed 4 --decisions 80e6 --les 0.15
```

Training flies 4,096 gliders at once. The last step took 0.6 to 1.2 hours per seed on an RTX 4070, with other runs sharing it.
A rerun will not match weight for weight. Reward, sky settings and every option are stored inside `pilot.pt`.
The 2026 test days are now used up: choose future pilots on validation days and confirm them on new ones.
