# Repository and training pipeline review (December 2026)

Scope: the whole repo on `main` (3dc5d01), with emphasis on the RL environment, the reward, the
PPO setup and the evaluation path. Findings are ordered by how much they hurt learning.
"Fixed" means fixed on branch `revive-2026-12`; everything else is open.

## Headline

The shipped PPO checkpoint (22.4M steps) never thermals. On the easy level it reaches the first
turnpoint and then glides into the ground in 10 of 10 evaluation episodes (mean total climb 37 m,
mean bank about 15 degrees). This is not a capacity or compute problem. The main cause is the
reward: under the legacy reward a scripted glider that flies straight and crashes scores about
10x more than a scripted pilot that circles in thermals and completes the task.

Evidence (easy level, 10 seeded episodes, `tools/heuristic.py`):

| Policy | Finished | Crashed | Legacy return | Energy return |
|---|---|---|---|---|
| Straight glide | 4/10 | 6/10 | 1662 | 314 |
| Simple thermalling pilot | 9/10 | 1/10 | 168 | 510 |

A hand-coded circle inside a thermal climbs 185 to 300 m in 180 s, so the task is feasible.

## 1. Reward (high impact)

1. **Legacy reward punishes thermalling.** The loiter penalty `0.5 * (1 - dd/2)` per step is larger
   than the maximum lift bonus (about 0.45), so circling in a good thermal has negative reward,
   while distance reward accrues fast in a straight glide. Crash costs only 100 against several
   hundred points of distance. Fixed: new default `reward_mode="energy"`, a potential-based term on
   glide-range surplus, `phi = (h_above_min * L/D - distance_to_go) / 1000`. Climbing raises phi
   exactly like progress does, so the policy is paid for converting lift into range. Legacy mode is
   kept for comparison.
2. **`remaining_distance` is a step function.** It only sums legs after the current waypoint, so any
   progress signal derived from it jumps at waypoints and is flat in between. Fixed: added
   `TriangleTask.distance_to_go(x, y)`, which is continuous.
3. **Terminal bonuses are not in `episode_reward`.** Crash and finish terms were added after the
   episode reward was logged, so TensorBoard returns were misleading. Fixed in the energy path
   (reward terms are logged per step under `info["reward_terms"]`).
4. `rewards.py:SoaringReward` is unused dead code. Open.

## 2. Observation (high impact)

1. **Absolute coordinates.** The 13D observation contains absolute `x, y` and absolute heading and
   bearing in radians. Positions are meaningless across randomized tasks, and the angles wrap at
   plus or minus pi, so the network sees a discontinuity when the glider turns through south.
   Added `EgocentricObservationWrapper` (12 features: sin/cos of relative bearing, scaled distances,
   height above floor, vario, lift, airspeed, bank, turn rate, time left, started flag).
2. **Normalizer from flight logs.** The RL observation is normalized with statistics from the
   WeGlide imitation dataset, which has a different scale (for example `dist_to_wp` mean 6.3 km
   with 15 km legs in the easy task). Open; the egocentric wrapper sidesteps it.
3. `thermal_lift` (13th feature) gives the agent direct lift at its position, which makes the task
   easier than real soaring. Fine for now, worth noting when comparing with pilots.

## 3. Behavioral cloning (medium impact)

1. **Label leakage.** The bank label is derived as `atan(groundspeed * turn_rate / g)` and the state
   already contains turn rate (`yaw_rate`) and groundspeed. This explains the 0.9994 test
   correlation in the docs: the network learns a formula, not pilot behaviour. Open.
2. The SQLite database (`fl_weglide.sqlite`) is not in the repo and cannot be rebuilt from this VPS
   (api.weglide.org is blocked here). The data downloader also sends a spoofed browser
   User-Agent to get past bot protection; worth checking against WeGlide's terms. BC checkpoints in
   `checkpoints/bc/` still load and are used as PPO initialisation.

## 4. PPO setup (medium impact)

1. **Dropout in the policy during PPO.** `encoder_dropout=0.1` is active while computing the update
   log-probs but the rollout used a different mask, so the importance ratio is noisy even at the
   first epoch. Exposed as `--encoder-dropout` (default now 0.0).
2. **Very small learning rate and very large batches** (lr 3e-5, `n_steps=8192` per env with 16
   envs, clip 0.1). With a reward that already points the wrong way this mostly freezes the BC
   policy. Open, tested in the improvement loop.
3. RecurrentPPO with a 2x256 LSTM runs at about 220 to 340 env steps per second on 4 CPUs, while
   the raw environment does about 10k per process. An MLP policy with the egocentric observation
   (optionally frame-stacked) runs at about 2.3k. Open, tested in the loop.
4. `VerboseRecurrentPPO` copies SB3's training loop to add logging; it will drift from upstream.
5. `EvalCallback` and `CheckpointCallback` frequencies are in vectorized steps, while docs said
   timesteps (so evaluation ran 16x less often than documented). Docs corrected.
6. Seeding: `seed=0` was treated as "no seed". Fixed.

## 5. Evaluation and tooling

1. `PPOTrainer.evaluate()` hardcoded a 50 km, 0.3 thermals/km2, 5 m/s wind task regardless of the
   training config, and measured progress with the step-function distance. Fixed.
2. `diagnostics.py` looked for `PPO_*` log dirs but RecurrentPPO writes `RecurrentPPO_*`. Fixed.
3. `diagnostics --il-only` needs `checkpoints/bc/results.json`, which is not committed. Open.
4. No fixed-seed evaluation protocol existed. Added `experiments/run.py` and
   `experiments/eval_model.py` (fixed train and eval seeds, CSV logs, config with commit hash,
   per-episode soaring metrics, optional trajectories).

## 6. Environment physics (lower impact, realism)

1. No sink between thermals, so glide is easier than real air and straight lines are viable on easy.
2. Thermals are static and do not drift with the wind; lift from overlapping thermals is summed
   without a cap.
3. The glider starts inside the start cylinder, so the start is automatic.
4. `pitch_cmd` positive means faster (nose down); docs said the opposite. Docs corrected.

## 7. Repo hygiene

- README was 1,435 lines with 23 mermaid blocks, 2 of which failed to render. Now 100 lines, detail
  in `docs/`, all diagrams parse. Fixed.
- `soaring_dl.egg-info/` was tracked. Fixed.
- The README said MIT but there was no LICENSE file. The claim is gone and no licence has been chosen. Open.
- `CLAUDE.md` and `AGENTS.md` repeat stale facts (state feature list, pitch sign, a known BC to RL
  pitch issue). Left unchanged.
- `ruff check` reports 115 pre-existing issues, mostly unused imports and import order. Open.
- Install: `tool.uv.sources` pins a CUDA PyTorch index, which breaks CPU-only installs. Use
  `uv pip install --no-sources -e .` (see `docs/development.md`).

## Recommended order of work

1. Energy reward (done, being measured).
2. Egocentric observation.
3. Faster policy (MLP with frame stack) so many more experiments fit in the same compute.
4. Hyperparameters: lr about 3e-4, `n_steps` 1024 to 2048, dropout 0.
5. Then harder levels: add sink between thermals and wind drift so the easy level stops being
   glide-completable.

## Outcome of the improvement loop

See [experiments/EXPERIMENTS.md](../experiments/EXPERIMENTS.md). On 30 fixed easy tasks the original
settings finish 0/30; energy reward + egocentric observation + MLP PPO + a scripted-pilot warm start, with
the checkpoint picked on validation tasks, finishes 27/30 and climbs about 700 m per flight. The recipe is
seed-sensitive (works for 2 of 4 training seeds), which is the next thing to fix.
