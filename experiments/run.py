#!/usr/bin/env python3
"""
Reproducible training run with fixed-seed evaluation.

Trains one configuration for one seed and evaluates it every --eval-every env steps on a
fixed set of eval seeds, so different configurations are compared on identical tasks.
Writes to <out>/<name>/seed<k>/: config.json, eval.csv, train.csv, summary.json, model.zip.

    python experiments/run.py --name baseline --seed 0 --algo recurrent --reward-mode legacy \
        --obs legacy --bc --timesteps 300000
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecMonitor  # noqa: E402

from soaring_rl.envs import (  # noqa: E402
    EgocentricObservationWrapper,
    NormalizedObservationWrapper,
    SoaringEnv,
    load_normalizer,
)
from soaring_rl.rl.curriculum import CurriculumManager  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--out', default=str(REPO / 'experiments' / 'results'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--algo', choices=['recurrent', 'mlp'], default='recurrent')
    p.add_argument('--reward-mode', choices=['legacy', 'energy'], default='energy')
    p.add_argument('--energy-ld', type=float, default=20.0)
    p.add_argument('--time-penalty', type=float, default=0.01, help='energy reward: cost per second aloft')
    p.add_argument('--race-clock', type=float, default=0., help='cost per full deadline budget, failures charged in full')
    p.add_argument('--reserve-margin', type=float, default=150., help='target clearance above the landout floor (m)')
    p.add_argument('--reserve-cost', type=float, default=0., help='maximum per-second cost for a clearance deficit')
    p.add_argument('--phi-cap', type=float, default=None, help='energy reward: cap the glide-surplus potential at this many km (no value for height beyond final glide)')
    p.add_argument('--pbrs', action='store_true', help='energy reward: exact potential-based shaping, gamma Phi\' - Phi, Phi = 0 at the end')
    p.add_argument('--energy-wind', action='store_true', help='energy reward: count distance to go in still-air metres (wind-aware)')
    p.add_argument('--finish-bonus', type=float, default=300.0)
    p.add_argument('--finish-time-bonus', type=float, default=0.0)
    p.add_argument('--crash-penalty', type=float, default=100.0)
    p.add_argument('--obs', choices=['legacy', 'ego'], default='legacy')
    p.add_argument('--frame-stack', type=int, default=1)
    p.add_argument('--ego-wind', action='store_true', help='ego obs: add wind along/across the heading')
    p.add_argument('--wind-frame', choices=['heading', 'course'], default='heading', help="ego wind inputs relative to the heading or to the course to the next turnpoint")
    p.add_argument('--reset-wind-weights', action='store_true', help='with --init-model: zero the input weights of the 2 ego wind features')
    p.add_argument('--cloud-map', action='store_true', help='ego obs: add the coarse, noisy 7x7 cloud-cue map')
    p.add_argument('--lift-sensor', choices=['exact', 'vario', 'off'], default=None,
                   help="override the level's lift reading (default: the level's, else exact)")
    p.add_argument('--wind-sensor', choices=['exact', 'estimate'], default=None, help="override the level's wind reading")
    p.add_argument('--critic-warmup', type=int, default=0, help='MLP only: rollouts during which only the value net is trained')
    p.add_argument('--target-kl', type=float, default=None, help='MLP only: stop an update early past this KL')
    p.add_argument('--actor-anchor',type=float,default=0.,help='fraction of the starting MLP actor parameters restored after each PPO training block')
    p.add_argument('--lr-schedule', choices=['const', 'linear'], default='const')
    p.add_argument('--save-evals', action='store_true', help='save a checkpoint at every eval point')
    p.add_argument('--bc-reg', type=float, default=0.0, help='MLP only: weight of an auxiliary loss pulling the policy mean toward scripted-pilot actions')
    p.add_argument('--bc-reg-steps', type=int, default=32, help='aux gradient steps per rollout')
    p.add_argument('--bc-demos', default=str(REPO / 'experiments/results/demos_fs4.npz'))
    p.add_argument('--init-model', help='MLP only: start from this model.zip (e.g. from pretrain_demos.py)')
    p.add_argument('--bc', action='store_true', help='init recurrent policy from checkpoints/bc')
    p.add_argument('--speed-guidance',choices=['off','route'],default='off', help='optional glide controller during rollouts')
    p.add_argument('--group-sampling',choices=['off','uniform','failure','frontier'],default='off',help='sample training families using previous audited training outcomes')
    p.add_argument('--mission-objective',choices=['off','terminal','potential'],default='off',help='independently scored full-episode objective; requires gamma=1')
    p.add_argument('--mission-clearance-weight',type=float,default=0.,help='terminal cost for time below the 300 m reserve on completed tasks, capped at this weight')
    p.add_argument('--mission-clearance-mode',choices=['capped','time_depth'],default='capped',help='use capped low duration or a smooth duration and maximum-depth cost')
    p.add_argument('--mission-safe-speed',type=float,default=None,help='pay the remaining-time bonus only on finishes that stayed above reserve, with this weight')
    p.add_argument('--mission-dense-clearance',action='store_true',help='redistribute the same audited terminal clearance cost through a telescoping running exposure potential')
    p.add_argument('--fresh-critic',action='store_true',help='retain actor weights but reinitialize critic for a changed return scale')
    p.add_argument('--replay-bank', help='training-only matched successful-recovery scenario bank')
    p.add_argument('--replay-fraction',type=float,default=0.)
    p.add_argument('--mirror-presentation',action='store_true',help='reflect ego observations and bank commands in training only')
    p.add_argument('--reflection-steps',type=int,default=0,help='auxiliary reflection-consistency updates per PPO rollout')
    p.add_argument('--reflection-weight',type=float,default=.35)
    p.add_argument('--pilot-memory', action='store_true', help='append causal lift and drift history to each ego frame')
    p.add_argument('--train-cloudless-probability',type=float,default=0.,help="fraction of training flights with all cloud cues absent")
    p.add_argument('--train-altimeter-range-m',type=float,default=0.,help='independent uniform indicated-altitude error per training flight, plus or minus this many metres')
    p.add_argument('--train-energy-exchange', action='store_true', help='use the energy-conserving speed response in every training sky')
    p.add_argument('--train-deadline-floor',type=float,default=1.,help='half of training tasks draw their true deadline fraction between this floor and 1')
    p.add_argument('--sky-profile', choices=['reference','mixed','changing','shifted','sonde_train','sonde_mix','sonde_log_mix'], default='reference')
    p.add_argument('--level', default='easy')
    p.add_argument('--eval-level', default=None, help='level for the periodic validation (default: --level)')
    p.add_argument('--n-envs', type=int, default=4)
    p.add_argument('--n-steps', type=int, default=8192)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--ent-coef', type=float, default=0.005)
    p.add_argument('--encoder-dropout', type=float, default=0.1)
    p.add_argument('--net', type=str, default='256,256', help='mlp hidden sizes')
    p.add_argument('--timesteps', type=int, default=300_000)
    p.add_argument('--eval-every', type=int, default=50_000)
    p.add_argument('--eval-episodes', type=int, default=10)
    p.add_argument('--eval-seed-base', type=int, default=10_000)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--save-trajectories', action='store_true')
    a = p.parse_args()
    if a.mission_objective!="off" and a.gamma!=1.:
        p.error("the full-episode mission objective uses gamma=1")
    if not 0 <= a.actor_anchor <= 1 or (a.actor_anchor and (a.algo!="mlp" or not a.init_model)):
        p.error("actor anchoring requires a warm-started MLP and a fraction in [0,1]")
    if not 0 <= a.train_cloudless_probability <= 1 or (a.train_cloudless_probability and (a.obs != 'ego' or not a.cloud_map)):
        p.error("cloudless probability requires a cloud-map observation and must be in [0,1]")
    if not 0<a.train_deadline_floor<=1 or (a.train_deadline_floor<1 and a.obs!='ego'):
        p.error("a shortened budget requires egocentric clock input and a fraction in (0,1]")
    if not 0 <= a.mission_clearance_weight <= .75 or (a.mission_clearance_weight and a.mission_objective=="off"):
        p.error("a positive mission clearance weight requires the full-episode objective and cannot exceed 0.75")
    if a.mission_clearance_mode!='capped' and a.mission_clearance_weight<=0:
        p.error("the duration/depth cost requires a positive mission clearance weight")
    if a.mission_safe_speed is not None and (not np.isfinite(a.mission_safe_speed) or a.mission_safe_speed<0 or a.mission_objective=='off'):
        p.error("safe-finish time weight must be finite and nonnegative and requires an audited mission objective")
    if a.mission_dense_clearance and (a.mission_objective!='potential' or a.mission_clearance_weight<=0):
        p.error("clearance shaping requires a positive mission clearance weight and potential objective")
    return a


# Extra task sizes for the large-triangle study. Same thermals and wind as 'easy', longer legs
# and a time limit scaled to match (6 h for 3 x 50 km, a long but ordinary soaring day).
EXTRA_LEVELS = {
    'easy30': dict(task_distance_km=30.0, thermal_density=0.5, wind_speed=0.5, max_time=14400.0),
    'xl': dict(task_distance_km=50.0, thermal_density=0.5, wind_speed=0.5, max_time=21600.0),
    'xxl': dict(task_distance_km=80.0, thermal_density=0.5, wind_speed=0.5, max_time=32400.0),
}


def level_cfg(name):
    """Env kwargs for a level: curriculum names, EXTRA_LEVELS, 'gen' (random tasks) or 'test:<bucket>'."""
    if name.startswith('night:'):
        from soaring_rl.envs.night_scenarios import NIGHT_LEVELS
        return dict(task_sampler=NIGHT_LEVELS[name.split(':',1)[1]])
    if name in ('gen', 'curr', 'currwind', 'currhard', 'currsparse') or name.startswith('test:'):
        from soaring_rl.envs.task_generator import (
            CURRICULUM,
            CURRICULUM_HARD,
            CURRICULUM_SPARSE,
            CURRICULUM_WIND,
            REAL_BUCKETS,
            TEST_BUCKETS,
            TRAIN,
        )
        if name.startswith('test:'):
            b = name.split(':', 1)[1]
            return dict(task_sampler={**TEST_BUCKETS, **REAL_BUCKETS}[b])
        return dict(task_sampler={'gen': TRAIN, 'curr': CURRICULUM, 'currwind': CURRICULUM_WIND, 'currhard': CURRICULUM_HARD, 'currsparse': CURRICULUM_SPARSE}[name])
    if name in EXTRA_LEVELS:
        return dict(EXTRA_LEVELS[name])
    lv = {lvl.name: lvl for lvl in CurriculumManager().levels}[name]
    return dict(task_distance_km=lv.task_distance_km, thermal_density=lv.thermal_density,
                wind_speed=lv.wind_speed, max_time=lv.max_time)


def _with(dist, **kw):
    import dataclasses
    return dataclasses.replace(dist, **kw)


def make_vec(a, n, normalizer, training=False, *, energy_exchange=False, command_acceleration=None):
    curriculum = None
    if training and getattr(a,'group_sampling','off')!='off':
        from overnight.group_curriculum import GroupCurriculum
        curriculum=GroupCurriculum(a.group_sampling, Path(a.out)/a.name/f'seed{a.seed}'/'group_episodes.csv',
                                   getattr(a,'lift_sensor',None),getattr(a,'wind_sensor',None))
    def f():
        kw = level_cfg(a.level)
        for f in ('lift_sensor', 'wind_sensor'):
            if getattr(a, f, None):
                kw[f] = getattr(a, f)
                if 'task_sampler' in kw:   # the sampler's per-task value would win, so override it there
                    kw['task_sampler'] = _with(kw['task_sampler'], **{f: getattr(a, f)})
        if curriculum is not None:
            kw['task_sampler']=curriculum
        e = SoaringEnv(**kw, sky_profile=getattr(a,'sky_profile','reference'), reward_mode=a.reward_mode, energy_ld=a.energy_ld,
                       finish_bonus=a.finish_bonus, finish_time_bonus=a.finish_time_bonus, crash_penalty=a.crash_penalty,
                       energy_wind=getattr(a, 'energy_wind', False),
                       energy_exchange=energy_exchange or (training and getattr(a, 'train_energy_exchange', False)),
                       shaping_gamma=a.gamma if getattr(a, 'pbrs', False) else None,
                       time_penalty=getattr(a, 'time_penalty', 0.01), phi_cap=getattr(a, 'phi_cap', None),
                       race_clock=getattr(a, 'race_clock', 0.), reserve_margin=getattr(a, 'reserve_margin', 150.),
                       reserve_cost=getattr(a, 'reserve_cost', 0.),altimeter_bias_m=getattr(a,'altimeter_bias_m',0.),
                       altimeter_bias_range_m=getattr(a,'train_altimeter_range_m',0.) if training else 0.)
        if command_acceleration is not None:
            if not np.isfinite(command_acceleration) or command_acceleration <= 0:
                raise ValueError('command acceleration must be finite and positive')
            e.glider.acceleration_override = float(command_acceleration)
        if getattr(a,'mission_objective','off')!='off':
            from overnight.mission import MissionReward
            e = MissionReward(e,a.mission_objective,getattr(a,'mission_clearance_weight',0.),getattr(a,'mission_clearance_mode','capped'),getattr(a,'mission_safe_speed',None),getattr(a,'mission_dense_clearance',False))
        if curriculum is not None:
            from overnight.group_curriculum import ObserveTrainingGroup
            if getattr(a,'mission_objective','off')=='off':
                from overnight.audit import AuditedFlight
                e=AuditedFlight(e)
            e=ObserveTrainingGroup(e,curriculum)
        guidance = getattr(a, 'speed_guidance', 'off')
        if guidance != 'off':
            from soaring_rl.envs.speed_guidance import SpeedGuidance
            e = SpeedGuidance(e, guidance, getattr(a, 'reserve_margin', 150.))
        if a.obs == 'ego':
            e = EgocentricObservationWrapper(e, wind=getattr(a, 'ego_wind', False), cloud_map=getattr(a, 'cloud_map', False),
                                            wind_frame=getattr(a, 'wind_frame', 'heading'))
            if training and getattr(a,'train_cloudless_probability',0.):
                from overnight.cloud_visibility import CloudVisibility
                e=CloudVisibility(e,a.train_cloudless_probability)
            if getattr(a,'pilot_memory',False):
                from soaring_rl.envs.pilot_memory import PilotMemory
                e = PilotMemory(e)
        elif normalizer is not None:
            e = NormalizedObservationWrapper(e, normalizer)
        clock_fraction=getattr(a,'train_deadline_floor',1.) if training else getattr(a,'deadline_fraction',1.)
        if clock_fraction!=1.:
            if a.obs!='ego':raise ValueError("a changed task budget requires egocentric clock input")
            from overnight.task_clock import TaskClock
            e=TaskClock(e,clock_fraction,randomize=training)
        if training and getattr(a,'replay_bank',None):
            from overnight.replay import TrainingReplay
            e = TrainingReplay(e,a.replay_bank,a.replay_fraction,a.level,getattr(a,'sky_profile','reference'))
        if training and getattr(a,'mirror_presentation',False):
            from soaring_rl.envs.reflection import MirroredCockpit
            e = MirroredCockpit(e)
        return e
    v = VecMonitor(DummyVecEnv([f for _ in range(n)]))
    if a.frame_stack > 1:
        v = VecFrameStack(v, a.frame_stack)
    return v


def widen_obs(src, dst, frame_stack):
    """Copy a state_dict into a policy whose per-frame observation has extra trailing features.
    Input weights of the old features are copied frame by frame; the new features start at zero
    weight, so the widened policy acts exactly like the source until training moves them."""
    out = dict(src)
    for k, w in src.items():
        if w.ndim == 2 and dst[k].shape != w.shape and dst[k].shape[0] == w.shape[0]:
            old, new = w.shape[1] // frame_stack, dst[k].shape[1] // frame_stack
            W = torch.zeros_like(dst[k])
            for f in range(frame_stack):
                W[:, f * new:f * new + old] = w[:, f * old:(f + 1) * old]
            out[k] = W
    return out


def base_env(vec):
    v = vec
    while hasattr(v, 'venv'):
        v = v.venv
    return v.envs[0].unwrapped


def _cues_near_course(env, margin=12000.0):
    """Cloud cues (x, y, guessed strength, real) within margin of the course, for plots and GIFs."""
    c = env.cues
    if c is None:
        return None
    xs, ys = [w.x for w in env.task.waypoints], [w.y for w in env.task.waypoints]
    m = (c.x > min(xs) - margin) & (c.x < max(xs) + margin) & (c.y > min(ys) - margin) & (c.y < max(ys) + margin)
    return np.stack([c.x[m], c.y[m], c.s[m], c.real[m]], 1).astype(np.float32)


def evaluate(model, a, normalizer, recurrent, trajectories=False):
    if getattr(a, 'eval_level', None):
        import copy
        a = copy.copy(a); a.level = a.eval_level
    vec = make_vec(a, 1, normalizer)
    rows, trajs = [], []
    for i in range(a.eval_episodes):
        vec.seed(a.eval_seed_base + i)
        obs = vec.reset()
        env = base_env(vec)
        state, start = None, np.ones((1,), dtype=bool)
        ret, steps, circ_climb, max_alt, track = 0.0, 0, 0, env.state.alt, []
        # capture the layout now: the vec env auto-resets to a new task when the episode ends
        env_wps = [(w.x, w.y, w.radius, w.name) for w in env.task.waypoints]
        th = [(t.x, t.y, t.radius, t.strength) for t in env.thermals.thermals]
        cues = _cues_near_course(env)
        meta = {f'task_{k}': (round(v, 3) if isinstance(v, float) else v) for k, v in getattr(env, 'task_meta', {}).items()}
        while True:
            if recurrent:
                act, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
            else:
                act, _ = model.predict(obs, deterministic=True)
            if trajectories:
                s = env.state
                track.append((s.x, s.y, s.alt, s.bank, s.vz, env._current_thermal_lift, *env.field_xy(s.x, s.y)))
            obs, r, done, info = vec.step(act)
            info = info[0]
            ret += float(r[0]); steps += 1; start[:] = done
            max_alt = max(max_alt, info['altitude'])
            if info['climb_rate'] > 0.3 and abs(info['bank_angle']) > 15:
                circ_climb += 1
            if done[0]:
                break
        fin = info['outcome'] == 'finished'
        crash = info['outcome'] == 'landed_out'
        prog = 1.0 - info['distance_to_go'] / info['task_distance'] if not fin else 1.0
        row = dict(episode=i, eval_seed=a.eval_seed_base + i, success=int(fin), crash=int(crash),
                   outcome=info['outcome'], timeout=int(info['outcome'] == 'timeout'),
                   progress=round(prog, 4), flight_time_s=info['time'], total_climb_m=round(info['total_climb'], 1),
                   max_alt_m=round(max_alt, 1), climb_circling_s=circ_climb, time_in_lift_s=info['time_in_thermal'],
                   ret=round(ret, 2))
        for k, v in info.get('reward_terms', {}).items():
            row[f'term_{k}'] = round(v, 2)
        row.update(meta)
        rows.append(row)
        if trajectories:
            trajs.append(dict(eval_seed=a.eval_seed_base + i, track=track, waypoints=env_wps, thermals=th, cues=cues, result=row))
    vec.close()
    return rows, trajs


class BCRegCB(BaseCallback):
    """After each rollout, take a few gradient steps of MSE between the policy mean and the
    scripted pilot's action on demonstration states (demo-augmented PPO, cf. Rajeswaran 2018)."""
    def __init__(self, path, coef, steps):
        super().__init__()
        d = np.load(path); self.X, self.U = torch.tensor(d['X']), torch.tensor(d['U'])
        self.coef, self.steps = coef, steps

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        pol = self.model.policy; pol.set_training_mode(True)
        for _ in range(self.steps):
            idx = torch.randint(0, len(self.X), (256,))
            mean = pol.action_net(pol.mlp_extractor.forward_actor(pol.extract_features(self.X[idx], pol.pi_features_extractor)))
            loss = self.coef * ((mean - self.U[idx]) ** 2).mean()
            pol.optimizer.zero_grad(); loss.backward(); pol.optimizer.step()
        pol.set_training_mode(False)


def mlp_actor_parameters(policy):
    return list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters()) + [policy.log_std]


class ParentActorCB(BaseCallback):
    """Pull the actor partway back to its initial weights after each PPO update block."""

    def __init__(self, fraction):
        super().__init__()
        self.fraction = fraction

    def _on_training_start(self):
        self.params = mlp_actor_parameters(self.model.policy)
        self.parent = [p.detach().clone() for p in self.params]
        self.last_update = self.model._n_updates

    @torch.no_grad()
    def _apply(self):
        if self.model._n_updates != self.last_update:
            for parameter, start in zip(self.params, self.parent, strict=True):
                parameter.lerp_(start, self.fraction)
            self.last_update = self.model._n_updates

    def _on_rollout_start(self):
        self._apply()

    def _on_training_end(self):
        self._apply()

    def _on_step(self):
        return True


class CriticWarmupCB(BaseCallback):
    """Freeze the actor for the first K rollouts so the critic can catch up with a warm-started policy."""
    def __init__(self, k):
        super().__init__(); self.k, self.n = k, 0

    def _actor_params(self):
        return mlp_actor_parameters(self.model.policy)

    def _on_training_start(self):
        for q in self._actor_params():
            q.requires_grad_(False)

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.n += 1
        if self.n == self.k + 1:  # this rollout is the first one whose update also trains the actor
            for q in self._actor_params():
                q.requires_grad_(True)


class EvalCB(BaseCallback):
    def __init__(self, a, normalizer, recurrent, run_dir, t0):
        super().__init__()
        self.a, self.norm, self.rec, self.dir, self.t0 = a, normalizer, recurrent, run_dir, t0
        self.next_eval, self.train_rows, self.ep_buf = 0, [], []
        self.eval_time = 0.0

    def _do_eval(self):
        te = time.time()
        rows, _ = evaluate(self.model, self.a, self.norm, self.rec)
        self.eval_time += time.time() - te
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('episode', 'eval_seed') and not isinstance(rows[0][k], str)}
        agg.update(timesteps=self.num_timesteps, train_wallclock_s=round(time.time() - self.t0 - self.eval_time, 1))
        path = self.dir / 'eval.csv'
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(agg.keys()))
            if new:
                w.writeheader()
            w.writerow(agg)
        print(f"[eval] t={self.num_timesteps} success={agg['success']:.2f} progress={agg['progress']:.3f} "
              f"climb={agg['total_climb_m']:.0f}m flight={agg['flight_time_s']:.0f}s ret={agg['ret']:.1f}", flush=True)
        return rows

    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                self.ep_buf.append(info['episode']['r'])
        if self.num_timesteps >= self.next_eval:
            self._do_eval()
            if self.a.save_evals:
                self.model.save(str(self.dir / 'ckpt' / f'model_{self.num_timesteps}'))
            if self.ep_buf:
                self.train_rows.append(dict(timesteps=self.num_timesteps, ep_rew_mean=float(np.mean(self.ep_buf[-50:])),
                                            wallclock_s=round(time.time() - self.t0 - self.eval_time, 1)))
            self.next_eval += self.a.eval_every
        return True


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    run_dir = Path(a.out) / a.name / f'seed{a.seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in ('eval.csv',):
        (run_dir / f).unlink(missing_ok=True)
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', 'soaring_rl', 'experiments/run.py'],
                                capture_output=True, text=True).stdout.strip())
    cfg = dict(vars(a), commit=commit, dirty_tree=dirty, level_config={k: (repr(v) if k == 'task_sampler' else v) for k, v in level_cfg(a.level).items()},
               torch=torch.__version__, cpu_count=os.cpu_count())
    (run_dir / 'config.json').write_text(json.dumps(cfg, indent=2))

    normalizer = load_normalizer(str(REPO / 'checkpoints/bc/normalizer.npz')) if a.obs == 'legacy' else None
    vec = make_vec(a, a.n_envs, normalizer, training=True)
    recurrent = a.algo == 'recurrent'
    if recurrent:
        from soaring_rl.rl import PPOTrainer
        trainer = PPOTrainer(env=vec, bc_checkpoint=str(REPO / 'checkpoints/bc/best_model.pt') if a.bc else None,
                             encoder_dropout=a.encoder_dropout, learning_rate=a.lr, n_steps=a.n_steps,
                             batch_size=a.batch_size, n_epochs=a.n_epochs, gamma=a.gamma, clip_range=a.clip_range,
                             ent_coef=a.ent_coef, n_envs=a.n_envs, device='cpu', tensorboard_log=None,
                             checkpoint_dir=str(run_dir / 'ckpt'), seed=a.seed, verbose=0)
        model = trainer.model
        model.gae_lambda = a.gae_lambda
    else:
        net = [int(x) for x in a.net.split(',')]
        lr = a.lr if a.lr_schedule == 'const' else (lambda f, lr0=a.lr: lr0 * f)
        algo_cls = PPO
        if a.reflection_steps:
            from soaring_rl.rl.reflection_ppo import ReflectionPPO
            algo_cls = ReflectionPPO
        model = algo_cls('MlpPolicy', vec, learning_rate=lr, n_steps=a.n_steps, batch_size=a.batch_size, target_kl=a.target_kl,
                    n_epochs=a.n_epochs, gamma=a.gamma, gae_lambda=a.gae_lambda, clip_range=a.clip_range,
                    ent_coef=a.ent_coef, seed=a.seed, device='cpu', verbose=0,
                    policy_kwargs=dict(net_arch=dict(pi=net, vf=net)))
        if a.reflection_steps:
            model.configure_reflection(a.frame_stack,a.reflection_steps,a.reflection_weight)
        if a.init_model:
            src = PPO.load(a.init_model, device='cpu').policy.state_dict()
            initial = model.policy.state_dict()
            sd = widen_obs(src, initial, a.frame_stack)
            if a.fresh_critic:
                for key in initial:
                    if key.startswith('mlp_extractor.value_net.'):sd[key]=initial[key]
                    elif key.startswith('value_net.'):sd[key]=torch.zeros_like(initial[key])
            if a.reset_wind_weights:
                from soaring_rl.envs.wrappers import EgocentricObservationWrapper as _E
                per = model.observation_space.shape[0] // a.frame_stack
                cols = [f * per + _E.N_FEATURES + j for f in range(a.frame_stack) for j in (0, 1)]
                for k, w in sd.items():
                    if w.ndim == 2 and w.shape[1] == model.observation_space.shape[0]:
                        w = w.clone(); w[:, cols] = 0.0; sd[k] = w
            model.policy.load_state_dict(sd)
    vec.seed(a.seed)
    t0 = time.time()
    cb = EvalCB(a, normalizer, recurrent, run_dir, t0)
    cbs = [cb]
    if a.actor_anchor:
        cbs.append(ParentActorCB(a.actor_anchor))
    if a.critic_warmup > 0:
        cbs.append(CriticWarmupCB(a.critic_warmup))
    if a.bc_reg > 0:
        cbs.append(BCRegCB(a.bc_demos, a.bc_reg, a.bc_reg_steps))
    model.learn(total_timesteps=a.timesteps, callback=cbs)
    final_rows = cb._do_eval()
    wall = time.time() - t0
    model.save(str(run_dir / 'model'))
    with open(run_dir / 'train.csv', 'w', newline='') as f:
        if cb.train_rows:
            w = csv.DictWriter(f, fieldnames=list(cb.train_rows[0].keys()))
            w.writeheader(); w.writerows(cb.train_rows)
    with open(run_dir / 'final_eval_episodes.csv', 'w', newline='') as f:
        keys = sorted({k for r in final_rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(final_rows)
    summ = dict(name=a.name, seed=a.seed, timesteps=model.num_timesteps, wallclock_s=round(wall, 1),
                train_wallclock_s=round(wall - cb.eval_time, 1),
                train_sps=round(model.num_timesteps / max(wall - cb.eval_time, 1e-9), 1),
                final={k: float(np.mean([r[k] for r in final_rows])) for k in final_rows[0]
                       if k not in ('episode', 'eval_seed') and not isinstance(final_rows[0][k], str)})
    (run_dir / 'summary.json').write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
