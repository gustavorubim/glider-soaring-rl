#!/usr/bin/env python3
"""Warm-start an MLP PPO policy by imitating a scripted thermalling pilot.

The pilot cruises toward the next turnpoint and, when it flies into lift above a
threshold, circles at a fixed bank until the climb weakens or it is high enough. It
finishes most easy tasks, so it gives PPO a starting policy that already thermals.

Demos use training seeds (0..N-1); evaluation uses 10000+, so there is no overlap.
Writes <out>/model.zip (actor fit by MSE on the pilot's actions, critic fit on the
discounted energy-reward returns) and <out>/demo_stats.json.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run as R  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402


class ThermalPilot:
    def __init__(self, lift_on=0.8, ceiling=1600.0, bank=0.6, pitch=-0.6, max_climb=400):
        self.lift_on, self.ceiling, self.bank, self.pitch, self.max_climb = lift_on, ceiling, bank, pitch, max_climb
        self.reset()

    def reset(self):
        self.mode, self.t, self.weak, self.cool, self.dir = 'cruise', 0, 0, 0, 1.0

    def act(self, env):
        s = env.state; nav = env.task.get_nav_info(s.x, s.y); lift = env.sensed_lift
        diff = ((nav['bearing_to_wp'] - s.heading + np.pi) % (2 * np.pi)) - np.pi
        self.cool -= 1
        if self.mode == 'cruise' and self.cool <= 0 and lift > self.lift_on and s.alt < self.ceiling - 200:
            self.mode, self.t, self.weak = 'climb', 0, 0
            self.dir = 1.0 if diff >= 0 else -1.0  # turn toward the course side
        if self.mode == 'climb':
            self.t += 1; self.weak = self.weak + 1 if s.vz < 0.3 else 0
            if s.alt > self.ceiling or self.t > self.max_climb or (self.t > 30 and self.weak > 15):
                self.mode, self.cool = 'cruise', 60
            else:
                return np.array([self.dir * self.bank, self.pitch], np.float32)
        return np.array([float(np.clip(diff * 1.2, -0.5, 0.5)), 0.0 if s.alt > 600 else -0.4], np.float32)


def collect(a, ns):
    vec = R.make_vec(ns, 1, None); env = R.base_env(vec); pilot = ThermalPilot(lift_on=a.lift_on, ceiling=a.ceiling, max_climb=a.max_climb)
    X, U, G, outcomes = [], [], [], []
    for ep in range(a.episodes):
        vec.seed(ep); obs = vec.reset(); pilot.reset(); rews = []
        while True:
            act = pilot.act(env)
            X.append(obs[0].copy()); U.append(act)
            obs, r, done, info = vec.step(act[None]); rews.append(float(r[0]))
            if done[0]:
                break
        g, ret = 0.0, []
        for r in reversed(rews):
            g = r + a.gamma * g; ret.append(g)
        G.extend(reversed(ret))
        outcomes.append('finished' if info[0]['task_finished'] else 'other')
    vec.close()
    return np.array(X, np.float32), np.array(U, np.float32), np.array(G, np.float32), outcomes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True); p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--level', default='easy'); p.add_argument('--frame-stack', type=int, default=4)
    p.add_argument('--net', default='256,256'); p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--gamma', type=float, default=0.99); p.add_argument('--log-std', type=float, default=-1.0)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--ceiling', type=float, default=1600.0); p.add_argument('--lift-on', type=float, default=0.8)
    p.add_argument('--max-climb', type=int, default=400)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    ns = SimpleNamespace(level=a.level, obs='ego', frame_stack=a.frame_stack, reward_mode='energy', energy_ld=20.0,
                         finish_bonus=300.0, finish_time_bonus=0.0, crash_penalty=100.0)
    X, U, G, oc = collect(a, ns)
    print(f'demos: {len(X)} steps, finished {oc.count("finished")}/{len(oc)}', flush=True)
    vec = R.make_vec(ns, 1, None); net = [int(x) for x in a.net.split(',')]
    model = PPO('MlpPolicy', vec, seed=a.seed, device='cpu', policy_kwargs=dict(net_arch=dict(pi=net, vf=net)))
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    Xt, Ut, Gt = torch.tensor(X), torch.tensor(U), torch.tensor(G)
    gs = Gt.std().clamp(min=1.0)
    n = len(Xt)
    for ep in range(a.epochs):
        perm = torch.randperm(n); la = lv = 0.0
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            feats = pol.extract_features(Xt[idx], pol.pi_features_extractor)
            lat_pi, lat_vf = pol.mlp_extractor(feats)
            mean = pol.action_net(lat_pi); v = pol.value_net(lat_vf).squeeze(-1)
            loss_a = ((mean - Ut[idx]) ** 2).mean(); loss_v = (((v - Gt[idx]) / gs) ** 2).mean()
            opt.zero_grad(); (loss_a + 0.5 * loss_v).backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5); opt.step()
            la += loss_a.item() * len(idx); lv += loss_v.item() * len(idx)
        print(f'epoch {ep} actor_mse={la / n:.4f} value_mse_scaled={lv / n:.4f}', flush=True)
    with torch.no_grad():
        pol.log_std.fill_(a.log_std)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / 'model'))
    (out / 'demo_stats.json').write_text(json.dumps(dict(steps=len(X), episodes=len(oc), finished=oc.count('finished'),
                                                         actor_mse=la / n, args=vars(a)), indent=2))
    vec.close()


if __name__ == '__main__':
    main()
