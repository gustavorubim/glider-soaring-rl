#!/usr/bin/env python3
"""Save scripted-pilot demonstrations (training seeds 0..N-1) to an npz for --bc-reg."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pretrain_demos import collect  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--episodes', type=int, default=200)
p.add_argument('--frame-stack', type=int, default=4); p.add_argument('--level', default='easy')
a = p.parse_args(); a.gamma = 0.995
ns = SimpleNamespace(level=a.level, obs='ego', frame_stack=a.frame_stack, reward_mode='energy', energy_ld=20.0,
                     finish_bonus=300.0, finish_time_bonus=0.0, crash_penalty=100.0)
X, U, G, oc = collect(a, ns)
np.savez_compressed(a.out, X=X, U=U)
print(len(X), oc.count('finished'))
