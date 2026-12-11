import glob
import json
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1]
runs = []
for f in sorted(glob.glob(f"win_{name}_*.jsonl")):
    rs = [json.loads(line) for line in open(f) if line.strip()]
    runs.append([r for r in rs if r["kind"] == "rs"])
# window: from when every run has started its 2nd rollout (warm-up done) to the earliest last rollout start
t0 = max(r[1]["t"] for r in runs); t1 = min(r[-1]["t"] for r in runs)
tot = 0; parts = []
for r in runs:
    w = [x for x in r if t0 <= x["t"] <= t1 + 1e-6]
    # rate over full iterations inside window; fall back to the span around it
    if len(w) < 2:
        w = [x for x in r if x["t"] >= t0 - 1e-6][:2]
    rate = (w[-1]["steps"] - w[0]["steps"]) / (w[-1]["t"] - w[0]["t"])
    tot += rate; parts.append(f'{r[0]["dev"]}/{r[0]["n_envs"]}:{rate:.0f}({len(w)-1}it)')
print(json.dumps({"config": name, "agg_fps": round(tot), "window_s": round(t1 - t0), "runs": " ".join(parts)}))
