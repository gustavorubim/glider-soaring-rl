#!/usr/bin/env python3
"""A tiny file-based job queue, so the machine keeps training while new experiments are queued.

Each job is a shell command in <queue>/pending/<order>_<name>.sh. The runner keeps --slots jobs
running, oldest name first; a job moves to running/ and then done/ (or failed/), with its output in
logs/<name>.txt. Drop new .sh files into pending/ at any time. Create <queue>/STOP to drain and exit.

  python experiments/jobq.py --queue experiments/results/overnight/queue --slots 6
"""
import argparse
import subprocess
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--queue', required=True)
    p.add_argument('--slots', type=int, default=6)
    p.add_argument('--bash', default='bash')
    p.add_argument('--external', nargs='*', default=[], help='run folders started outside the queue; each one without summary.json takes a slot')
    a = p.parse_args()
    q = Path(a.queue)
    for d in ('pending', 'running', 'done', 'failed', 'logs'):
        (q / d).mkdir(parents=True, exist_ok=True)
    for f in (q / 'running').glob('*.sh'):      # jobs interrupted by a previous runner go back in line
        f.rename(q / 'pending' / f.name)
    running = {}
    while True:
        for name, (proc, f) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                f.rename(q / ('done' if rc == 0 else 'failed') / f.name)
                print(f'{time.strftime("%H:%M:%S")} {"done" if rc == 0 else f"FAILED rc={rc}"} {name}', flush=True)
                del running[name]
        stopping = (q / 'STOP').exists()
        if stopping and not running:
            break
        ext = sum(1 for d in a.external if not (Path(d) / 'summary.json').exists())
        while not stopping and len(running) + ext < a.slots:
            pend = sorted((q / 'pending').glob('*.sh'))
            if not pend:
                break
            f = pend[0].rename(q / 'running' / pend[0].name)
            log = open(q / 'logs' / (f.stem + '.txt'), 'w')
            running[f.stem] = (subprocess.Popen([a.bash, str(f)], stdout=log, stderr=subprocess.STDOUT), f)
            print(f'{time.strftime("%H:%M:%S")} start {f.stem}', flush=True)
        time.sleep(15)


if __name__ == '__main__':
    main()
