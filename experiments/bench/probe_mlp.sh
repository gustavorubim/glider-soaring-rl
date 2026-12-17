#!/bin/bash
# concurrency probe for experiments/run.py (MLP PPO, 1 thread, DummyVecEnv)
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/Scripts/python.exe
for N in $@; do
  for i in $(seq 1 $N); do
    $PY experiments/run.py --name probe_$N --seed $i --out "$PROBE_OUT" --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map \
      --energy-ld 34 --init-model models/cloud_map_agent/model.zip --level curr --eval-level test:boss \
      --lr 1e-4 --n-steps 2048 --n-epochs 10 --clip-range 0.2 --timesteps 49152 --eval-every 10000000 --eval-episodes 1 \
      --eval-seed-base 25000 > "$PROBE_OUT/log_${N}_$i.txt" 2>&1 &
  done
  wait
  $PY -c "import json,glob,sys; v=[json.load(open(f))['train_sps'] for f in glob.glob(sys.argv[1]+'/probe_'+sys.argv[2]+'/seed*/summary.json')]; print('N='+sys.argv[2], len(v), 'runs, per-run', [round(x) for x in v], 'total', round(sum(v)))" "$PROBE_OUT" $N
done
