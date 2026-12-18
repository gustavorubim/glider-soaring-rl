# Methods and reproduction

Read the [design](design.md) and [cloud study methods](../routes/reproduction.md) first.
The parent revision is `e915695`. All three options use the same corrected World aircraft,
simulated cloud camera, field guard, centre finder and frozen Core policy. Their point forecasts
start and finish at the original five Predictive checkpoints. Core's 10-second decisions,
switches between cruise and circling, and speed commands remain intact. In cruise the three
options only modify track when an eligible proposal is possible.

## Build and score

Use the [World setup](../../../models/world/README.md), CUDA and the ignored parent research
outputs. The four non-release Core weights, all five original Predictive weights, the 30
validation controls and weather archives are prerequisites to reproducing the locked scores.
The first 20 controls come from `experiments/results/world/visual/val`, the remaining ten
from `experiments/results/world/routes/val`. The previous [receipts](../routes/val.json)
must match. The clock, batch shape and accelerator can affect trajectories.
Only the scorecards, diagnostics, plots, test lock and demo receipts are needed to read the report.

The commands below describe a new study directory before results exist. The published lock
prevents repeating validation or changing the nominee in place. The weather builder also
refuses to overwrite an archive. The download uses the public HRRR Zarr bucket and the archive
dependencies in `experiments/results/flight-archive/deps`.

```powershell
$env:PYTHONPATH = '.;experiments'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '3'
$env:OMP_WAIT_POLICY = 'PASSIVE'
$env:KMP_BLOCKTIME = '0'
New-Item -ItemType Directory -Force docs/world/trust
python experiments/world_trust_weather.py
python experiments/world_trust_collect.py
python experiments/world_trust_fit.py
python experiments/world_trust.py
python experiments/world_trust_report.py validation
python experiments/world_trust_report.py freeze
python experiments/world_trust_report.py verify
python experiments/world_trust.py --confirm
python experiments/world_trust_report.py confirmation
python experiments/world_trust_media.py examples
python experiments/world_trust_media.py comparison
```

Collection and both scoring runs use five workers, one per training seed. Append
`--workers 5 --worker i` for each i from 0 through 4. Per-flight results are written
atomically and reused on restart. Keep 1,536 concurrent aircraft per worker and one
PyTorch thread. The fit runs seeds sequentially on an RTX 4070. The two small decision
heads run on the CPU during flight. Core and its lift forecast run on CUDA.

## Training

* Run 512 ten-second steps on 1,024 Core aircraft per seed using the explicit World safe
  reward and the previous study's training weather and camera mix. These are trajectories
  for supervised training. There are no new policy gradient updates. The simulator base
  seed is 11,000,000,000 + 10,000,000 × parent seed. Sample up to 160 eligible decisions
  on two ticks of each three with NumPy seed 3020 + parent seed.
* At each decision retain the cockpit, proposed cruise heading, observed sector occupancy
  and age, arrival times and Predictive outputs. Use the previous study's simulator-based
  labels along all seven straight tracks, sampled every 500 m out to 4 km. These labels
  use nominal sink and local advection. They are approximations and only available to
  the fitting code. At inference each aid receives the same delayed noisy camera
  detections and instrument readings as Predictive.
* Hold out dates whose integer YYYYMMDD is divisible by five. The frozen parent pilots
  have trained on the same climate. Use torch seed 4040 + parent seed, a single 24-unit
  SiLU hidden layer for each head and 12 AdamW epochs. The learning rate is 0.003 for
  nine epochs and 0.0006 for three. Use the last update, with minibatches of 512
  proposals for Confidence and 4,096 tracks for Risk.

### Confidence

Predictive combines mean vertical air speed with 1.5 times the probability of exceeding
1 m/s at each point. It adds 0.45 times the peak to the track mean and subtracts
detour and disagreement costs. For the winning bin and the bin nearest Core, replace the
predicted lift and probability with future simulated lift and its observed exceedance
indicator to construct a training target. Regress the difference in these utilities on
track summaries, ETA, reported height and netto, forecast, wind, age, coverage, score gap
and heading geometry. Train only on proposals that differ from Core's nearest bin.
Accept a change if its estimated incremental utility is positive. Otherwise keep Core.

### Online

Each pilot fits a prior slope for 1 km lift from fresh frames on training dates.
The online update checks one old prediction per tick at most. It compares estimated GPS
position to the seven stored points at the central ray's ETA, rounded to a ten-second tick.
Discard points farther than 210 m. Use the closest valid one with the current ten-second
netto reading. Subtract the training forecast mean and clip forecasts to ±1.5 m/s
and readings to ±3 m/s. Discount cross-products and sums of squares by 0.973 per tick,
then update a regression slope with a ridge penalty toward the prior. Bound the result
to [0, 1.25] and scale the predicted benefit before subtracting costs. The issue queue
and evidence reset at flight end. A missing frame produces no new proposal. This model
can adapt only to lift along the flown path, so it has selection bias.

### Risk

Estimate the conditional 20th percentile of mean air motion along each track with
quantile loss. Use the gap between forecast mean and estimated lower tail as a spread
penalty. Increase its weight below 1,050 m above ground. Approximate the downside height
change over 4 km from lower-tail air motion times ETA less 4 km divided by best glide.
Penalize shortfalls below the 300 m reserve and below 200 m projected arrival at the best
of the three reported fields. For each field start with the cockpit arrival estimate
and adjust for the change in distance using 70% of best glide. This short-horizon
approximation ignores intervening terrain and future flight manoeuvres.

### Execution and interpretation

All three use Predictive's continuous gain on the resulting score difference, capped at
0.85 with the heading adjustment before scaling limited to ±0.36 radians. The small
network outputs are processed in NumPy. Counters record changes above 0.001 radians
from Predictive's proposal on each candidate's own trajectory. These are behavioural
diagnostics. Only paired full-flight outcomes compare different pilots. Speed and
circling are paired on common finishes. Rates for the 300 m reserve count all starts.
A field cutoff at 200 m is a simulator outcome, with no real landing model.

The six confirmation regions were seen in previous studies. The fresh dates lie between
those in the earlier 2019 archive and are shifted by five or seven days at each site.
They test new date and task combinations within a familiar climate. Adjacent dates in
other regions can share weather. The paired bootstrap clusters by region-day and training
seed. It does not quantify transfer to a real camera or aircraft.
