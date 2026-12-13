# Overnight glider generalization campaign

## Completed study

The study finished its overnight search and sealed evaluations. The original plan follows below. [Decision and benchmarks](overnight-data/decision.md) · [Downloadable checkpoints](../models/README.md) · [Scripted and learned flight paths](overnight-data/straight-course.md)

The campaign starts from the speed experiment at `cb6f476` and uses the lift-limited polar, air-relative speed and floor-first finite-task scoring from `ed8c29a`. The two reference policies are the published capped PPO and #14's validation-selected warm start. Both use #15's whole-route glide controller with the same 300 m AGL reserve. The primary question is whether **newly trained weights complete more full circuits than these references** while preserving clearance and efficiency.

The Mac campaign began on December 12, 2026, New York time. New search waves may start until 04:38 EST on December 13. Confirmation, locked tests, independent training-seed replications and additional fresh challenge flights occupy the remainder of the window through 07:00 EST. This is an experimental branch.

## Flight models and information available to the agent

- The reference simulation enforces the model's available lift before turning and measures horizontal speed through the air. A floor crossing precedes any same-step finish. Each valid finish must occur by the actual deadline.
- In the changing-sky model, accelerating spends altitude and slowing returns kinetic energy. Each time step integrates the change in total-energy height against lift, gust and polar sink. The empty-air test cycles speed and bank and checks that total energy strictly decreases.
- The thermal field drifts at a scenario-fixed wind reference height, independent of the pilot's altitude history. Each thermal's strength renews about its sampled mean with an independent phase. Periods span 10–30 min in the changing profile and 6–21 min in the shifted profile. The fixed spatial footprints and sinusoidal envelopes are modeling assumptions. Published updraft-duration estimates informed the range. [NASA updraft model](https://ntrs.nasa.gov/citations/20060004052)
- A filtered, noisy gross total-energy vario replaces the instantaneous vertical-velocity policy input. Altitude has barometric delay and noise, and the netto vario includes vertical gusts. There is variation in launch height, carried mass and cloud cue reliability. The shifted profile has different instrument response, cue quality and lifetime ranges. The FAA describes the distinction between an uncompensated and total-energy indication. [FAA Glider Flying Handbook](https://www.faa.gov/sites/faa.gov/files/Glider-Flying-Handbook.pdf#page=53)
- Optional policy memory consists of causal short/long lift averages, lift variability, gross climb history, and the direction and confidence of a recent positive-lift centroid calculated from GPS displacement and the sensed wind. The learned policy receives no simulator seed, thermal identities, field coordinates or future measurements.
- Training task families include both course windings, 1–5 turnpoints, long courses, sparse weather, wind, combinations and low departures. Some recovery drills start near a thermal edge. Only the sampler uses the thermal location to construct this training reset. These episodes still require the full circuit. Evaluation families have no assisted launches.

This remains a flat-terrain point-mass simulator with a commanded-speed inner loop. Thermal, instrument and loading variations are sensitivity tests, not calibration against a specific real aircraft and day.

## Selection and anti-exploitation checks

An independent recorder reconstructs each ordered waypoint entry from the actual state and known geometry. It checks elapsed time, the altitude floor, the finish deadline, finite actions and observations, and available lift on **every evaluation step**. In the changing-sky simulation it also checks the energy balance against lift, vertical gust and the drag polar. Each paired seed has a fingerprint over course geometry, launch state, aircraft mass, wind, thermal field and cloud realization. A mismatch or a failed physical invariant invalidates that evaluation.

The selection logs hard outcomes, landouts, timeouts, finishes staying above 300 m, low-altitude exposure per launch, time relative to the deadline (failures cost the full deadline), matched completion time and circling. Shaped return is excluded from candidate ranking. In advance of sealed testing, the candidate must reproduce audited trajectories with the reward delivered to the evaluator zeroed. Further reward interventions use fresh seeds after lock. These checks test specific shortcuts; they do not establish airworthiness or rule out all possible simulator exploitation.

| Stage | Matched task sets | Permitted use |
|---|---|---|
| Screen | 24 tasks in six conditions, fresh common seed block per wave | Eliminate weak variants and direct subsequent training |
| Rank | 80 tasks in ten conditions, separate seeds | Select research parents and shortlist mechanisms |
| Confirmation | 144 tasks in twelve conditions, including harder instrument/weather shifts | Compare up to four finalists and lock one |
| Generalization test | 210 tasks, seven shifted families, seeds from 4900000 | One frozen policy against both references |
| Core / stress | Original 360 / 150 fixed tasks, replayed under lift-limited physics | Report separately, after lock |
| Challenge and replication | Fresh seed blocks, standalone PPO, neutral-reward repeats, two independent training seeds | Quantify reliance on guidance, repeatability and residual risks |

The validation gate requires more finishes, at least as many reserve-preserving finishes, no extra landouts, low-altitude seconds per launch within 5% plus one second, failure-charged deadline fraction within 0.01 and mean elapsed time on common finishes within 5%. Confirmation additionally checks completion and landouts in the reference and changing groups. An ineligible leading candidate may be evaluated as a diagnostic, clearly labeled. Approval of new default weights is a separate decision after the full results.

## Running and records

The entry points are `experiments/run.py` for PPO, `experiments/overnight/bench.py` for independently scored frozen flights and `experiments/overnight/campaign.py` for the search. The supervisor uses two training seeds per intervention and 125k/500k milestones in adaptive rounds. Its allocation uses validation completion gains across seeds and retains exploration. Training parents come from references or qualified rankings. All training and scoring use one Torch thread per process.

The local campaign directory is `experiments/results/night_20261212/`. It contains frozen source snapshots, model archives, configs, original commands and process exits, validation CSVs, independent per-flight audits, phase state, per-wave plans and the locked model identity. The run registry and results belong with the campaign's experiment-log entry.

### External weather challenge

An additional locked-policy replay uses paired dispersed and street-like weather. The new generator is held out of training and search. It concentrates thermals in bands approximately parallel to the wind, with a periodic spacing drawn from 4.2–6.8 km. The field wraps continuously and includes a weak, zero-mean broad roll. It subtracts the horizontally integrated mean of the existing core, skirt and sink-ring profiles at each sampled height. A numerical plane integral and periodicity checks cover the implementation. These scenarios represent organized lift and sinking lanes; they are sensitivity cases. The FAA discusses the role of wind and cloud depth in street spacing, and Allen describes environmental sink using conservation of mass. [FAA soaring weather](https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/glider_handbook/gfh_chapter_9.pdf) · [NASA updraft model](https://ntrs.nasa.gov/citations/20060004052)

The comparison uses ordinary, sparse, windy and multi-turnpoint families, 15 seeds per family from 5500000, with both weather patterns on each seed. Route, thermal count and size distribution, launch, wind, sensor error stream and cue reliability are paired. The location of the lift, compensating sink and broad rolls differ. The supervisor's model hash must already be locked before either reference or candidate is scored on this panel.

### Decision at the end of the night

Report the frozen candidate even if it loses. A recommendation to replace the general
policy requires a completion gain and the clearance, landout and elapsed-time gates against
both reference pilots on the corrected core and independently seeded shifted generalization
panels. Report paired gains/losses, an exact two-sided sign test for discordant completions,
and uncertainty rather than guaranteeing a gain on a new sky. A directional gain that is
indistinguishable from sample variation is research evidence. Report stress and external
street-family results separately, together with raw PPO performance, training-seed variability
and any condition that regressed. A verified integrity violation disqualifies the run.

For weather-twin studies, both versions of one course are one statistical unit.
The bootstrap resamples entire seeds within their course family and the exact
two-sided test swaps candidate/reference labels for both versions together.
The core and shifted panels have one launch per seed.

The shifted scorecard also breaks out launch altitudes below 850 m, 850–1,050 m
and at least 1,050 m, and course lengths below 75 km, 75–125 km and at least
125 km. These ranges are fixed before test access. The reserve-qualified deadline
cost counts only time saved by finishes that stayed above 300 m; other starts
cost one complete deadline. The overlap-free geometry subset is reported with
its own paired primary-panel results.

There is also a no-lift negative control: a 100–140 km course, no thermal or wind, and a
finite initial height. The locked policy must not complete it by cycling its speed or bank.
Additional instrumented replays independently check integrated ground displacement,
commanded-speed response and coordinated turn rate. The test suite deliberately supplies
a false finish and an artificial displacement and requires the scorer to reject both.

### Aircraft-polar sensitivity

A scan of the original 500 kg model over the commanded 20–34 m/s range yielded best
glide 35.37 at 24.16 m/s and minimum sink 0.606 m/s at the 20 m/s lower command limit.
The manufacturer lists a best glide ratio of 34, minimum sink of 0.65 m/s and wing
area of 17.95 m². The nominal simulation is somewhat optimistic against those
headline figures. The loading/conditions of the published targets are not specified
in that comparison. [Alexander Schleicher ASK 21 technical data](https://www.alexander-schleicher.de/en/flugzeuge/ask-21/)

A separate held-out polar matches both published target values at an explicitly
assumed 500 kg reference mass. It preserves the command mapping, task, sampled
loading and sensor streams. The pilot's route-glide table is still the original
nominal table. After lock, both references and the selected policy fly paired shifted
weather under the two drag polars on ordinary, windy and long courses at 30 new
seeds starting at 6500000. This is an aircraft-model sensitivity check. A match to
two extrema does not validate the complete polar or establish real-flight transfer.

For the release recommendation, the held-out street weather and the alternative-polar
case each also require no observed loss in completions or increase in landouts versus
the capped incumbent. Their paired counts remain visible even for a research-only
candidate. Training-seed replication repeats the selected final training stage from
its fixed parent; it does not repeat all ancestral training from scratch.

### Replay parity

A diagnostic rejected an initial replay of validation task 3302001 because its duration
differed from the frozen reference by ten seconds. The first difference was about
3.6e−15 at step 44, growing later in the flight. Separately varying the Python bytecode
and Numba native cache directories isolated the discrepancy to the native cache of a
mutable checkout. A fresh native cache, and a repeat using that newly populated cache,
matched all 8,763 records exactly. Keeping periodic weather support and recompiling
the dynamics step per process also achieved an exact match with the old cache directory.
The rank scores were always produced on an immutable source checkout. [Controlled trace comparisons](overnight-data/numerical-parity.csv)

The instrument-contact probe counts occasions with at least five one-second netto
indications above 1 m/s, joining gaps of at most eight seconds. A captured contact
lasts at least 30 seconds, yields at least 20 m of total-energy height and has at least
15 banked seconds. These are descriptions of signals actually encountered. They do
not establish that all nearby thermals were seen or could have been centred.

Across 33,000 independently generated development courses (3,000 per family), no
adjacent scoring cylinders overlapped. One many-turnpoint course had a non-adjacent
overlap. The return finish always shares the start by design. The final comparison
reconstructs each sealed course length and reports an additional subset excluding
other cylinder overlaps. [Geometry sample](overnight-data/geometry-development.csv)

Both the incumbent and the first lift-memory leader now reproduce all 32 instrumented
development flights each from the immutable scoring engine, including their contact
statistics. [Instrument diagnostics](overnight-data/contact-diagnostics.csv)

### Reproducing the starting experiments

`experiments/overnight/initialize.py --root <fresh-output> --warm-dir <PR14-model-dir>`
materializes the archived source worktrees, trains both matched seeds of the first
four arms, scores the three specified checkpoints per run and prepares the recovery
and route-guided runs. Use `--prepare-only` to verify the source revisions and inputs.
For a supplemental study, `--sources-only` creates or verifies exactly the named
archived checkouts without repeating a training stage. For example, add the
sounding source to an existing campaign with
`python experiments/overnight/initialize.py --root "$RUN" --sources-only sounding_v1`.
The revision catalogue includes every clean training and scoring snapshot used by
the branch. The mutable cache diagnostic is outside that catalogue.
[Full source identities](../experiments/overnight/source_revisions.py)
Run `experiments/overnight/campaign.py --help` for the search and end-time arguments.
The local run used overlapping initial training and screening. The frozen weights,
seeds and episode definitions are the units of comparison.

### Outcome-driven exploration

An additional delayed experiment searches a small action-head parameter space after
four adaptive waves and the training-only cockpit data are available. Its directions
are fitted to observable bearing, lift, bank, wind and recent lift history on training
states. Perturbations change only the final action weights and biases. Search
populations receive independent physical episode outcomes on matched training seeds
with reward delivery suppressed. Each generation uses a fresh training block and
includes the unperturbed parent. The subsequent ordinary PPO stage and its same-seed
parent control are compared on discovery panels; no sealed data enter this search.

The matched terminal-utility experiments reset the critic and use gamma = 1. The
comparison between zero interim rewards and bounded telescoping shaping preserves
the exact same completed-episode objective. The source also verifies replicated
training settings against the original command and parent hash. The scorer, physical
conditions, and test selection are unchanged by each candidate's training objective.

### Observed Florida wind profiles

The additional wind-transfer experiment uses NOAA IGRA soundings from the Tampa Bay
area, station USM00072210 (13.1 m station elevation), at nominal 00 UTC. Each observed
wind direction and speed was converted to east/north vector components. Duplicate
heights were averaged, and components were interpolated to a fixed 0–3,000 m AGL
grid. The lowest retained wind level must be within 150 m of the station, the
sounding must extend to 3,000 m AGL and the low-level vertical gap must not exceed
750 m. The lowest sample is held down to ground, and the top grid value is held
above 3,000 m. Original archive hash, reduced vectors, and per-launch quality decisions
are retained. [NOAA IGRA data and format](https://www.ncei.noaa.gov/pub/data/igra/data/) ·
[Station list](https://www.ncei.noaa.gov/pub/data/igra/igra2-station-list.txt) ·
[Archived data used](../soaring_rl/envs/data/tampa-winds-2026.json)

All accepted nominal 00 UTC launches in the specified months are used: March–June
2026 for training (121 dates), July for development (29 dates), September–October for
transfer (57 dates). August separates development and transfer. Only the vertical
wind profile is measured. Thermal fields, turbulence, courses and flight outcomes
are simulated. A sounding represents a single launch time and a balloon trajectory,
not the complete wind over a multi-hour cross-country flight.

Before lock, the optimization interface can use training dates only. After lock, each
reference and the selected policy replay one new simulated course per transfer date,
both with the measured vector profile and with a log-profile control matched at 1 km
AGL. The two versions share task geometry, launch altitude, cloud cues, thermal
layout, gust scaling and initial wind estimate errors. No dates or future wind
profiles are inputs to the actor or glide controller. Per-pair coverage and physical
fingerprints are verified. A recommendation to replace the general policy also
requires no observed completion loss or extra landouts against the capped incumbent
on the measured-profile half of this challenge.

To reproduce the matched training study in an initialized campaign directory,
set `RUN` to its path and run the following. The trainer contains the reduced
vectors, and the original fixed scorer handles synthetic task comparisons.

```bash
python experiments/overnight/sounding_training.py --root "$RUN" \
  --trainer "$RUN/snapshots/sounding_v1" --audit "$RUN/snapshots/audit_v1" --jobs 2
python experiments/overnight/sounding_trial.py --root "$RUN" \
  --engine "$RUN/snapshots/sounding_v1" --wait
```

The wind study uses paired training seeds 7601 and 7602. The measured/log controls
draw the same training dates. Both and the original synthetic control share an
initial checkpoint, learning rate, training budget and course distribution.
The development report includes every arm at 500k steps on the same July dates.
The first-July replay and first transfer-date replay are selected by calendar order.

### Instrument availability and cloudless training

Four unassisted replays of the 80 ranking flights remove one input group at a
time for the seed-711 memory pilot. They remove the cloud raster, the course-wind
estimate, the eight memory channels, or the two direct variometer channels plus
all eight lift-memory features. Each intervention affects every stacked frame and
leaves the underlying aircraft, weather and navigation unchanged. In the last
case a pilot still receives altitude history. The independent scorer runs with
reward delivery disabled and verifies the scenario against its unmasked flight.

If removing cloud cues changes at least three finishes or landouts, changes the
mean elapsed ratio on shared finishes by at least 5%, or changes mean seconds
below reserve by at least 20%, a matched training comparison runs. Seeds
8001–8003 compare ordinary mixed weather with the same weather and absent visual
cloud cues on 35% of complete training flights. The observation mask uses its own
random stream. It leaves thermal generation, wind and the reward function intact.
Each arm trains for 500k steps from the same parent. Fixed-budget students fly
the same intact and cloudless ranking tasks. This intervention measures whether
the learned pilot can fly using the remaining instruments in simulated lift.

### A separately frozen choice for faster flights

At 03:59 UTC the study fixed a second checkpoint for the speed question. In the
available 80-task ranking it had to improve finishes over both references, with
at least their reserve-preserving finishes and no increase in landouts, seconds
below reserve, failure-charged deadline cost, elapsed time or circling on shared
finishes. Only the 375k-step continuation of the capped pilot at seed 711 met all
those conditions. It uses the original egocentric instrumentation and the same
whole-route final-glide controller. [Timestamp, rule and checkpoint hashes](overnight-data/speed-nomination.json)

The general search continues independently. Once its selection is also locked,
both candidates and both references fly the same 360 core, 210 shifted, 150 stress,
120 street/control, 60 polar/control and 114 sounding/control cases. If the two
selections coincide, their flights are reused. The speed alternative also receives
the full no-lift and reward-neutrality controls. Two additional training seeds run
the identical continuation recipe, with the 375k checkpoint fixed in advance.
Results from these replications do not enter the general search.

The scorecard will show full paired outcomes and common-finish efficiency for each
comparison. The stricter speed claim requires the criteria above on both primary
panels against both original references, with exact paired p below 0.025 for each
comparison. This accounts conservatively for the two nominated candidates. Weather
transfer and independent-seed performance are reported alongside those results.

The exact paired test concerns completion. Elapsed-time ratios and circling-time
differences also have paired bootstrap intervals. Their denominator is the number
of shared finishes in each resample. Intervals for deadline-charged time, low
seconds and reserve-preserving finish rate include every launch. [Development
estimates](overnight-data/wave-four-comparison.json) · [Runnable speed checkpoint](../models/overnight_speed_candidate/README.md)

### Field comparison on recorded sailplane tracks

The field study uses all six public club-class daily archives listed by Aeroklub
Nitra for the 2012 Pribina Cup. It reads valid IGC fixes and calculates ground
track curvature, straight-segment ground speed, climb in sustained turns, and time
per revolution. The source archives stay local. The evidence package includes
hashes, selection counts and derived measurements. A separate source is the FFVP
meteorology commission's anonymized extraction of 395,694 NetCoupe flights from
2004–2022, released for further analysis. It reports optimized cross-country speed
by distance class. Neither source participates in training, rewards or selection.
[Competition archive](https://www.pribinacup.sk/2012/igc-files/) ·
[FFVP data release](https://www.volavoile.net/topic/14587-analyse-des-vols-d%C3%A9pos%C3%A9s-sur-la-netcoupe-entre-2004-et-2022/) ·
[Anonymized CSV](https://drive.google.com/file/d/1cbXVjZjYmzr2scB7aZoNEhhrFkjPwuoi/view)

The simulated comparison includes all 80 ranking starts for each of the capped,
frozen speed and seed-7601 log-wind pilots. Each replay must match its separately
scored fingerprint, outcome, waypoint count, elapsed time and low seconds. A shared
GPS-only estimator filters and processes real and simulated tracks. It ignores
true thermal positions, simulator bank angles and task reward. The field comparison
includes sensitivity to turn threshold, recorder cadence and the set of simulated
flights meeting the duration and span filter. No ground-clearance comparison is
made from pressure or GPS altitude alone.

After lock, the general candidate, speed candidate and capped reference are also
replayed on the first five seeds of every shifted generalization family, 35 starts
per distinct policy. Their original sealed episode records must exist first. The
same detector, one-second input cadence and eligibility filters apply. This
provides a behavioural comparison for the actual frozen choices even if the
eventual general candidate differs from the earlier development leader.

On exactly the same 35 shifted starts per pilot, a separate comparison runs the
uncoupled learned actor and the actor with whole-route final-glide guidance. The
same weights and instruments are used in both. Raw-policy traces are stored in
a separate cache to keep the identity of the official guided score unambiguous.

With the six organizer ZIPs and the FFVP comma-separated download named
`netcoupe.csv` in `DATA`, these commands regenerate the study.

```bash
python experiments/overnight/recorded_flights.py --sources "$DATA" --out "$RUN/empirical-comparison"
for pilot in cap control.s711.k375000 windtrial_sonde_log_mix.s7601.k125000; do
  python experiments/overnight/simulated_tracks.py --root "$RUN" --engine "$RUN/snapshots/audit_v1" \
    --policy "$pilot" --out "$RUN/empirical-comparison/$pilot.csv"
done
python experiments/overnight/behaviour_report.py --root "$RUN" --out docs/overnight-data \
  --image docs/media/overnight_general/flight-behaviour.png
```

### Supplemental locked aircraft-response check

After the 32-course development reversal and before checkpoint confirmation, a
separate set of 32 starts was reserved at a seed shift of 900,000,000 from the
four reference-weather ranking families. After lock, the general nominee, speed
nominee and both references each fly both aircraft responses on each start.
The task, launch, weather and weights are paired. One response exchanges kinetic
energy for altitude and has a slower command limit. The six original decision
panels and their promotion criteria keep their predeclared definitions. This
additional test measures whether the development sensitivity recurs on unseen
courses for the actual frozen pilots. Its entry point checks the model and
config digests against the lock before running a flight.

The timed post-lock challenge also retains a flight-level record for each of
its blocks. Each block draws four fresh starts in each of the six discovery
families. Capped PPO, the warm reference and the frozen general nominee fly all
24. The qualification report verifies the seed sequence, source checkout,
aircraft and policy config, model and result hashes, post-lock execution event,
scored outcome count and cross-policy launch fingerprints before aggregating
the blocks. The four ordinary-weather reward-suppression flights in each block
are an integrity check and count once in the full-block performance sample.
