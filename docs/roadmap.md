# Roadmap: a glider pilot that flies well on what a real pilot can see

Written 15 December 2026, after a review of every agent, input, reward, dataset and simulator
in this repository. It replaces the build order in the
[pilot realism plan](pilot-realism/README.md), whose input and replay designs we still use.

**December 18 programme** · [Four-day research plan for December 19–23](world/december/README.md).
The proposal prioritizes a pilot that flies on instruments and delayed weather alone.
The [experiment protocol](world/december/protocol.md) covers evidence, branching and stop conditions.
The [parallel execution proposal](world/december/parallel.md) separates development, scoring,
review and progress updates. Execution awaits the user's trigger.

## Status, 15 December 2026

All six steps have been built and the locked test is scored. [Results](world/README.md). Three of the five targets are
not fully met. The sections after this one are the original plan.

| Step | State |
|---|---|
| 1. Training faults | **Done.** Correcting the old reward did not improve Cockpit or Strategic |
| 2. Honest inputs | **Done.** 215 inputs, with a test that hidden state cannot reach them |
| 3. Trustworthy test | **Done.** 2026 days and Kansas were locked, opened once, and are now used up |
| 4. Realistic simulator | **Mostly.** Climb rate, speed and glides are close to real logs. Climbs last 15 to 35% too long. No ridge or wave lift |
| 5. Learn from data | **Partly.** The lift map beats a forecast-only map slightly but does not help the pilot. It has not been scored on real logs, and copying a teacher was not tested on its own |
| 6. RL | **Done, below target.** 74.0% finished (target 80%), 68.8% above 300 m (target 75%). Beats the conventional pilot in every condition |

| Experiment | Answer |
|---|---|
| E1 reward fault | No measurable harm found |
| E2 weather inputs | Forecast and lift map add about a point at most. Terrain and sun were not tested apart from the lift map |
| E3 memory | No gain. Notes of past climbs, a recurrent network and three transformers [all failed](world/sensing/README.md#5-memory) at one budget (16 December) |
| E4 decision rate | 10 s. Deciding every 20 s loses 6 points and every 5 s gains nothing |
| E5 reward | The long-horizon reward that favours finishing and reserve, by 2 to 4 points |
| E6 extra predictions | No help |
| E7 supervised start | Essential: 17 points better than starting from scratch |
| E8 critic sees the truth | Helps by 2 to 3 points |
| E9 PPO or SAC | PPO. SAC was unstable and probably under-tuned |
| E10 transfer | Good to a new region and glider. Poor to an altered simulator |

**Update, 17 December.** A small network that finds the thermal's centre [passed a sealed test](world/sensing/README.md): 77.5% finished against 75.0% for the previous
default and 58.4% for the conventional pilot, and 10.8 points more than the previous default in very rough air. Both first targets are closer but still missed (77.5% of 80%, and 70.4% of 75% above 300 m).

**What I would do next**, in order:

1. **Check the gust model against recordings.** Published measurements put real turbulence between our normal and rough settings, and the size of the new gain depends on it.
2. **Finish the centring.** Circling around the true centre gains 18.8 points in very rough air with an unchanged pilot, and the network gains 7.4 of them. Train it on large-eddy skies too.
3. **Sense lift nearby.** True lift within 5 km is worth 15 points, and half of that is gone after five minutes. Test a simulated camera that sees nearby clouds, with honest errors.
4. **Replay real flights** through the pilot's inputs, and fix the climbs that last too long.
5. **Lock a new test** before choosing another pilot. The sealed 2022 days are used up.

**The list from 15 December**, for reference:

1. **Find better information about lift.** Being shown the true lift adds 5 points, and this is the only change that clearly did. Candidates are
   other gliders' climbs (FLARM or Open Glider Network) and a camera looking at the clouds. *Three other gliders' climbs did not help.*
2. **Train across a wider range of skies,** to fix the altered simulator. This was the weakest result. *A short version is done:
   it [gained about a point](world/robustness/README.md) on the altered simulator, and the 2022 days that confirmed it are now used up.
   Most of that simulator's difficulty is [turbulence](world/frontier/README.md), so check the gust model against recordings first.*
3. **Replay real flights** through the pilot's inputs, and fix the climbs that last too long.
4. **Lock a new test** before choosing another pilot.

## The goal

Train an agent with reinforcement learning that soars cross-country well in most conditions
an ordinary glider pilot would fly in. It may use only what that pilot has: the cockpit
instruments, plus weather data pulled over a satellite internet link. It is never told where
the thermals are. It has to work that out.

The end goal covers the US and Europe, several gliders, and flat, hilly and mountain flying. We get
there in stages: flat Florida first, because that's where our data is, then wider.

**Priority now: the right inputs and strong flying performance.** Deployment is a later project.
It only sets limits we should not design ourselves out of:

- A decision every 1 to 10 seconds is enough.
- The network should fit a Raspberry Pi 5, possibly with a Google Coral. Today's pilot has
  about 247,000 weights, so size is not a concern yet.
- It would advise a human pilot through something like XCSoar.

## Where we stand

**We have a good base, but today's scores don't measure the goal.** Five problems come first.

1. **The pilots see something no real pilot can.** Their 7 × 7 cloud picture is drawn from the
   simulator's true thermal positions, with some noise. I blanked it on 120 matched flights:

   | Pilot | Finishes with the picture | Without it |
   |---|---:|---:|
   | Autonomous | 88/120 | 56/120 |
   | Cockpit | 87/120 | 45/120 |

   These pilots were trained with the picture, so this shows how much they lean on it. It isn't a
   fair score for a pilot trained without it. In the [cockpit study](cockpit-study/README.md),
   pilots given more training on instruments alone finished 122 to 131 of 360, against 192 with the picture.

   The variometer is also too good. It reads the simulator's true air movement with a short lag and a
   little noise. A real one works it out from total energy and the glider's polar, with their errors.

2. **Recent training used an old reward by mistake.** The day, season, horizon, stride, altair and
   relay training skies never set the reward options, so they fell back to the first version. That
   version values height at a 20:1 glide, though the glider manages about 34:1, and it ignores wind.
   Our [own log](../experiments/EXPERIMENTS.md) records it as a losing setup, because plain
   gliding earns reward. It trained Cockpit SAC, Strategic PPO and Mixed PPO. The size of the
   damage is unknown. Verdicts from those studies, good or bad, need a rerun.

3. **The simulator disagrees with real flights.** At one Florida site in March, contest pilots
   climbed for 129 s at a time and averaged 34.5 m/s over the ground. The
   [fitted simulator](realism/README.md) gave 203 s and 23.1 m/s. Some of that gap may come from
   different gliders and pilots. Simulated speed is capped at 122 km/h.

4. **No real flight data reaches any packaged pilot as training examples.** The original imitation
   model used 348 real flights. Its labels are computed from its own inputs, its "waypoint" is
   where the pilot went 5 minutes later, and it never learned to thermal.

5. **The pilots ignore some inputs a human would use.** Turning the MacCready setting from 0 to 3 m/s
   should raise cruise speed by 10.6 m/s. The [tested pilot](cockpit-study/README.md) changed its speed by 0.06 m/s.

### How the best current pilots do

| Condition | Result | Source |
|---|---|---|
| Forecast-sized tasks on days judged flyable | 59–67% finish, 42–47% stay above 300 m | [Relay study](relay/README.md) |
| Dense thermals | 17/30 | [Gallery flights](full-pilot/gallery.csv), Autonomous |
| Moderate / sparse thermals | 4/30 and 1/30 | same |
| 4 m/s surface wind | 5/30 | same |
| Lift fading late in the day, 60 km | 1/22 at best | [Venture study](venture/README.md) |
| Several simulator changes at once | 9% at best | [Altair study](altair/README.md) |

In the relay study, at least one of eight pilots finished 47 of the 48 tasks. So most failures look
like flying mistakes or luck, not impossible tasks.

## All the gaps

Order matters: the top of each list hurts most.

### Inputs

| Gap | What to do |
|---|---|
| Cloud picture comes from simulator truth | Remove it. Replace it with a satellite-like image: coarse, delayed, often missing, and unable to show which clouds are working |
| Variometer reads true lift | Build it from total energy, airspeed and the polar, with lag, bias and noise |
| Almost no weather input. Cockpit gets a few launch-time numbers and Autonomous gets none | Add a small weather grid: wind by height, thermal depth, surface heating and cloud, each with its age and uncertainty |
| The pilot doesn't know which glider it is flying | Give it the glider's polar, ballast and bugs, so one pilot can fly several gliders |
| No terrain, sun or ground heating | Add a small terrain and sun map around the glider and along the route |
| Autonomous remembers only 8 seconds, so it forgets a thermal it just left. Cockpit also gets a short climb summary | Give it a history of climbs found, weak patches and sink |
| Nothing about other gliders | Later: nearby gliders and their climb rates, as FLARM shows them |
| No landing options | Add distance and arrival height for the best few landing fields |
| Instruments too clean in places | Model lag, noise, dropouts and wind-estimate error for every channel |

### Simulator

| Gap | What to do |
|---|---|
| Several skies that disagree. Median thermal strength differs about 3× between them | Choose one. Build on `RealisticSoaringEnv` with gridded weather, then retire the rest for training |
| Launch height ignores the day. In 20 of 82 sampled launches the glider began above the median thermal top, and in 13 above every top | Set launch height from the day's thermal depth |
| The day barely changes. Thermal depth, wind and cloud stay at launch-hour values | Let them follow the forecast hour by hour |
| Flat ground, no landing fields | Add real terrain height and landable fields |
| Speed capped at 122 km/h, one glider, sea-level air at every height | Raise the cap, use the air-density function that already exists but is never called, then add more gliders |
| No simulated weather feed | Make one from the hidden sky with realistic error, delay, coarseness and outages, in the same format as the real feed |
| Thermals are smooth, round and reborn in place | Add rough cores, edges, multiple cores and new thermals in new places |
| No cloud shading, spreading cloud or rain | Add after the items above |
| Florida only. No ridge, wave or sea breeze | Flatland first, then hills with ridge lift, then mountains |

### Data

| Gap | What to do |
|---|---|
| The original WeGlide database isn't in this checkout | Find it or rebuild it with permission |
| Flight logs can't label airspeed, bank or MacCready setting | Use them to learn **where lift was** and **when pilots left a climb**, not stick and speed |
| Training rights are unclear for contest and WeGlide logs | Ask. WeGlide's [API terms](https://docs.weglide.org/legal/api_terms_of_use.html) bar extracting a substantial part of its database, and [keys](https://docs.weglide.org/creators/developers.html) allow 60 requests a day. At one request per flight, 10,000 flights would take over 5 months |
| Best-flight rankings hide weak days and landouts | Collect whole days, including failures |
| Only 10 contest days with matched weather, all March | Add seasons, weak days and a second region |
| The old downloader throws away the time of day, so flights can't be matched to weather | Keep UTC times, glider type and declared task. Cut out tow and engine time |
| The old ERA5 thermal network has no trained weights, uses 28 km weather, and matches flight times wrongly | Don't build on it. Replace it in Step 5 |

### Reward and training

| Gap | What to do |
|---|---|
| Old reward in recent training | Make the reward an explicit, tested setting that every training script must pass |
| A safe field landing costs the same as a crash | Separate them once landing fields exist |
| Running out of time costs nothing extra, while landing out costs 100 | Make failing by time cost at least as much as a safe landing |
| Rewards more than about 3 minutes ahead barely count | Use a longer horizon or decide less often |
| Speed is almost unrewarded, and the 300 m reserve isn't rewarded at all | Put both in the objective |
| One clean rerun of the main training chain scored 5/510 | Build a new recipe from scratch that works from several seeds. Stop inheriting old checkpoints |
| Falls apart when the simulator changes | Vary glider, sensors, forecast error, outages and thermals during training |

### Testing

| Gap | What to do |
|---|---|
| All 180 of the 2025 test dates have been used, many repeatedly | Build a new locked test: new dates plus a region never trained on |
| 82 flights carry about ±11 points of noise, as large as most claimed gains | Use far more flights. Detecting a 5-point gain needs roughly 900 matched starts |
| Nothing checks that a pilot uses its inputs | Change one input at a time (wind, MacCready, glider, forecast) and check that its flying responds sensibly |
| No fair reference pilot | Score a conventional pilot (MacCready speeds, thermal centring, final glide) on the same inputs |

## The plan

Each step ends in a test that decides whether we move on. Steps 3, 4 and 5 can overlap.

### Step 1. Fix the training faults

- Make the reward explicit everywhere, with a test that fails if a script falls back silently.
- Fix launch height, and the timeout that costs less than landing out.
- Rerun Cockpit and Strategic against their old versions: same budget, 5 seeds each.

**Done when** no training script uses the old reward, and we know which earlier verdicts still hold.

### Step 2. Give the pilot honest inputs

- Extend the existing [`cockpit/1` format](../experiments/cockpit.py), which already tracks the
  age and validity of each reading, with forecast, satellite, terrain and landing options.
- Build the variometer from instruments instead of true lift.
- Define one weather grid that looks the same in any country: a fine inner map of about 24 km and a
  coarse outer map of about 120 km, for now and the next hour. These sizes are starting points.
- Separate what the pilot sees from what the simulator knows, in code, with a test that changing
  hidden thermal positions can't change the inputs until the glider could have sensed them.
- Retrain with no cloud picture. That becomes the honest baseline.
- Test each new input by how well the pilot flies with it. In the cockpit study, a wind estimate
  with 70% less error came with 6.7 points fewer finishes.

**Done when** every input is something an instrument or weather feed could supply, and the baseline is scored.

### Step 3. Build a test we can trust

- Split flying into named conditions: weak, blue, normal cumulus, cloud streets, windy, fading
  late day and high cloud. Add one with a changed simulator. Report each one, not just the average.
- Lock a new set of dates and an unseen region. Open it only for finished candidates.
- Score the conventional pilot and a pilot that can see all the lift. They give us a floor to
  beat and a rough guide to what is possible.

**Done when** repeating the test on the same pilot gives the same ranking.

### Step 4. Make one realistic simulator

- Merge the skies into one, then add an evolving day, terrain, landing fields, higher speeds and rougher thermals.
- Feed the pilot simulated weather with the errors, delays and outages of the real thing.
- Add 3 or 4 gliders, from trainer to high performance, with varying ballast and bugs.
- Tune it on some flight days and check it on others, by climb rate, climb length, distance
  between climbs, cruise speed and turn radius.

**Done when** those five measures fall within the normal day-to-day spread of real flights on days not used for tuning.

### Step 5. Learn from data first

- **Lift map.** Train a model that takes forecast, terrain, sun, satellite and the climbs found so far,
  and predicts the chance and strength of lift nearby. Learn it from simulated skies and real logs.
  Score it only where gliders actually flew. Air nobody visited is unknown, not lift-free.
- **Teacher and student.** Train a teacher that can see the true sky, then train a student to
  copy it using only honest inputs. This gives us correct labels, which flight logs can't.
- **Human decisions.** Use real logs for when pilots leave climbs and how far they detour. Look at
  choices over 5 to 30 seconds, where GPS tracks are reliable.
- Split all real data by date, region and pilot, so no test day leaks into training.

**Done when** the lift map beats a forecast-only map on unseen days, and the student beats the Step 2 baseline before any RL.

### Step 6. Train with RL and shape the reward

- Start from the student. Let the part of the network used only in training see the true sky,
  while the pilot itself never does.
- Train on a mix of conditions, giving more time to the ones it fails. Vary the glider, sensors and forecast errors.
- Have the network also predict its next climb, arrival height and chance of finishing. This pushes it
  to use the weather, wind and glider inputs it ignores today.
- Choose the reward, memory and decision rate with the experiments below.

**Done when** it passes the targets on the locked test from at least 5 training seeds.

### Proposed targets

These numbers are my suggestions for you to adjust.

| Measure | Today | Target |
|---|---|---|
| Finishes on flyable days | about 60–67%, with the cloud picture | 80%, honest inputs |
| Finishes staying above 300 m | 42–47% | 75% |
| Each named condition, including a changed simulator | fails in several | beats the conventional pilot in every one |
| Speed on tasks both finish | no fair reference | at least equal to the conventional pilot |
| Failed tasks that still reach a landing field | not modelled | 99% |
| Training seeds that reach this | about 1 chosen run | at least 4 of 5 |

## Experiments to run

| # | Question | Compare | Decides |
|---|---|---|---|
| E1 | How much did the old reward hurt? | Old and corrected reward, 5 seeds each | Which past results to keep |
| E2 | What is each weather input worth? | Instruments only, then + forecast, + terrain and sun, + satellite | The final input list |
| E3 | How much memory does it need? | 8 s, summaries of recent climbs, a recurrent network | Network shape |
| E4 | How often should it decide? | 1, 4 and 10 s. At 10 s it picks a plan (climb, leave, heading, speed) and a simple controller flies it | Action design and decision rate |
| E5 | Which objective flies best? | Current capped reward; finish + time + reserve + landing; the same with a longer horizon | Reward |
| E6 | Do extra predictions help? | With and without predicting next climb, arrival height and finishing | Whether it uses wind, MacCready and weather |
| E7 | Does supervised learning help? | RL from scratch, from the student, and from the student plus the lift map | Training recipe |
| E8 | Does seeing the truth during training help? | Critic with and without the true sky | Training recipe |
| E9 | Which algorithm? | PPO and SAC at equal compute, after E1 to E5 | Algorithm |
| E10 | Does it transfer? | New region, new glider, changed simulator | When to widen to hills, mountains and Europe |

**Compute looks affordable.** At the [speed measured today](../experiments/EXPERIMENTS.md), 8 runs of
10 million steps would take about 2.5 hours, before evaluation. A more realistic sky will be slower.
Most recent runs were far shorter, at 1.5 million steps or fewer, so several ideas may have been judged too early.

## The near-term weather model

You suggested a numerical model of the air within about 100 km. I'd build it in four stages and
stop wherever the extra realism stops helping.

1. **Quick physics.** Work out thermal strength, thermal depth, cloud base, street likelihood and
   sun-facing slopes from the forecast and terrain. This is cheap, and every later stage must beat it.
2. **Learned lift map** (Step 5). It refines stage 1 and updates as the glider samples the air.
3. **High-resolution simulation, offline.** Run a large-eddy model on the GPU for a range of days. Use
   it as realistic training sky and to teach the lift map. This is where it helps training most.
4. **Live simulation.** Only if stage 3 shows real gains on unseen flights.

**The risk:** such a model should show how deep, strong and organised the thermals are. It is
unlikely to place each individual thermal, because they are short-lived and the starting data is
coarse. I found no published test of this against glider flights. The developers of
[FastEddy](https://ral.ucar.edu/products/fasteddy) say it could run faster than real time over
100–1,000 km². A circle of 100 km radius is about 31,000 km².

## Weather sources

- **Forecast:** HRRR, hourly at 3 km, already used here. NOAA says it will retire with a later
  version of its successor, RRFS, with [no date set](https://www.weather.gov/media/wrn/calendar/RRFS_REF-Webinar&RegistrationFormQANotes.pdf). Keep the input format independent of the model.
- **Europe, later:** Germany's ICON-D2 covers Germany and its neighbours at about 2 km, with [a new forecast every
  3 hours](https://open-meteo.com/en/docs/dwd-api) and an hourly version. The pages I checked don't list thermal depth, so we may have to calculate it.
- **Satellite:** GOES scans the continental US [every 5 minutes](https://www.goes-r.gov/users/abiScanModeInfo.html).
  In our archive the image in use was typically 17 minutes old, because we kept only one every half hour.
- **Other gliders:** Open Glider Network data is [free to use](https://www.glidernet.org/ogn-data-usage), but positions
  older than 24 hours can't be redistributed. If we want this history, we should start recording it ourselves.

## Later, not now

- XCSoar display, track projection, Raspberry Pi packaging, and trials with a person following the advice.
- Airspace, traffic avoidance and wave flying.
- Ridge and mountain flying, then Europe, once the flatland pilot passes Step 6.
- Moving shared code out of the roughly 200 files in `experiments/`. Do it piece by piece as each step touches them.

## Decisions for you

1. **Order of regions.** I suggest passing the flatland test before adding mountains and Europe. Building
   everything at once would make it hard to tell what helped.
2. **Can it see clouds out of the window?** A pilot can, but instruments can't. I suggest satellite
   only for now, with a camera as a later option.
3. **Flight data.** Can you get permission from your club, contest organisers or WeGlide to train on logs?
   Logs that record airspeed and variometer would be worth the most.
4. **Targets.** Are the numbers above what you would call good flying?
