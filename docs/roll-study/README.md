# Smooth bank control in shifting lift

**Keep both original pilots as the defaults. Carry the bank filter into a second study.** It reduced bank travel on every matched flight for each pilot. Both pilots took longer to finish the courses they completed with either control. The data leave uncertainty about the impact on completion and altitude reserve.

[Watch a climb](completion-climb.mp4) · [Watch the circuit](completion-shared.mp4) · [All 720 flights](flights.csv) · [Paired differences](paired.csv) · [Reproduction log](../../experiments/EXPERIMENTS.md#paired-flight-behavior-and-roll-control)

![Completion, altitude reserve, bank travel and control corrections across six configurations](scorecard.png)

## How the flights changed

The two frozen pilots flew 120 matched starts each with each control. **Original** uses the unmodified policy output. **Bank filter** blends half the new requested bank with half the last filtered target, leaving the requested speed alone. **Two-second hold** repeats both commands on alternate seconds. The first command passes through unchanged. Physics, observations and the decision to engage route guidance update every second. Guidance bypasses both treatments and clears their state. No training occurred.

| Pilot and control | Finishes | Always ≥300 m and finished | Landouts | Timeouts | Mean seconds below 300 m | Mean deadline fraction including failures |
|---|---:|---:|---:|---:|---:|---:|
| Completion, original | 34 | 30 | 86 | 0 | 209 | 0.864 |
| Completion, filter | 34 | 27 | 86 | 0 | 201 | 0.871 |
| Completion, hold | 29 | 28 | 91 | 0 | 209 | 0.880 |
| Cruise, original | 29 | 24 | 91 | 0 | 215 | 0.878 |
| Cruise, filter | 28 | 25 | 92 | 0 | 209 | 0.890 |
| Cruise, hold | 29 | 21 | 91 | 0 | 233 | 0.880 |

A failure costs the entire deadline. The flight scorer independently checks waypoint order, deadline, floor, lift limit, speed response, displacement and energy. The 300 m reserve is a simulator metric above the 150 m landout threshold.

### Steadiness

- For Completion, the filter cut average absolute bank movement from 10.78 to 3.07°/s (−71.5%). For Cruise it fell from 10.76 to 3.32°/s (−69.1%). Paired differences were −7.71°/s (95% interval −7.91 to −7.52) and −7.43°/s (−7.60 to −7.27). Both passed the initial 25% rapid reversal reduction target.
- The median longest continuous straight-on-course segment rose from 34 to 224 seconds for Completion and from 38.5 to 189.5 seconds for Cruise. This includes route guidance. Straight here means less than 15° bank with the ground track within 15° of the target.
- The hold reduced consecutive-second reversals, partly by design. With up to four seconds between opposing changes of ≥10°, Completion averaged 18.88, 0.55 and 11.49 events per minute for original, filter and hold. Cruise averaged 18.07, 0.69 and 11.74. The hold also increased time near the 30°/s roll limit from 5.33% to 5.70% and from 5.32% to 6.76%. The filter brought both below 0.04%.
- Motion rates use achieved bank during policy control with equal weight per flight. The wide check uses consecutive qualifying changes within an uninterrupted period of policy control. It was added as a sensitivity check. The original definition requires adjacent one-second changes. We have no matched human telemetry to establish a human threshold.

### Outcomes and time cost

| Change vs same pilot | Wins / losses | Finish change, points (95% interval) | Reserve change, points (95% interval) | Shared finishes | Elapsed time | Sustained turns |
|---|---:|---:|---:|---:|---:|---:|
| Completion filter | 11 / 11 | 0.0 (−7.5 to +7.5) | −2.5 (−10.0 to +5.0) | 23 | +5.6% | +18.3 min |
| Completion hold | 5 / 10 | −4.2 (−10.0 to +1.7) | −1.7 (−7.5 to +5.0) | 24 | −4.0% | −8.7 min |
| Cruise filter | 7 / 8 | −0.8 (−6.7 to +5.8) | +0.8 (−5.8 to +7.5) | 21 | +8.4% | +20.3 min |
| Cruise hold | 10 / 10 | 0.0 (−7.5 to +7.5) | −2.5 (−9.2 to +4.2) | 19 | +0.6% | −7.3 min |

Elapsed time is the mean of paired relative changes on shared finishes. Bank filtering reduced mean paired course speed by 2.23 and 3.44 km/h respectively. Each comparison has its own set of survivors. Intervals use 20,000 paired bootstrap draws within families, with seed 94031. They describe a screen across scenarios, not training-seed uncertainty. None clears the [proposed −2 point promotion threshold](../generalist-review/PLAN.md) for both finish measures. No independent confirmation set was opened.

**How much was actually circling?** The standard detector requires ≥270° of uninterrupted same-direction turning at ≥15° bank. A single low-bank correction can split the run. The filter changes how often this happens. As a post-run check, we counted the union of windows covering ≥270° of net heading change regardless of bank. On the same shared finishes, the filtered-minus-original differences for 25, 35 and 45 second windows were −1.9, +2.3 and +3.0 minutes for Completion and +3.2, +8.3 and +8.8 for Cruise. The exact excess depends strongly on the definition. None of these measures identifies an unnecessary orbit or a missed climb by itself.

**Hardest conditions.** No control finished any of the 20 narrow-lift courses. A proxy for successful capture was at least one sustained turn with 30 m net energy-height gain (altitude plus speed squared divided by twice gravity). On narrow courses the original, filter and hold achieved this in 9/7/6 starts for Completion and 12/13/7 for Cruise. This proxy shares the detector's limitations. These cases cannot establish equal narrow-core performance. See [all six families](families.csv).

## Watch the same flight under three control choices

Each video shows original, filter and hold on one simulation clock. Full courses use fixed common bounds and stop each track at its actual endpoint. Local views follow the aircraft at the same scale in separate parts of the sky. Green discs show modeled column radii and relative strength, provided only to the viewer. They are not a map of exact net vertical velocity. Symbols are enlarged.

| Pilot | 90.2 km windy circuit | First 120 seconds | Two minutes around a climb | Filter recovered a finish | Filter lost a finish |
|---|---|---|---|---|---|
| Completion | [Video](completion-shared.mp4) · [Tracks](completion-shared.png) | [Video](completion-bank.mp4) · [Bank](completion-bank.png) | [Video](completion-climb.mp4) · [Bank](completion-climb.png) | [83120033](completion-gain.png) | [83120019](completion-loss.png) |
| Cruise | [Video](cruise-shared.mp4) · [Tracks](cruise-shared.png) | [Video](cruise-bank.mp4) · [Bank](cruise-bank.png) | [Video](cruise-climb.mp4) · [Bank](cruise-climb.png) | [83150014](cruise-gain.png) | [83120033](cruise-loss.png) |

![The original, filtered and held controls during the same two minutes on seed 83130047](completion-climb.png)

**Read the examples alongside the full results.** For each pilot we selected the finish closest to the original pilot's median elapsed time among starts all three versions completed. Both selected seed 83130047. On that course the Completion times were 120:05, 123:13 and 103:38 (minutes and seconds). Cruise took 94:01, 134:40 and 100:26. Climb clips deliberately select the filtered flight's largest 120-second energy gain during common flight time, beginning at 80:24 for Completion and 46:30 for Cruise. Playback covers 120 seconds in 30 seconds for close-ups. The course movies fit each complete comparison into 30 seconds plus a two-second end hold.

Wins and losses use the median-time rule on the successful side of each pair. **Seed 83120033** shows a particularly informative reversal in sparse lift. Original Completion landed out at 66% progress, but the filter finished with a minimum of 430 m. Original Cruise finished with 582 m minimum altitude while filtered Cruise landed out at 77%. The treatment can help and hurt on the very same task. [Case IDs](cases.json)

## Protocol and next experiment

All six versions saw the same 120 starts, with 20 each in ordinary, sparse, windy, narrow, many-turnpoint and combined conditions. Every flight used the shifted sky with a common weather clock and coupled speed and height. Geometry was balanced within family before flying. The many-turnpoint family used three to five intermediate points and the others used one to three. The narrow family uses the 100 m median width stress distribution. This mix differs from the published core benchmark. A score on one is not a change from the other.

The [runner](../../experiments/roll_study.py) recorded 1 Hz control, instrument, position, weather and navigation fields. The [analysis](../../experiments/roll_analysis.py) reconciled straight and circling seconds, minimum and endpoint altitude, bank travel, clearance and starting fingerprints. All 72 smoke repeats matched the saved arrays exactly. Observed phases are proxies. Short deviations do not reveal the pilot's intent. [Manifest](manifest.json) · [Summary](summary.csv) · [Renderer](../../experiments/roll_replays.py)

**Next branch suggestion — `codex/phase-aware-bank`.** Compare the original with a lighter constant filter and a filter that smooths straight cruise but releases quickly when sustained lift, increasing bank demand or a waypoint requires a turn. Keep speed live. Use only causal cockpit signals with hysteresis. Start on this panel for diagnosis, use purpose-built narrow-core entry and exit cases, then freeze the candidate before scoring fresh starts. Track time to center, energy gained by the next two orbits, exit heading, time to rejoin course, all-start completion and reserve. Test training with the selected response in the loop only after the fixed-pilot test identifies a useful response.
