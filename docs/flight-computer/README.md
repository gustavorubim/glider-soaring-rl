# Flight computer trials

**Keep Route as the simulation baseline.** The instrument-trained pilot completed three more tasks on 120 new starts, but it circled longer and flew slower on the courses both finished. Its best result came in the harder weather panel. Preserve the checkpoint and the counterfactual adviser for research. No change to the packaged pilot.

[Choose a maneuver in 63 replays](explorer.html) · [Watch the same circuit side by side](race.mp4) · [Study methods and reproduction](methods.md) · [Selection rules](protocol.md)

## What changed in actual simulated flights?

![Finishes, reserve finishes and mutual flight times over 120 courses](scorecard.png)

| Pilot | Finished | ≥300 m throughout and finished | Landed out | Shared with Route | Paired time | Paired circling |
|---|---:|---:|---:|---:|---:|---:|
| Route | 75 | 70 | 45 | 75 | Reference | Reference |
| Extra training only | 74 | 70 | 46 | 64 | +1.5% | +1.2 min |
| Instrument PPO | 78 | 73 | 42 | 65 | +3.5% | +3.5 min |
| No synthetic cloud map | 64 | 60 | 56 | 58 | −8.6% | −11.7 min |
| Risk-adjusted MacCready | 66 | 60 | 54 | 55 | +1.6% | +1.2 min |

Each row uses the same 120 starts. There were no timeouts. The last two rows are exploratory follow-ups. The time and circling columns include only courses both that pilot and Route finished. Across **all** starts, mean deadline cost was 69.95% with instruments and 69.97% with Route, assigning failures the entire time limit. The difference was −0.014 percentage points with a paired 95% bootstrap interval from −3.74 to +3.84.

The instrument policy saved 13 courses Route lost and lost 10 Route finished. Its net finish advantage of 2.5 points had a 95% interval from −5 to +10 points. Paired flight time ranged from −0.9% to +8.2% and circling from −1.4 to +8.8 minutes in the bootstrap intervals. Rapid bank reversals increased by 0.054 per free-control minute. The instrument policy also took 4.7% longer on shared finishes versus the matched extra-training pilot. The study does not establish a reliable improvement.

| Panel | Route finishes / reserve | Instrument finishes / reserve | Lower bound for finish change | Lower bound for reserve change |
|---|---:|---:|---:|---:|
| Changing weather, 60 starts | 54 / 51 | 53 / 50 | −10.0 points | −11.7 points |
| Shifted weather, 60 starts | 21 / 19 | 25 / 23 | −6.7 points | −6.7 points |

Neither panel cleared the required lower bound above −2 points on both measures. Time and circling also increased in both. Among ten starts per family, the largest gains came in shifted combined conditions (4 vs 1 finish), and the largest loss came in changing windy conditions (7 vs 10). Individual family counts are too small to infer when to switch pilots.

[Paired estimates and intervals](confirm-paired.csv) · [Per-family counts](confirm-families.csv) · [Qualification flights](confirm.csv) · [Additional diagnostics](followup.csv)

## What the flights looked like

This 119.3 km circuit has five intermediate turnpoints. It is the all-three finish nearest the median relative time change for Instrument PPO versus Route. They finish seven seconds apart despite visibly different climb histories. [Watch the synchronized 30-second replay](race.mp4).

![A five-turnpoint circuit and altitude histories](shared.png)

The first discordant seed in each direction illustrates the risk of choosing by a single replay. In [case 114110002](gain.png), both fine-tuned pilots finish while Route lands out. In [case 114110021](lost.png), only the instrument-trained pilot lands out. [Case IDs](cases.json)

## Which instrument ideas earned another test?

**The most useful result was selective intervention.** A blanket departure instruction cost five net finishes in the 63 held-out decision cases. The advisory model stayed quiet on 51, selected recentering on ten and departure on two. It never selected another orbit. It gained one finish by recentering on case 100110008. Those 63 cases were selected by a late-task turning condition, so their finish rates do not generalize to all starts.

| Response to one eligible decision | Finished | Reserve finishes | Paired time vs Route |
|---|---:|---:|---:|
| Keep Route in charge | 59 | 56 | Reference |
| Leave immediately | 54 | 47 | +95 s |
| Add one orbit then leave | 56 | 51 | +48 s |
| Recenter | 59 | 54 | +86 s |
| Follow selective advice | 60 | 57 | +21 s |

For selective advice the paired time interval spans −47 to +85 seconds. Delaying its two departures or blending them with baseline controls preserved the same endpoint totals. There is too little evidence to assess real pilot response. The [offline explorer](explorer.html) starts at the largest time saving from immediate departure. Pick an option before seeing all four outcomes. Try case 100120019 next. [All simulated responses](responses.csv) · [Prediction calibration](calibration.csv)

![Immediate departure can save time or lose a finish](branches.png)

**Filtering improved estimates.** The lag-aware lift model cut mean per-flight RMSE from 0.246 to 0.229 m/s and shortened average entry detection from 2.51 to 2.27 seconds. The independent synthetic wind estimator reduced vector RMSE from 0.938 to 0.275 m/s versus direct sensor subtraction, with 96.4% coverage for nominal 90% disks. It assumes extra synthetic air data. The wind result is an offline reconstruction, outside the trained policy. [Filter breakdown](filters.csv)

**Centering improved location estimates without adding captures.** On identical ordinary tracker paths the drifting-core model reduced mean location error from 42 to 38 m. With each estimator controlling the aircraft, all three captured 77 of 192 nonblank encounters and none engaged on the 48 empty cases. The new estimate gained 7.3 m more total-energy height on average during the shear stress. The image shows its strongest example. [Encounters](centering.csv)

![Three centering trajectories relative to the moving core](centering.png)

**Speed and clouds both failed to replicate.** The cautious cruise rule improved the screen from 19 to 21 finishes in 36 starts but lost nine net finishes on the fresh panel. Removing the cloud map rose to 24 on the screen and then lost 11 net finishes in confirmation. Its short flight times hide that loss. Adding noisy instruments and late packets together yielded only 16 reserve finishes in the 36-course screen versus 19 for Route. In 648 fixed legs, stochastic speed choice preserved the modeled arrival reserve on 70.2% versus 60.3% for rolling climb, at a 28 s increase in mean flight-plus-replacement time. Keep that optimizer in the leg simulator until it has its own task test. [Sensor and speed screen](hardware-paired.csv) · [Fixed-path experiment](legs.csv)

## Next experiment

Keep the current low-level pilot fixed. Fit a new adviser to predict the **incremental** effect of intervening at several completed turns, including earlier and lower climbs. Hold out entire weather episodes. Require evidence of a reserve-preserving gain before issuing a cue. Score neighboring decisions together by course, then test missed, delayed and declined cues. A useful first target is to distinguish the 13 rescues from the 10 regressions using only readings available before their paths diverge. Reserve fresh courses for any final decision.

These are simulator findings. No real avionics, live navigation, human workload or aircraft guidance was tested.
