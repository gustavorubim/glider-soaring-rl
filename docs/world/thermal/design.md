# Thermal intelligence study

Written before any study flight, starting from 8d3a326. The question is whether a simulator pilot can retain Core's
reserve and completion gains while using its time more selectively. All inference uses instruments or a simulated
sensor except the explicit, ineligible planning references. Never use the 2021–2022 or 2025–2026 test sets for selection.
Use the existing simulator and field guard unchanged. This is simulation research only.

## Comparisons

* Compare each arm with the five frozen Core pilots, seeds 4, 1, 2, 3 and 5. These are paired adaptations of
  the promoted recipe. The parents of Core were the five wider-trained pilots. Keep the learned centre enabled.
  No pilot gets a longer base training run than another within a PPO comparison. Report the matched PPO control too.
* Geometry tests a learned estimate of updraft at multiple radii against declared sink and the cost of changing
  bank or centre. Include training large-eddy volumes. Use training states only for labels and hold out a pilot stream.
* Departure forks climbing states in training. Compare leaving now, waiting 30 or 60 seconds, moving the
  centre and changing bank. Distil the outcome into a cockpit-only decision. The comparison measures short-term
  value. Check total time, paired circling, reserve and physical finishes on full flights.
* Teacher and student test whether predicted opportunities, altitude loss, useful climb, leg progress and
  continued circling value add information for PPO. Labels may use hidden atmosphere and future simulated outcomes.
  The deployed student only sees causal cockpit features. Compare with the same PPO budget without predictions.
* Simulate a forward field of view using cloud development, visibility, bearing, elevation, extent, uncertainty,
  delivery delay and missed detections. Compare short and longer ranges and a slower cadence. No true lift pixels
  are fed to a deployable pilot. Report blue days separately from cumulus.
* Compare simulated flights with aggregate Florida contest tracks sampled at 5 seconds. Sweep roughness on
  matched training skies. Examine climb length, radius, rate, glide sink, short-term altitude changes and
  instrument response. Use 2024 for comparison and 2026 as an existing descriptive cross-check. No training
  on log data and no redistribution. Track changes cannot uniquely identify turbulence or variometer response.
* Compare Core with forecast-based route selection, a privileged local lift reference and a privileged
  longer-horizon route search on identical tasks. The latter two are simulations of access to information
  and never eligible for promotion. Compare with a forecast-only preflight subset, retaining all flights in
  the primary score. An unsolved task is not proof of impossibility.

## Selection and confirmation

Training uses 2023–24 skies. Run 4,096 paired starts per seed per primary setting on validation days in 2025,
starting at 961000000. Score normal and 1.6× turbulence on all contenders. Include a 2.5× gust stress panel
with other perturbations and a large-eddy panel for the selected recipe. The main score is mean completion
over normal and 1.6×. Report normal speed and circling on common finishes, 300 m continuous reserve,
field outcomes and timeouts. Use joint resampling by region-day and training seed with 4,000 draws.
Information-only references need only normal weather. Flight illustrations start at 962000000, never used for ranking.

Rank eligible candidates by main score gain plus 0.5 times paired normal speed gain in km/h.
A candidate may lose at most 0.5 percentage points of normal finishes, normal reserve or main score,
at most 0.5 km/h of paired normal speed and add at most 0.25 points of field misses on either main panel.
If all miss, send the highest rank for diagnosis only. Freeze one choice and its parameters before opening
the independent archive. No retuning. Use 4,096 new starts from 963000000 on six sites with dates disjoint
from all four previous weather archives. Keep a separate historical year calendar, independent of launch and outcome.
Repeat normal, 1.6×, stress and large-eddy. The large-eddy volumes are reused and measure sensitivity only.

Promotion requires eligibility on both splits, no confirmation stress or large-eddy finish loss over one point,
and either a positive lower 95% bound for the main score or at least +1 km/h normal speed with positive
lower bound. Require improvement on the winning metric in at least four of five seeds. If the candidate uses
extra PPO, test the same metric against equal-budget PPO too. Score a frozen finalist even when the decision is to keep Core.
Keep the pre-existing default until evidence passes. Record deviations, unsuccessful runs and artifact requirements.
