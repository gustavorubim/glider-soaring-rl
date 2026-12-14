# Cockpit and MacCready screen

Use the existing packaged autonomous PPO checkpoint, frozen. Keep its action
space, dynamics, sensor noise, reward and task families. Every bank and speed
request comes from a deterministic network at evaluation. The simulator applies
its normal physical limits. No calculated speed or track replaces a command.

Each of three seeds (171110000, 171120000, 171130000) receives 262,144 further
PPO transitions per arm on shifted currhard. Start new instrument weights at
zero, using the same network width across the new cockpit variants. Run with one
CPU thread per worker. Separate validation, test and diagnostic flights.

| Arm | Information available |
|---|---|
| baseline | Original frozen model with synthetic cloud grid |
| practice | Same inputs as baseline with matched extra PPO |
| m0 | Measured cockpit, instrument availability and age, no cloud grid |
| m1 | m0 plus simulated MC setting, auto mode, bugs and water |
| m2 | m1 plus polar-based speed, crab angle, ground speed, next and finish margins, MC-zero finish margin |
| m3 | m2 plus short history of measured complete turns, climb estimate, spread and age |
| thermal | m3 plus filtered netto, trend, wind and drifting lift centroid |
| visual | thermal plus the original synthetic cloud grid |

All new pilots share the same simulated packet schedule. Compare adjacent arms
to separate information effects. M0 through thermal exclude the cloud grid
because the sensor export cannot supply it. Visual is a simulator-only
comparison. The M3 spread describes historical variation, not calibrated
future probabilities. Settings can change every 1200 seconds independently of
hidden lift. Auto mode can update from past indications. Use nominal ballast
and cleanliness for scored tasks, varying them in separate polar checks.

Use balanced changing and shifted panels of six families. Add 1,000,000 to
each base for shifted weather. Validation starts at 172110000 with three courses
per family and panel. Test starts at 174110000 with ten. Compare every frozen
model on each course. Select the lowest mean validation deadline cost among the
MC-equipped methods including visual. Break ties by reserve finishes and then
name. Lock each method's median validation seed by cost before test.

A failure costs one. A finish costs elapsed seconds divided by deadline.
Reserve requires a physical finish never below 300 m. Apply the prior study's
12 checks against baseline and practice. Require lower pooled cost than both,
lower 95% limits for finish and reserve differences above −2 percentage points
in each weather panel, faster shared finishes and less circling in each panel,
and no overall finish or reserve loss for the locked individual seed. Also
require lower cost than the matched m0 control. Use 6,000 crossed draws over
training seeds and launches stratified by panel and family, seed 156110000.
No substitution after test. A pass warrants a larger independent confirmation.
It does not authorize deployment.

Separate checks cover the pinned XCSoar polar, stream replay, bad packets,
instrument loss, zero and high MC, and fixed-state sensitivity. Weather archive
and atmospheric calibration experiments do not change this qualification.
