# Pilot selection experiment

Freeze before training. Keep all packages unchanged. Compare twelve
preflight rules (four ridge penalties times three reserve weights)
trained on the archived 35 development dates, choosing one rule by
leave-one-date-out utility of finish + half a reserve finish. Compare
PPO switching every 32 seconds with and without simulator randomization
using 4096 decisions per run and three seeds. Use final checkpoints only.
Use the three manager seeds in order, pairing both PPO variants with
the corresponding frozen managers. Preflight chooses a family, averaging
all three seeds for managers. No test-based seed or rule selection.

Use the 24 forecast-sized dates with two new draws per date, six
confirmation dates with one new draw each and the same first draw per
forecast date under joint perturbations. These dates were studied before.
No independent geographical claim. Count finishes, continuous 300 m,
floor exits, timeouts and paired course speed. Bootstrap paired dates.
Require at least 80% completion and 60% reserve on normal tasks,
a positive lower 95% completion bound against Cockpit and Mixed,
and no regression on both rates versus Cockpit in confirmation or
perturbed conditions. Stop after this round. Simulation only.
