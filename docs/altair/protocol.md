# Direct PPO study

Freeze before fitting. Base 6596429. No changes to packages. Simulation only.

* Train three seeds 451000000, 452000000 and 453000000 for 262144
  transitions each, 32 complete PPO rollouts per run. All four direct
  continuations start with identical actions on the basic channels.
  Cross basic versus full cockpit with simulated versus reconstructed
  netto. Use nominal sink plus measured gross for reconstructed netto,
  including all calculations derived from that signal.
* Compare 128, 256 and 512 units per hidden layer with two layers in both
  actor and critic. Distill all three from the same frozen Autonomous
  teacher on the same 65536 development observations before matched PPO.
  Use basic inputs. Keep the distilled 256 separate from the continued 256.
  Final updates only. Report each seed. Use development weather only.
* Compare all seven treatments with Autonomous, Cockpit, Strategic and
  Mixed on Stride's exact 82 primary, 6 confirmation, 22 fading and
  24 legacy scenarios. Reuse audited reference rows after verifying their
  locks and matching the simulator fingerprints. The weather dates and
  simulator seeds have been studied before.
* Audit sensitivity by perturbing sensor bias and noise, instrument delay,
  cloud reliability, thermal distribution and aircraft drag separately
  and together on the first accepted date per month, first primary draw.
  Keep identical perturbations for all policies. This small exploratory
  panel does not establish real-world fidelity.
* Count finishes, continuous 300 m reserve finishes, floor exits, timeouts
  and common-finish course speed. Average draws and policy seeds within
  date before 10000 paired date resamples. Recommend a pilot only if it
  beats all four controls on both primary rates with a strictly positive
  lower 95% completion bound against Autonomous and Mixed, and matches
  or beats Autonomous on both rates on confirmation, fading, legacy and
  the combined audit. Compare width changes with the distilled 256.
  Keep all experiments local and do not replace either packaged pilot.
