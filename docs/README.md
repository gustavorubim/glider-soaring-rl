# Documentation

Current pipeline first; the pages marked *original* describe the first BC then recurrent-PPO pipeline in `scripts/`, which still runs but is not how the best agents are trained.

| Page | What it covers |
|---|---|
| [December 18–20 study, closed](world/december/README.md) | Core release, cockpit fixes, paired validation and [offline weather replay](world/december/forecast-replay.html) |
| [World pilot results](world/README.md) | The honest-input pilot: locked 2026 test, flights, atmosphere model, what mattered in training and limits |
| [World pilot in harder weather](world/robustness/README.md) | Training on wider conditions, altimeter error and field diversions, confirmed on 2022 days |
| [Lift and flight decisions](world/frontier/README.md) | Longer training, a pilot without the lift map, probability forecasts, thermal reward, turbulence, field approaches and six-region confirmation |
| [Should the pilot decline a detour?](world/trust/README.md) | **Latest.** Confidence, online calibration and downside planning against Core and Predictive |
| [When should a soaring pilot trust the clouds?](world/routes/README.md) | Camera errors, learned route ranking, five training seeds and paired replays |
| [Can Core use a cloud forecast to pick a better route?](world/visual/README.md) | Variometer correction, predicted lift and direct visual PPO, with an independent five-seed test |
| [Does a simulated cloud camera improve Core?](world/thermal/README.md) | Six studies, a five-seed comparison on new days and two paired flight replays |
| [What should the pilot know about the air around it?](world/sensing/README.md) | Learned thermal centring, the value of lift information, other gliders, pace and memory, confirmed on sealed 2022 days |
| [Can thermals be predicted?](world/predictability.md) · [Input checks](world/behaviour.md) · [Calibration](world/calibration.md) · [Simulator audit](world/audit.md) | The studies behind that page |
| [Roadmap](roadmap.md) | The goal, every known gap, and the plan for inputs, simulator, data, reward and training |
| [Task feasibility audit](feasibility/README.md) | Weather selection, paired route experiments, altitude exits and contest GPS endpoints |
| [Predictive cockpit training](predictive/README.md) | Solver supervision, auxiliary learning, quiet-cruise prediction and five-pilot replays |
| [Cockpit experiment](cockpit-study/README.md) | Paired flight results, interactive replays, XCSoar checks, wind estimation and stochastic speed planning |
| [Florida weather archive](flight-archive/README.md) | Flight-day splits, forecast availability and satellite coverage |
| [Atmosphere and flight validation](realism/README.md) | Optional simulator, held-out wind profiles and comparison with contest tracks |
| [Pilot realism plan](pilot-realism/README.md) | Replaying cockpit inputs, training with MacCready and evaluating a pilot-followable XCSoar companion |
| [Release scorecard](benchmark/latest/README.md) | Four packaged profiles on identical starts, including elapsed time, circling, reserve and failure breakdowns |
| [theory.md](theory.md) | Equations and principles: glider dynamics, wind, thermal model and its realism, sensors and cloud map, reward, learning pipeline, thermal detection |
| [environment.md](environment.md) | The Gymnasium environment: spaces, episode rules, reward modes |
| [architecture.md](architecture.md) | *Original.* Code structure, state and action spaces, networks, BC to PPO transfer |
| [training.md](training.md) | *Original.* Original training CLIs (`scripts/`) and their outputs |
| [training-guide.md](training-guide.md) | *Original.* Step-by-step walkthrough of the original IL then RL pipeline |
| [data-pipeline.md](data-pipeline.md) | WeGlide download, database schema, thermal detection, flight viewer |
| [thermal-prediction.md](thermal-prediction.md) | Optional thermal maps from ERA5 weather |
| [development.md](development.md) | Setup, tests, performance |
| [review.md](review.md) | December 2026 review of the original repo and pipeline, and what came of it |
| [../models/README.md](../models/README.md) | Trained models (final cloud-map agent, earlier general agent) and how to evaluate them |
| [../experiments/EXPERIMENTS.md](../experiments/EXPERIMENTS.md) | Experiment log: every run, wins and losses, test protocol |
| [thermal_realism.md](thermal_realism.md) | Are the simulated thermal sizes and spacing realistic? Sources and numbers |
| [task_review.md](task_review.md) | Which held-out test tasks are realistic: the core and stress sets, with scores |
| [Speed and reserve scorecard](speed-reserve-data/scorecard.md) | Paired cross-country times, circling, ground clearance, and tested guidance settings |
| [long-course-study.md](long-course-study.md) | PR 11: long-course curriculum experiment (no promotion) |
| [PR 14 scorecard](flight-review-data/scorecard.md) | Matched simulator and policy comparisons, flight videos and per-seed outcomes |
| [benchmark.md](benchmark.md) | Training throughput on the workstation: fastest setup for each pipeline |
| [Commit IDs before 17 December 2026](history/commit-ids.md) | Old and new IDs after the history was rewritten to remove private details |
| [history/](history/) | Planning notes from earlier phases |

`media/phase1/` holds the baseline and champion GIFs, `media/phase2/` the general agent on large and random tasks, and `media/phase3/` the final agent's condition sweep, made by `experiments/sweep_gifs.py`. See also [../AGENTS.md](../AGENTS.md) for a one-page guide to the repo and [../experiments/README.md](../experiments/README.md) for the experiment scripts.
