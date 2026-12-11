# Documentation

| Page | What it covers |
|---|---|
| [theory.md](theory.md) | Equations and principles: glider dynamics, wind, thermal model and its realism, sensors and cloud map, reward, learning pipeline, thermal detection |
| [environment.md](environment.md) | The Gymnasium environment: spaces, episode rules, reward modes |
| [architecture.md](architecture.md) | Code structure, state and action spaces, networks, BC to PPO transfer |
| [training.md](training.md) | Original training CLIs (`scripts/`) and their outputs |
| [training-guide.md](training-guide.md) | Step-by-step walkthrough of the original IL then RL pipeline |
| [data-pipeline.md](data-pipeline.md) | WeGlide download, database schema, thermal detection, flight viewer |
| [thermal-prediction.md](thermal-prediction.md) | Optional thermal maps from ERA5 weather |
| [development.md](development.md) | Setup, tests, performance |
| [review.md](review.md) | December 2026 review of the repo and pipeline |
| [../models/README.md](../models/README.md) | Trained models (final cloud-map agent, earlier general agent) and how to evaluate them |
| [../experiments/EXPERIMENTS.md](../experiments/EXPERIMENTS.md) | Experiment log: every run, wins and losses, test protocol |
| [history/](history/) | Planning notes from earlier phases |

`media/` holds the GIFs used in the README; `media/phase3/` is the final agent's condition sweep, made by `experiments/sweep_gifs.py`.
