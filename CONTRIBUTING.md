# Contributing to Glider Soaring RL

Thanks for helping improve this project. Keep changes reviewable: open a focused issue or pull request, describe the problem and expected result, and include evidence for the change.

## Development

Read [the development guide](docs/development.md), [model inventory](models/README.md) and [experiment log](experiments/EXPERIMENTS.md). Keep experiments reproducible and use a fresh output name.

## Before submitting a pull request

Run the documented test and Ruff checks on a supported environment. Do not launch long training or weather downloads in routine ci. Preserve comparison panels, simulator versions, seeds, checkpoint locks and the distinction between training and held-out evaluations.

- Keep implementation changes separate from formatting or documentation cleanup. Avoid checking in caches, credentials, or unrelated generated artifacts.
- Describe what you tested and any limitations or skipped checks. Preserve attribution, fixture provenance and reproducibility information.
- For documentation, check relative links, images and diagrams in GitHub's rendered preview.
- Do not use this project for real-world flight operations; examples and results concern simulation or research only.

