# RSNA Knee Abnormality Detection

Kaggle competition entry. Predict twelve findings per knee MRI study. Final submission deadline 2026-10-22.

- Start here: `docs/PLAN.md` (state and next steps), `docs/competition/README.md` (rules that constrain the code).
- For agents: `CLAUDE.md` (hard rules and layout), `CONTEXT.md` (vocabulary), `docs/adr/` (why).
- Machine and drives: `docs/environment.md`.

Two environments: a Windows conda env for download and preprocessing (`env/windows-prep/`) and a Linux Docker container for training (`env/docker/`). Raw data lives on the `Z:` share and is never copied locally; training reads a preprocessed cache on `D:`.
