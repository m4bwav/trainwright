# AGENTS.md: trainwright

Agent plugin (one skill): repeatable local model training kept as rerunnable recipe records.

- Layout: `.claude-plugin/plugin.json`; `skills/trainwright/` (SKILL.md, references/, scripts/tw.py, comfyui/, evals/, evergreen files); `tests/`. The version stands in `plugin.json` and `marketplace.json`.
- Before committing: `python -m unittest discover -s tests` with `TRAINWRIGHT_HOME` pointing at the private sidecar. The leak test fails when no term list is found.
- `tests/test_known_answers.py` holds what the trainers' source reads and what licences say. Change it only with the source open; `TW_SCRIPT` and `TW_NODE` run it on another copy.
- No dataset, model weight, face, voice, host address or owner path in a tracked file, ai-docs/ included. Those live in `TRAINWRIGHT_HOME`.
- Python edits keep LF line endings; write Python with a file tool, not a Bash heredoc.
- State and handoff: [ai-docs/HANDOFF.md](ai-docs/HANDOFF.md); log: one file per event in [ai-docs/log/](ai-docs/log/README.md).
