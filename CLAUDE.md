@AGENTS.md

# Claude Code–specific notes

`AGENTS.md` above is the authoritative, shared instruction file — it is read by Codex too.
Do not duplicate any of it here; add a rule there, not in this file.

- **This project is a sibling of `main/`, not part of it.** `main/AGENTS.md` and
  `main/docs/agent-context/` still govern anything that touches `main/`, and their
  scientific-integrity rules are inherited. When a rule here and a rule in `main/AGENTS.md`
  disagree about `main/`, `main/` wins.
- **Claude Code auto memory is generated, machine-local, and non-authoritative.** Do not move
  a mandatory rule into it. `main/docs/agent-context/README.md` owns the promotion rules and
  applies here too.
- Machine-specific paths (the `N:` share, the conda executable, drive letters) belong in
  `CLAUDE.local.md`, which is untracked. Never put one in `AGENTS.md`. `config.py` reads them
  from environment variables so the defaults can be overridden without editing tracked code.
- Permissions and additional directories: `.claude/settings.json` (untracked). The `N:` share
  is outside this project root, so reading it needs an additional-directory entry.
