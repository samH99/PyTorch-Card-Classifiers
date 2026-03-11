# Copilot instructions for this repository

Repository snapshot
- This repository currently contains a single top-level Python file: `pre.py` (empty at time of inspection).

Primary goal for AI agents
- Be conservative: changes should preserve an empty or minimal state unless the user asked for a feature.
- When implementing anything non-trivial, create and wire up clear tests and a short README describing how to run the code.

What to know immediately (big picture)
- Codebase is minimal; there are no packages, requirements, or build scripts to inspect.
- Treat this repo as a small Python script project. If you add modules, prefer a clear package layout (e.g., `src/` or a top-level package) and add a `requirements.txt` or `pyproject.toml`.

Files and locations to check or create
- `pre.py` — current entrypoint (empty). If modifying, keep changes focused and documented in the file header.
- `.github/copilot-instructions.md` — this file (updates should merge, not overwrite, existing guidance).
- If you add dependencies, commit a `requirements.txt` (pin versions) and update this instructions file with the install/run commands.

Developer workflows and commands (discoverable / safe defaults)
- Run a script: `python3 pre.py` (no special environment currently required).
- Create a virtualenv when adding dependencies:
  - `python3 -m venv .venv`
  - `source .venv/bin/activate`
  - `pip install -r requirements.txt`
- Run tests (none present). If you add tests, prefer `pytest` and put tests under `tests/` so the CI can run `pytest`.

Project-specific conventions (inferred)
- Single-file entrypoints: start with a `if __name__ == "__main__":` guard when adding runnable logic to `pre.py`.
- Keep side-effects minimal on import. If you add modules, export functions/classes and keep execution behind the `__main__` guard.

Integration points and external dependencies
- None are present. If integrating external services (APIs, cloud, etc.), add credentials/keys to a `.env` (and `gitignore` it) and document required environment variables in `README.md`.

When merging or changing this file
- If `.github/copilot-instructions.md` already exists, preserve any existing author guidance and merge changes into appropriate sections rather than replacing the whole file.

Examples (concrete snippets to use in this repo)
- Minimal runnable `pre.py` pattern:

```
#!/usr/bin/env python3
"""Entry point for NewLoFiDL (single-file script).

Keep side effects in main()."""

def main():
    # TODO: implement
    print("No operation")


if __name__ == "__main__":
    main()
```

When to ask the user
- Ask for high-level goals before implementing new features (e.g., "Do you want a CLI, a library, or a small downloader script?").
- If tests or CI are added, ask whether to include GitHub Actions workflows and what Python versions to support.

Feedback
- If anything in this instructions file is unclear or you want the agent to follow stricter conventions (packaging, testing, CI), tell the agent which conventions to follow and it will update this document.
