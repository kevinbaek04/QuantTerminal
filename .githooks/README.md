# Updating the public demo

Use a separate clone for this repo. Keep the full app and its data outside it. Bring over individual changes and use simulated inputs in tests.

On a fresh clone, review the hooks, install [Gitleaks](https://github.com/gitleaks/gitleaks) v8.30 or newer, and run the following from the repo root.

    git config --local core.hooksPath .githooks

Use a GitHub no-reply address for commits. The hooks check the staged snapshot and outgoing commits, including intermediate versions. They also check commit messages and author details before a push. Gitleaks must be on your PATH or installed in the checkout's Git tools directory.

Stage only the files you intend to share. Before committing, run the tests and review the diff.

    python -m pytest -q
    git diff --cached

Before pushing, check what will be published.

    git log --oneline origin/main..HEAD
    git diff origin/main..HEAD

Look for personal details, account data and private trading rules. Automated checks can miss them.

The file list is intentionally narrow. If you need another file type, review it first and update the check. To replace the screenshot, use only the simulated demo, inspect the image and its metadata, then update the reviewed object ID in check.py using the output of the following command.

    git hash-object preview.png
