# Publishing Guide (for first-time package authors)

This walks you through every step to get `imbeval` (or any Python package you build
this way) onto GitHub and PyPI, properly licensed, with zero prior packaging experience.

## 0. Before you publish anything

- Double-check the name isn't taken: https://pypi.org/project/imbeval/ — if it's taken, rename it everywhere (`pyproject.toml`'s `name`, the folder under `src/`, imports in tests/docs).
- Make sure tests pass locally (we already verified 8/8 pass for this package).
- Fill in real values in `pyproject.toml`: your name, email, and GitHub URL (currently placeholders).

## 1. Choose and apply a license

You already have an MIT `LICENSE` file in this package — MIT is the most permissive,
common choice for libraries because it lets anyone use, modify, and redistribute your
code (even commercially) as long as they keep your copyright notice. This maximizes
adoption, which is what you want for a library you hope many people use.

If you'd rather require derivative works to stay open-source, use Apache 2.0 (also
patent-safe, popular for ML tooling) or GPLv3 (strongest copyleft, but it discourages
commercial adoption — usually a bad choice for "I want everyone to use this").

You do **not** need to register or pay for anything to apply a license — putting the
`LICENSE` file in your repo root and referencing it in `pyproject.toml` (`license = "MIT"`)
is legally sufficient. GitHub will also detect and display it automatically.

## 2. Put the code on GitHub

```bash
cd imbeval
git init
git add .
git commit -m "Initial commit: imbeval v0.1.0"
gh repo create imbeval --public --source=. --remote=origin
git push -u origin main
```

(No `gh` CLI? Create the repo manually on github.com, then `git remote add origin <url>` and `git push -u origin main`.)

## 3. Create a PyPI account and API token

1. Register at https://pypi.org/account/register/ (and verify your email).
2. Enable 2FA (PyPI requires it for publishing as of recent policy).
3. Go to Account Settings → API tokens → "Add API token". Scope it to "Entire account" for your first upload (you can scope it to just this project after the first release).
4. Save the token somewhere safe — it's shown once.

It's good practice to also register on **TestPyPI** (https://test.pypi.org) first, to do a dry run without polluting the real index.

## 4. Build the distribution files

From the project root:

```bash
pip install --upgrade build twine
python -m build
```

This creates a `dist/` folder with a `.tar.gz` (source distribution) and a `.whl`
(wheel) — these are the files that actually get uploaded to PyPI.

## 5. (Recommended) Upload to TestPyPI first

```bash
python -m twine upload --repository testpypi dist/*
```

It will prompt for a username (`__token__`) and password (your TestPyPI token).
Then verify it installs cleanly:

```bash
pip install --index-url https://test.pypi.org/simple/ imbeval
```

## 6. Publish to the real PyPI

```bash
python -m twine upload dist/*
```

Username: `__token__`. Password: your PyPI API token (starts with `pypi-`).

Once this succeeds, anyone in the world can run:

```bash
pip install imbeval
```

## 7. Tag the release on GitHub

```bash
git tag v0.1.0
git push origin v0.1.0
```

Then create a "Release" on GitHub from that tag with short release notes — this is
what shows up when people check "is this actively maintained."

## 8. For every future update

1. Make your changes, add/update tests, run `pytest` — all green before proceeding.
2. Bump the version in `pyproject.toml` (and `__version__` in `__init__.py`) — follow [semantic versioning](https://semver.org/): patch (0.1.1) for fixes, minor (0.2.0) for new backward-compatible features, major (1.0.0) for breaking changes.
3. Update `CHANGELOG.md`.
4. `rm -rf dist/ && python -m build && python -m twine upload dist/*`
5. Tag and release on GitHub as in step 7.

## 9. Getting people to actually use it

A license and a PyPI listing alone won't get adoption — that comes from people
finding it useful and finding out it exists:

- Write one clear, narrow blog post: "Why your imbalanced classifier's 99% accuracy is lying to you" — demonstrating the exact problem this library solves, ending with a 3-line code example.
- Post it where the target audience already is: relevant subreddits (r/MachineLearning, r/datascience), a Show HN on Hacker News, relevant Discord/Slack ML communities.
- Add a badge-rich README (build status, PyPI version, license) — people skim-judge trust from this in seconds. Shields.io provides free badges once you have CI set up.
- Respond to every GitHub issue quickly for the first few months — early responsiveness is the single biggest driver of whether a library gets a second look.

## Common first-publish mistakes to avoid

- Forgetting to bump the version before re-uploading — PyPI rejects re-uploading the same version number, even for a typo fix.
- Uploading secrets/API tokens accidentally committed in the repo — double check `git log` and use a `.gitignore` (see below) before your first push.
- Publishing without a `README.md` that has a working code example — this is the #1 reason people bounce off a new package's PyPI page.
