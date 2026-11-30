#!/usr/bin/env bash
# Explicit user invocation only. Never publishes a public repository.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"
OWNER="z1619450772-ship-it"
REPO="sum-ovr-mineral-ood"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"${PYTHON_BIN}" scripts/check_release.py
command -v gh >/dev/null || {
  echo "GitHub CLI (gh) is not installed. Install it from https://cli.github.com/ and sign in with gh auth login."
  echo "Do not paste a token/password into this script or a chat. No repository has been created."
  exit 1
}
gh auth status --hostname github.com >/dev/null 2>&1 || {
  echo "Authenticate interactively first: gh auth login --hostname github.com --web"; exit 1;
}
LOGIN="$(gh api user --jq .login)"
[[ "${LOGIN}" == "${OWNER}" ]] || { echo "Authenticated account is not the requested owner; stop."; exit 1; }
if gh repo view "${OWNER}/${REPO}" >/dev/null 2>&1; then
  echo "The target repository already exists. Stop to avoid changing an existing project."
  echo "Inspect it first; do not force-push or delete it to retry."
  exit 1
fi
if [[ -d .git ]]; then
  [[ "$(git rev-parse --show-toplevel)" == "${REPO_DIR}" ]] || { echo "Not the expected local repository."; exit 1; }
else
  git init -b main
fi
git config user.name >/dev/null && git config user.email >/dev/null || {
  echo "Configure your real commit identity locally with git config user.name and git config user.email, then retry."; exit 1;
}
if git remote get-url origin >/dev/null 2>&1; then
  echo "An origin is already configured. Inspect it before retrying; no remote is overwritten."; exit 1
fi
git add -- README.md README_zh.md LICENSE_STATUS.md CITATION.cff pyproject.toml requirements.txt requirements-tested.txt \
  environment-tested.txt .gitignore .gitattributes .github configs src scripts tests data checkpoints results docs reference release
if ! git diff --cached --quiet; then git commit -m "Prepare auditable Sum-OvR mineral OOD review artifact"; fi
gh repo create "${OWNER}/${REPO}" --private --source . --remote origin --push
echo "Uploaded to private repository: https://github.com/${OWNER}/${REPO}"
echo "Verify remote visibility and reviewer access before sharing. Nothing was made public."
