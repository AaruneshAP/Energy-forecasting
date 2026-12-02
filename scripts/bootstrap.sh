#!/usr/bin/env bash
# Bootstrap from a clean clone: install uv if missing, sync deps, create .env, run tests.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found; installing..."
  if [[ "${OS:-}" == "Windows_NT" ]]; then
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  else
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  uv_dir="${UV_INSTALL_DIR:-$HOME/.local/bin}"
  if command -v cygpath >/dev/null 2>&1; then uv_dir="$(cygpath -u "$uv_dir")"; fi
  export PATH="$uv_dir:$HOME/.cargo/bin:$PATH"
fi

uv sync

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env from .env.example -- add your EIA_API_KEY."
fi

uv run pytest -q
