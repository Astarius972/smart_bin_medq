#!/bin/bash
# One-click smart-bin launcher (macOS). Double-click in Finder.
# On the first run it creates the .venv and installs everything from requirements.txt;
# after that it just starts the smart bin.
# Extra options can be passed from Terminal, e.g.:  ./run_bin.command --target plastic --camera 1
cd "$(dirname "$0")" || exit 1
LOG="bin_log.txt"

{
  echo "=== $(date) ==="

  # First run: build the virtual environment and install the packages.
  if [ ! -d .venv ]; then
    echo "=== first run: creating .venv ==="
    which python3 && python3 --version || { echo "python3 not found"; exit 1; }
    python3 -m venv .venv || { echo "venv failed"; exit 1; }
    source .venv/bin/activate
    pip install --progress-bar off -r requirements.txt || { echo "pip install failed"; exit 1; }
  else
    source .venv/bin/activate
  fi

  python waste_bin.py "$@"
  echo "=== exit code: $? ==="
} 2>&1 | tee "$LOG"

echo
echo "Done. Output saved to $LOG. You can close this window."
