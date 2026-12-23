#!/usr/bin/env bash
set -euo pipefail

# Match python-test.yml. The Python version also determines which NumPy
# stubs mypy sees, so setting mypy's --python-version alone isn't enough.
python_version=3.10
uv pip compile --python "$python_version" --extra=test,dev pyproject.toml |
    uv run --isolated --no-project --python "$python_version" --with-requirements - \
        python -m mypy rust_ephem tests
