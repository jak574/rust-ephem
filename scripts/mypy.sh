#!/usr/bin/env bash
set -euo pipefail

# Used by both prek and Python Lint. The Python version determines which NumPy
# stubs mypy sees, so setting mypy's --python-version alone isn't enough.
python_version=3.10
uv pip compile --python "$python_version" --extra=test,dev pyproject.toml |
    uv run --isolated --no-project --python "$python_version" --with-requirements - \
        python -m mypy rust_ephem tests
