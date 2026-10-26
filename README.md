# failure-detectability
# failure-detectability

Code for my bachelor thesis *Failure Detectability in Human-Approved Robot Manipulation*
(CODE University). MuJoCo simulation of a Franka Panda transporting a container, used to
test whether reviewers rely on a planner's confidence score that does not reflect hidden
physical properties.

## Setup
    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev]"

## Checks
    ruff check . && ruff format --check . && pytest -q