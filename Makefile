# `make check` is what a pull request has to pass. The CI runs these same orders.
.PHONY: setup check lint types test demo

setup:
	uv sync --locked --extra research --extra cpu

check: lint types test

# --no-sync: the environment of `make setup` is used as it is, also if it has the CUDA extra
lint:
	uv run --no-sync ruff format --check .
	uv run --no-sync ruff check .

types:
	uv run --no-sync pyright

test:
	uv run --no-sync pytest

demo:
	uv run --no-sync neurophm experiment configs/demo.toml
