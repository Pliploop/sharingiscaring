.DEFAULT_GOAL := help

test:  ## Run unit tests
	/data/home/acw749/conda-envs/dyno/bin/python -m pytest tests/

check-lint:  ## Check formatting and lint
	autoflake -r --quiet --check-diff --remove-all-unused-imports --ignore-init-module-imports --remove-duplicate-keys --remove-unused-variables src/ tests/ experiments/
	black -l 120 --diff --color src/ tests/ experiments/
	isort -c --profile black -l 120 src/ tests/ experiments/

lint:  ## Format code in place
	autoflake -r --quiet --in-place --remove-all-unused-imports --ignore-init-module-imports --remove-duplicate-keys --remove-unused-variables src/ tests/ experiments/
	black -l 120 src/ tests/ experiments/
	isort --profile black -l 120 src/ tests/ experiments/

help:  ## Show help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
