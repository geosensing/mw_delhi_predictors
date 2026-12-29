.PHONY: analysis archive format lint test check

analysis:
	python3 -m scripts.predict_presence
	python3 -m scripts.interpret_predictors

archive:
	python3 -m scripts.inventory_archive > outputs/archive_inventory.csv
	python3 -m scripts.match_revisits > outputs/revisits.csv

format:
	isort --profile black scripts tests
	black scripts tests

lint:
	black --check scripts tests
	isort --profile black --check-only scripts tests
	flake8 scripts tests

test:
	python3 -m unittest discover -s tests -v

check: analysis test lint
