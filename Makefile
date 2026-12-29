.PHONY: analysis archive imagery expanded oos format lint test check

analysis:
	python3 -m scripts.predict_presence
	python3 -m scripts.interpret_predictors

archive:
	python3 -m scripts.inventory_archive > outputs/archive_inventory.csv
	python3 -m scripts.match_revisits > outputs/revisits.csv

imagery:
	python3 -m scripts.fetch_ncr_imagery --source all --workers 8
	python3 -m scripts.parse_ncr_imagery

expanded:
	python3 -m scripts.compare_delhi_sources

oos:
	python3 -m scripts.fetch_osm_features
	python3 -m scripts.run_oos_benchmark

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
