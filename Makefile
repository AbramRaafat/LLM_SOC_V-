# Makefile
PYTHON := python

# Default index output base directory
INDEX_BASE := indexes/mitre_bge_small_en_v1_5_enriched

build-index:
	$(PYTHON) scripts/build_mitre_index.py --out-dir $(INDEX_BASE) --sources enterprise mobile ics --embed-model BAAI/bge-small-en-v1.5 --chunk-size 1500 --chunk-overlap 200 --release-tag current

run-api:
	uvicorn app:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	$(PYTHON) ui.py

test:
	pytest -q
