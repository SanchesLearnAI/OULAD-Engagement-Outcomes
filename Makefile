PYTHON ?= python3

.PHONY: help test test-research test-pipeline setup-data sim full validate poster clean-cache

help:
	@echo "AIAA 3111 Group 09 — OULAD Two-Line Project Targets:"
	@echo "  make test           Run all tests (28 research unittest + 62 oulad-sem pytest)"
	@echo "  make test-research  Run root unittest suite (oulad_analysis / tests)"
	@echo "  make test-pipeline  Run frozen S00-S12 pipeline pytest suite (oulad-sem)"
	@echo "  make setup-data     Extract data/oulad.zip once to data/raw/ and symlink into oulad-sem"
	@echo "  make sim            Run oulad-sem S00-S12 simulation rehearsal"
	@echo "  make full           Run oulad-sem S00-S12 full pipeline"
	@echo "  make validate       Validate latest oulad-sem run log against JSON schemas"
	@echo "  make poster         Rebuild 80x100cm vector poster (poster/Poster_80x100cm.pdf)"
	@echo "  make clean-cache    Remove local Python/pytest/macOS caches"

test: test-research test-pipeline

test-research:
	$(PYTHON) -m unittest discover -s tests -v

test-pipeline:
	cd oulad-sem && PYTHONHASHSEED=0 $(PYTHON) -m pytest -q

setup-data:
	mkdir -p data/raw oulad-sem/data/raw/oulad
	unzip -n data/oulad.zip -d data/raw
	@for f in assessments.csv courses.csv studentAssessment.csv studentInfo.csv \
	          studentRegistration.csv studentVle.csv vle.csv OULAD.names; do \
		if [ -f "data/raw/$$f" ]; then \
			ln -sf "../../../../data/raw/$$f" "oulad-sem/data/raw/oulad/$$f"; \
		fi; \
	done
	ln -sf "../../../../data/oulad.zip" "oulad-sem/data/raw/oulad/oulad.zip"
	@echo "Raw OULAD CSVs ready in data/raw/ and symlinked into oulad-sem/data/raw/oulad/."

sim:
	$(MAKE) -C oulad-sem PYTHON=$(PYTHON) sim

full:
	$(MAKE) -C oulad-sem PYTHON=$(PYTHON) full

validate:
	$(MAKE) -C oulad-sem PYTHON=$(PYTHON) validate

poster:
	$(PYTHON) poster/build_poster.py

clean-cache:
	find . -type d \( -name "__pycache__" -o -name ".pytest_cache" \) -prune -exec rm -rf {} +
	find . -name ".DS_Store" -delete
