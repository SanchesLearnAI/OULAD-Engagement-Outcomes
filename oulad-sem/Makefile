PYTHON ?= python3
CONFIG ?= config/config.yaml
STAGES = S00 S01 S02 S03 S04 S05 S06 S07 S08 S09 S10 S11 S12

sim:
	@RUN_ID="sim-$$(date -u +%Y%m%dT%H%M%SZ)-$$(openssl rand -hex 3)"; \
	echo "$$RUN_ID" > .last_sim_run; echo "$$RUN_ID" > .last_run; echo "simulation run $$RUN_ID"; \
	for S in $(STAGES); do \
	  PYTHONHASHSEED=0 $(PYTHON) scripts/run_stage.py --stage $$S --mode simulation \
	    --run-id $$RUN_ID --config $(CONFIG) || exit 1; \
	done

full:
	@RUN_ID="run-$$(date -u +%Y%m%dT%H%M%SZ)-$$(openssl rand -hex 3)"; \
	echo "$$RUN_ID" > .last_full_run; echo "$$RUN_ID" > .last_run; echo "full run $$RUN_ID"; \
	for S in $(STAGES); do \
	  PYTHONHASHSEED=0 $(PYTHON) scripts/run_stage.py --stage $$S --mode full \
	    --run-id $$RUN_ID --config $(CONFIG) || exit 1; \
	done

validate:
	@RUN="$(RUN_ID)"; \
	if [ -z "$$RUN" ]; then \
	  RUN=$$($(PYTHON) -c "from pathlib import Path; p=Path('.last_run'); c=[f for f in (Path('.last_full_run'), Path('.last_sim_run')) if f.exists()]; chosen=p if p.exists() else (max(c, key=lambda f: f.stat().st_mtime) if c else None); print(chosen.read_text().strip() if chosen else '')"); \
	fi; \
	if [ -z "$$RUN" ]; then echo "No run id found; pass RUN_ID=..." >&2; exit 1; fi; \
	echo "validating $$RUN"; $(PYTHON) scripts/validate_run.py --run-id "$$RUN"

test:
	$(PYTHON) -m pytest -q

.PHONY: sim full validate test
