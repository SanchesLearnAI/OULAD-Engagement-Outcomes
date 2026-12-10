PYTHON ?= python3

define SETUP_DATA_PY
import pathlib, shutil, sys, zipfile, zlib

zpath = pathlib.Path("data/oulad.zip")
raw = pathlib.Path("data/raw")
raw.mkdir(parents=True, exist_ok=True)

def file_crc32(path: pathlib.Path) -> int:
    val = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            val = zlib.crc32(chunk, val)
    return val & 0xFFFFFFFF

with zipfile.ZipFile(zpath) as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        dst = raw / pathlib.Path(info.filename).name
        needs_extract = (
            not dst.exists()
            or dst.stat().st_size != info.file_size
            or file_crc32(dst) != info.CRC
        )
        if needs_extract:
            print(f"[setup-data] extracting {dst.name} from {zpath}")
            with zf.open(info) as src, dst.open("wb") as out:
                shutil.copyfileobj(src, out)
        if dst.stat().st_size != info.file_size or file_crc32(dst) != info.CRC:
            sys.exit(f"[setup-data] integrity check failed for {dst}")
endef
export SETUP_DATA_PY

.PHONY: help test test-research test-pipeline setup-data sim full validate poster clean-cache

help:
	@echo "AIAA 3111 Group 09 — OULAD Two-Line Project Targets:"
	@echo "  make test           Run all tests (28 research unittest + oulad-sem pytest)"
	@echo "  make test-research  Run root unittest suite (oulad_analysis / tests)"
	@echo "  make test-pipeline  Run frozen S00-S12 pipeline pytest suite (oulad-sem)"
	@echo "  make setup-data     Verify/extract data/oulad.zip to data/raw/ and symlink into oulad-sem"
	@echo "  make sim            Run oulad-sem S00-S12 simulation rehearsal"
	@echo "  make full           Run oulad-sem S00-S12 full pipeline"
	@echo "  make validate       Validate latest oulad-sem run (override with RUN_ID=...)"
	@echo "  make poster         Rebuild 80x100cm vector poster (requires poster/requirements.txt + Edge/Chrome)"
	@echo "  make clean-cache    Remove local Python/pytest/macOS caches"

test: test-research test-pipeline

test-research:
	$(PYTHON) -m unittest discover -s tests -v

test-pipeline:
	cd oulad-sem && PYTHONHASHSEED=0 $(PYTHON) -m pytest -q

setup-data:
	mkdir -p data/raw oulad-sem/data/raw/oulad
	@$(PYTHON) -c "$$SETUP_DATA_PY"
	@for f in assessments.csv courses.csv studentAssessment.csv studentInfo.csv \
	          studentRegistration.csv studentVle.csv vle.csv OULAD.names; do \
		if [ -f "data/raw/$$f" ]; then \
			ln -sf "../../../../data/raw/$$f" "oulad-sem/data/raw/oulad/$$f"; \
		fi; \
	done
	ln -sf "../../../../data/oulad.zip" "oulad-sem/data/raw/oulad/oulad.zip"
	@echo "Raw OULAD CSVs verified against data/oulad.zip and symlinked into oulad-sem/data/raw/oulad/."

sim:
	$(MAKE) -C oulad-sem PYTHON=$(PYTHON) sim

full:
	$(MAKE) -C oulad-sem PYTHON=$(PYTHON) full

validate:
	$(MAKE) -C oulad-sem PYTHON=$(PYTHON) $(if $(RUN_ID),RUN_ID=$(RUN_ID),) validate

poster:
	$(PYTHON) poster/build_poster.py

clean-cache:
	find . -type d \( -name "__pycache__" -o -name ".pytest_cache" \) -prune -exec rm -rf {} +
	find . -name ".DS_Store" -delete
