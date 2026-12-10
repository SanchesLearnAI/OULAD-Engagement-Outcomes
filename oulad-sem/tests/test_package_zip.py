"""Tests for post-S12 delivery ZIP packaging, unpacked validation, and Makefile run selection."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from src.config import load_config
from src.logging_utils import STAGES, RunContext, init_status
from src.validate import validate_run
from stages import s12_package

ROOT = Path(__file__).resolve().parents[1]


def _setup_mini_root(tmp_path: Path) -> Path:
    work = tmp_path / "oulad_sem_work"
    work.mkdir()
    for rel in ("config", "docs/contracts", "src", "stages", "scripts", "tests"):
        shutil.copytree(ROOT / rel, work / rel,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "Makefile", work / "Makefile")
    return work


def test_s12_delivery_zip_validates_after_unpacking(tmp_path, monkeypatch):
    work = _setup_mini_root(tmp_path)
    monkeypatch.setenv("OULAD_ROOT", str(work))

    cfg = load_config(work / "config" / "config.yaml")
    cfg.data["mode"] = "simulation"
    run_id = "sim-20261210T000000Z-a1b2c3"
    ctx = RunContext(cfg, run_id)
    init_status(ctx)

    # Seed S00..S11 completed cleanly plus required S12 input tables.
    ctx.paths.tables_dir.mkdir(parents=True, exist_ok=True)
    ctx.paths.figures_dir.mkdir(parents=True, exist_ok=True)
    for tbl in s12_package.REQUIRED_TABLES:
        (ctx.paths.tables_dir / tbl).write_text("col\n1\n", encoding="utf-8")
    (ctx.paths.figures_dir / "f01_dummy.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (work / "REQUIREMENTS.lock").write_text("pytest==8.0.0\n", encoding="utf-8")

    for stage_name in STAGES[:-1]:
        stage_ctx = RunContext(cfg, run_id)
        with stage_ctx.stage(stage_name) as st:
            if stage_name == "S00":
                raw_csv = stage_ctx.paths.raw_dir / "courses.csv"
                raw_csv.parent.mkdir(parents=True, exist_ok=True)
                raw_csv.write_text("code_module,code_presentation\nAAA,2013J\n",
                                   encoding="utf-8")
                st.artifact(raw_csv, rows=1, cols=2, message="raw courses")
            elif stage_name == "S06":
                st.artifact(stage_ctx.paths.tables_dir / "t06_primary_holm.csv",
                            rows=1, cols=1, message="primary table")
            elif stage_name == "S08":
                st.artifact(stage_ctx.paths.tables_dir / "t08_model_metrics.csv",
                            rows=1, cols=1, message="model table")

    # Stub TeX/PDF generation so the test runs fast without requiring TeX in CI.
    monkeypatch.setattr(s12_package, "build_latex",
                        lambda _ctx: "\\section{Disclosures}\nClean report.\n")
    monkeypatch.setattr(s12_package, "build_markdown",
                        lambda _ctx: "# Report\n\nClean report.\n")
    monkeypatch.setattr(s12_package, "build_poster",
                        lambda _ctx: "\\section{Poster}\n")
    monkeypatch.setattr(s12_package, "build_readme",
                        lambda _ctx: "# README\n")
    monkeypatch.setattr(s12_package, "citation_scan", lambda _text: ([], []))

    def _fake_compile(tex_path: Path, out_dir: Path, runs: int = 1):
        pdf = out_dir / (tex_path.stem + ".pdf")
        pdf.write_bytes(b"%PDF-1.4\n%fake\n")
        return True, "Output written on Report.pdf (8 pages)."

    monkeypatch.setattr(s12_package, "compile_pdf", _fake_compile)
    monkeypatch.setattr(s12_package, "pdf_pages", lambda _p: 8)
    monkeypatch.setattr(s12_package, "_main_text_pages", lambda _p: 8)

    # Execute S12 stage, allow Stage.finish() to finalize logs/handoff, THEN package.
    s12_ctx = RunContext(cfg, run_id)
    with s12_ctx.stage("S12") as st:
        s12_package.run(s12_ctx, st)
    zp = s12_package.package_submission(s12_ctx)
    assert zp.exists()

    # Live workspace must pass strict validation with 0 errors & 0 warnings.
    live_res = validate_run(run_id, require_complete=True)
    assert live_res["errors"] == []
    assert live_res["warnings"] == []

    # Unpack the delivery ZIP into a completely empty directory and validate it.
    unpacked = tmp_path / "unpacked_delivery"
    unpacked.mkdir()
    with zipfile.ZipFile(zp) as z:
        z.extractall(unpacked)

    assert (unpacked / "runs" / run_id / "stages" / "S12.stage.json").exists()
    assert (unpacked / "runs" / run_id / "handoff" / "S12.md").exists()
    s12_events = {
        json.loads(line)["event"]
        for line in (unpacked / "runs" / run_id / "run.jsonl").read_text().splitlines()
        if line.strip() and json.loads(line).get("stage") == "S12"
    }
    assert {"stage_start", "gate_pass", "stage_end"}.issubset(s12_events)

    monkeypatch.setenv("OULAD_ROOT", str(unpacked))
    unpacked_res = validate_run(run_id, require_complete=True)
    assert unpacked_res["errors"] == []
    assert unpacked_res["warnings"] == []


def test_makefile_validate_selects_latest_run(tmp_path):
    work = tmp_path / "mk_work"
    (work / "scripts").mkdir(parents=True)
    shutil.copy2(ROOT / "Makefile", work / "Makefile")
    # Stub validate_run.py to echo the selected run_id.
    (work / "scripts" / "validate_run.py").write_text(
        "import sys; print('SELECTED=' + sys.argv[sys.argv.index('--run-id') + 1])\n",
        encoding="utf-8",
    )

    # Older full run, then newer sim run without .last_run -> mtime fallback picks sim.
    (work / ".last_full_run").write_text("run-20261121T083050Z-2803af\n")
    time.sleep(0.05)
    (work / ".last_sim_run").write_text("sim-20261210T010000Z-abcdef\n")
    r1 = subprocess.run(["make", "validate"], cwd=work, capture_output=True, text=True, check=True)
    assert "SELECTED=sim-20261210T010000Z-abcdef" in r1.stdout

    # .last_run explicitly tracks the most recent run.
    (work / ".last_run").write_text("sim-20261210T020000Z-123456\n")
    r2 = subprocess.run(["make", "validate"], cwd=work, capture_output=True, text=True, check=True)
    assert "SELECTED=sim-20261210T020000Z-123456" in r2.stdout

    # Explicit RUN_ID overrides everything.
    r3 = subprocess.run(
        ["make", "validate", "RUN_ID=run-20261121T083050Z-2803af"],
        cwd=work, capture_output=True, text=True, check=True,
    )
    assert "SELECTED=run-20261121T083050Z-2803af" in r3.stdout
