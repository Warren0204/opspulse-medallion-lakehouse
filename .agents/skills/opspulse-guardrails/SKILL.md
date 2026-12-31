---
name: opspulse-guardrails
description: >-
  Non-negotiable engineering guardrails for the OpsPulse Medallion Lakehouse
  repository. Use this skill whenever creating, editing, validating, or
  reviewing code, tests, configs, notebooks, or documentation in this repo.
---

# OpsPulse Guardrails

Follow these five non-negotiable engineering rules for all work in the OpsPulse
Medallion Lakehouse repository.

## 1. Local Windows Compute Boundary (8GB RAM)

- NEVER install, import at module top-level, or execute `pyspark` or
  `delta-spark` locally on Windows.
- All Spark and Delta execution runs exclusively in Google Colab
  (`notebooks/*.ipynb`).
- Guard Spark and Delta imports inside Spark-only functions or under
  `TYPE_CHECKING` so every pure-Python helper in `src/` can be imported and
  tested locally on Windows without PySpark installed.

## 2. Configuration and Path Single Source of Truth

- Never hardcode Google Drive paths, table names, or source schemas.
- Always resolve paths through `src/paths.py` (`LakehousePaths` / `get_paths`).
- Always read source metadata from `config/sources_config.json` via
  `src/utils/config_loader.py`.

## 3. Notebook Integrity

- Always write `.ipynb` files directly as raw valid nbformat v4 JSON (never
  wrapped inside a Markdown cell).
- Keep Colab notebooks thin: mount Drive, clone/pull `main`, install pinned
  `requirements.txt`, call `src/` modules, and run explicit exit-gate
  assertions.
- Validate every created or edited notebook with
  `.\.venv\Scripts\python.exe` by parsing the JSON, checking that code cells
  exist, and running `ast.parse` on every code cell.

## 4. Local Verification Gates (Mandatory Before Finishing)

- Run `.\.venv\Scripts\ruff.exe check src tests` (must pass with 0 errors).
- Run `.\.venv\Scripts\pytest.exe -v` (must pass with 0 failures and 0 PySpark
  dependencies).
- Verify no temporary folders or local Spark artifacts remain untracked in
  `git status`.

## 5. Repository Hygiene and Prose Style

- NEVER run `git commit` or `git push`. Leave verified edits in the working
  tree for human diff review.
- When suggesting commit messages, use 2 to 3 Title Case action words
  summarizing the actual change (never milestone numbers).
- Zero PII in code, tests, or synthetic data.
- Never use em dashes in documentation, comments, or Markdown files.
