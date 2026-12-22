# AdBudget Lab

AdBudget Lab is an independent Python campaign budget allocation and decision-assistance application foundation. It combines deterministic SQLite-backed evidence retrieval, metric computation, budget optimization, constraint validation, and optional LLM-assisted analysis.

> **Project Status:** Recovered and cleaned backend foundation (CLI pipeline, evaluation utilities, and automated tests). A web frontend and generalized user-data import workflow have not been built yet.

## Key Features

- **Data Layer (`code/campaign_agent/datastore.py`)**: Read-only SQLite interface gated by `as_of` cutoff dates so post-cutoff evidence cannot leak into decisions.
- **Metrics & Allocation (`metrics.py`, `comparisons.py`, `allocator.py`)**: Pooled delivery metrics, secondary limit checks, A/B arm comparisons, proposed-test feasibility math, and deterministic budget allocation.
- **Evidence & Strategy Pipeline (`pipeline.py`, `evidence_classifier.py`, `case_spec.py`, `creative.py`, `strategist.py`, `critic.py`, `triage.py`, `batching.py`)**: Priority-tiered, resumable pipeline supporting offline deterministic mode, mock mode, replay mode, and live OpenRouter calls.
- **Independent Verification (`validator.py`, `claims.py`, `evaluation/audit_csv.py`, `evaluation/main.py`)**: Raw SQLite constraint validation, C1–C7 claim verification, and standalone UTF-8/LF/JSON CSV auditing.
- **AI Client Hardening (`llm_client.py`, `ledger.py`, `preflight.py`, `prompts.py`, `usage_report.py`)**: Strict JSON schemas, prompt normalization with untrusted-data isolation clauses, request ledgers, rate-limit handling, and secret redaction.

## Project Layout

```text
AdBudget Lab/
├── code/
│   ├── campaign_agent/     # Core decision, allocation, validation, and AI modules
│   ├── evaluation/         # Independent CSV audit and run evaluator
│   ├── scripts/            # Baseline, artifact protection, trace redaction, and packaging utilities
│   ├── tests/              # Pytest unit, mutation, isolation, and regression suites
│   ├── tools/              # Bounded OpenRouter smoke test
│   ├── .env.example        # Placeholder environment configuration
│   ├── main.py             # CLI entrypoint
│   ├── README.md           # Code-level quick reference
│   └── requirements.txt    # Python dependencies
├── dataset/                # Local campaign SQLite databases, CSVs, briefs, and media (see notice below)
├── .gitignore
└── README.md
```

## Setup

Requirements: Python 3.10+ (verified on Python 3.14.2) and optional `ffmpeg` on `PATH` for `.mp4` keyframe extraction.

```bash
pip install -r code/requirements.txt
```

Optional environment configuration (copy `code/.env.example` to `code/.env` and fill in values if running live LLM calls):

| Variable | Description |
| --- | --- |
| `OPENROUTER_API_KEY` | API key for live OpenRouter calls (leave empty for offline/mock runs) |
| `ADBUDGET_LLM_PROVIDER` | Default provider: `openrouter`, `offline`, `mock`, or `replay` |
| `ADBUDGET_LLM_MODEL` | Default model identifier |
| `ADBUDGET_DATASET_DIR` | Optional path override for the local dataset directory |

> Note: Environment variables were renamed from `ORCH_*` to `ADBUDGET_*` during project cleanup.

## Usage

Run commands from inside `code/`:

```bash
# Offline diagnostic run on a single case into an isolated directory
python main.py --provider offline --case-ids case_43 --isolated demo

# Full offline run writing to ../output.csv
python main.py --provider offline --out ../output.csv

# Validate a generated CSV independently
python evaluation/audit_csv.py --csv ../output.csv

# Run the complete test suite
python -m pytest tests -q
```

Live OpenRouter calls require `OPENROUTER_API_KEY` and can be checked first with:

```bash
python main.py --preflight
```

## Dataset & Redistribution Notice

The local `dataset/` directory (SQLite databases, CSV files, campaign briefs, and third-party brand media) is **excluded from `.gitignore`** and must **not** be redistributed or pushed to a public repository unless redistribution permission is explicitly confirmed.

## Known Limitations

- The pipeline still expects the schema and filenames under `dataset/` (e.g., `marketing_requests.csv` and the SQLite tables) and defaults to a fixed 8-column CSV output format.
- Some internal state dictionary keys (`p3`, `p4`, `p5`, `p6`, `p7`) and test filenames (`test_p3_p4.py`, `test_p5_p6_p7.py`, `test_p8_packaging_and_replay.py`, `test_w_suite.py`) are retained intentionally for backward compatibility with existing tests and state files.
- `code/evaluation/reconstructed_p2_baseline.csv` is not bundled in this cleaned copy; its reproducibility test skips cleanly when the file is absent.
