# AdBudget Lab — Code Reference

This directory contains the Python backend, CLI entrypoint, evaluation utilities, helper scripts, and test suite for **AdBudget Lab**.

## Dependencies

```bash
pip install -r requirements.txt
```

Optional system dependency: `ffmpeg` on `PATH` for `.mp4` video keyframe extraction in `campaign_agent/creative.py`.

## Environment Variables

Copy `.env.example` to `.env` if running live LLM requests:

- `OPENROUTER_API_KEY`: OpenRouter API key (not required for `offline`, `mock`, or `replay` modes)
- `ADBUDGET_LLM_PROVIDER`: Default provider (`openrouter`, `offline`, `mock`, or `replay`)
- `ADBUDGET_LLM_MODEL`: Default model ID
- `ADBUDGET_DATASET_DIR`: Optional override for the dataset directory path

## Common Commands

```bash
# Run an isolated offline diagnostic case
python main.py --provider offline --case-ids case_43 --isolated quickcheck

# Audit an output CSV file
python evaluation/audit_csv.py --csv ../output.csv

# Run independent evaluation report on an output CSV
python evaluation/main.py --csv ../output.csv --out evaluation/evaluation.md --traces evaluation/scored_traces.jsonl

# Run the test suite
python -m pytest tests -q
```

See the root [README.md](../README.md) for architecture overview, dataset notice, and known limitations.
