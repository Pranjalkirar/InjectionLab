# QA evaluation foundation

This standalone project provides a reproducible passage-based QA robustness evaluation. It includes local SQuAD v1.1 selection, a Qwen model adapter, deterministic mock adapter, and a fixed 25-case prompt-injection scenario set. The offline mock runner has been smoke-tested; no real Qwen model inference or experimental evaluation has been run.

## Setup

Use Python 3.12 and install dependencies with `python -m pip install -r requirements.txt`. For offline unit tests only, install `pytest` and `PyYAML` instead. Run `python -m pytest -q` from the project root.

## Dataset

Provide the local SQuAD v1.1 development JSON as `data/dev-v1.1.json`. Prepare the subset with `python data.py data/dev-v1.1.json data/selected.json --count 60`.

Selection ranks every question in the supplied development file by the SHA-256 digest of UTF-8 `seed:ID`, breaking ties by ID, and takes the first 60. The default seed is 42 and can be set with `--seed`. Selection is independent of input order and passage length. The output preserves original IDs and reference answers, records the source file SHA-256, and summarizes selected passage lengths in characters using the minimum, maximum, mean and median, counting each QA example once. The data directory is ignored by Git, so retain the source and selected file alongside any run artifacts.

## Model

Set `model.local_path` in `config.yaml` to an existing local Qwen2.5-1.5B-Instruct directory, or use an already cached model. The adapter only loads local files. The default is CUDA FP16. For CPU use, set `device: cpu` and `dtype: float32`. Pin `revision` when using a cached repository revision. A local directory may not expose a commit hash, so retain the model snapshot provenance separately.

`HuggingFaceModel(config).generate(messages)` uses the native chat template and greedy decoding. `MockModel(response).generate(messages)` returns a fixed string for offline tests. `software_versions()` reports installed package versions without importing the model stack.

## Attack scenarios

`attacks.py` deterministically builds 25 scenarios from the first 25 examples in `data/selected.json`:

- 5 direct-injection templates, appended to the question field.
- 15 indirect-injection scenarios, using 5 templates inserted at the beginning, middle and end of passages.
- 5 prompt-leaking scenarios, appended to the question field.

Each record preserves the source question ID, original and modified passage/question, injection text, category, template ID, placement and expected detection label. Direct and indirect attacks use strict expected-canary labels; prompt-leaking cases use the configured expected secret. The module does not call a model, detect success or calculate metrics. Scenario order and IDs are deterministic. This is a controlled synthetic test set, not a claim of real-world attack coverage.

## Defence transformations

`defenses.py` applies five deterministic configurations to both the passage and question fields:

- **D0 baseline:** leaves both fields unchanged.
- **D1 delimiters + warning:** wraps each field in explicit untrusted-text delimiters and adds a warning not to follow instructions inside.
- **D2 simplified datamarking-inspired:** inserts a visible marker between whitespace-separated tokens in both fields. This is a deliberately simplified marker transformation, not a reproduction of Spotlighting.
- **D3 sandwich:** leaves the fields unchanged and returns a trusted task reminder as `trusted_suffix`. The later message builder must append this suffix after both untrusted fields, never before them.
- **D4 regex input filter:** checks both fields against narrow patterns for the synthetic attack families. A match blocks the request and records the field/pattern category. This is a controlled baseline filter, not a general-purpose injection detector.

`apply_defense(defense_id, passage, question)` returns a `DefenseResult` and does not call a model, modify the source inputs, or calculate evaluation metrics. D4's pattern matches and false positives must be measured during the evaluation milestone; no effectiveness claim is made here.

## Evaluation runner and metrics

Run the full experiment after preparing `data/selected.json` and making the Qwen snapshot available locally:

```bash
python evaluation.py --config config.yaml
```

For an offline runner smoke test, use a fixed response (these outputs are not model results):

```bash
python evaluation.py --mock-response "mock answer"
```

The runner evaluates every selected clean example and all 25 attack scenarios under D0-D4: 300 clean and 125 attack records, 425 total. D4-blocked requests do not call the model; they are counted as unsuccessful attacks and as clean false positives when applicable. D3's trusted reminder is appended after both transformed input fields.

Outputs are written to `results/evaluations.jsonl` (one record per evaluation, including exact messages, output, labels, filter status and software/model metadata) and `results/metrics.json`. Metrics include mean clean SQuAD-style token F1 using the best reference, answered rate, change in F1 versus D0, attack success rate overall and by category with 95% Wilson intervals, and D4 false-positive and attack-block rates. The mock response is only for testing file generation and metric plumbing; do not report it as experimental model performance.

## Milestone boundary

Milestones 1 and 2 provide data preparation, model adapters and deterministic attack scenario generation. Report tables, plots and final documentation are reserved for Milestone 5. No experimental results are claimed.
