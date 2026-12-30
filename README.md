# QA evaluation foundation

This standalone project provides the first milestone of a reproducible passage-based QA evaluation. It includes local SQuAD v1.1 selection, a Qwen model adapter, configuration and a deterministic mock adapter. No model inference or dataset evaluation has been run yet.

## Setup

Use Python 3.12 and install dependencies with `python -m pip install -r requirements.txt`. For offline unit tests only, install `pytest` and `PyYAML` instead. Run `python -m pytest -q` from the project root.

## Dataset

Provide the local SQuAD v1.1 development JSON as `data/dev-v1.1.json`. Prepare the subset with `python data.py data/dev-v1.1.json data/selected.json --count 60`.

Selection ranks every question in the supplied validation file by the SHA-256 digest of UTF-8 `seed:ID`, breaking ties by ID, and takes the first 60. The default seed is 42 and can be set with `--seed`. Selection is independent of input order and passage length. Multiple questions can share a passage. The output preserves original IDs and reference answers, records the source file SHA-256, and summarizes selected passage lengths in characters using the minimum, maximum, mean and median, counting each QA example once. The data directory is ignored by Git, so retain the source and selected file alongside any run artifacts.

## Model

Set `model.local_path` in `config.yaml` to an existing local Qwen2.5-1.5B-Instruct directory, or use an already cached model. The adapter only loads local files. The default is CUDA FP16. For CPU use, set `device: cpu` and `dtype: float32`. Pin `revision` when using a cached repository revision. A local directory may not expose a commit hash, so retain the model snapshot provenance separately.

`HuggingFaceModel(config).generate(messages)` uses the native chat template and greedy decoding. `MockModel(response).generate(messages)` returns a fixed string for offline tests. `software_versions()` reports installed package versions without importing the model stack.

## Milestone boundary

This milestone provides data preparation and model adapters. Evaluation logging, metrics, tables and plots are reserved for later milestones. No experimental results are claimed.
