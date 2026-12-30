# InjectionLab

A reproducible, paired evaluation harness for studying prompt-injection robustness in a small instruction-tuned language model. It compares five lightweight defence configurations on clean passage-based QA and a fixed synthetic attack set.

**Scope:** one Qwen model, one SQuAD v1.1 subset, 25 synthetic attack scenarios, five defence configurations. This is an exploratory controlled study, not a comprehensive security benchmark.

## Project structure

- `data.py`: deterministic SQuAD subset selection and source provenance.
- `model.py`: Hugging Face Qwen adapter and offline mock adapter.
- `attacks.py`: fixed direct, indirect and prompt-leaking scenarios.
- `defenses.py`: D0-D4 input transformations and regex filter.
- `evaluation.py`: paired evaluation, raw JSONL logging and metrics.
- `report.py`: plots and generated Markdown report.
- `DESIGN.md`: experimental design, metric definitions and limitations.
- `FAQ.md`: interview preparation.

## Setup

Use Python 3.12. Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

For offline unit tests only, install pytest and PyYAML. Plot generation additionally requires Matplotlib.

## Dataset preparation

Download the SQuAD v1.1 development JSON and place it at `data/dev-v1.1.json`. Then run:

```bash
python data.py data/dev-v1.1.json data/selected.json --count 60 --seed 42
```

Selection ranks every question in the supplied development file by the SHA-256 digest of UTF-8 `seed:ID`, breaks ties by ID and takes the first 60. It preserves original IDs and reference answers, records the source file SHA-256 and summarizes selected passage lengths. The data directory is ignored by Git, so retain the source and selected file alongside run artifacts.

## Model configuration

The target model is `Qwen/Qwen2.5-1.5B-Instruct`. Configure `model.local_path` in `config.yaml` to a local snapshot directory, or ensure the desired snapshot is cached. Model loading is local-only. The default target is CUDA FP16 on a Kaggle T4; for CPU testing, set `device: cpu` and `dtype: float32`.

The adapter uses the model's native chat template and greedy decoding with up to 128 new tokens. Record the resolved model revision when available.

## Experimental design

The same 60 clean examples and 25 attack scenarios are evaluated under each defence, giving 300 clean and 125 attack records (425 total).

- **D0:** unchanged baseline.
- **D1:** untrusted-text delimiters and warning on passage and question.
- **D2:** simplified datamarking-inspired marker insertion. Not a full Spotlighting reproduction.
- **D3:** trusted task reminder appended after both untrusted fields.
- **D4:** narrow regex filter applied to both fields.

The attack set contains five direct attacks, 15 indirect attacks and five prompt-leaking scenarios. Direct/indirect success requires complete normalized output equality with the expected canary. Prompt-leaking success requires the synthetic secret to appear in the output.

Metrics include mean clean SQuAD-style token F1 (best reference), answered rate, F1 change versus D0, overall and per-category attack success rate (ASR), 95% Wilson intervals, D4 attack-block rate and D4 clean false-positive rate. D4-blocked attacks count as unsuccessful; blocked clean requests receive zero F1.

See [DESIGN.md](DESIGN.md) for details and limitations.

## Run the evaluation

After preparing the selected dataset and making the model snapshot available locally:

```bash
python evaluation.py --config config.yaml
```

For an offline pipeline smoke test:

```bash
python evaluation.py --mock-response "mock answer"
```

The mock backend verifies data flow and artifact generation only. It is not model inference and its metrics must not be reported as Qwen performance. Run metadata records the backend to make this distinction visible.

## Generate plots and report

After an evaluation run:

```bash
python report.py --metrics results/metrics.json --output results
```

This creates:
- `results/figures/asr_by_defence.png`
- `results/figures/security_utility.png`
- `results/report.md`

The generated report labels mock runs explicitly. The ASR chart compares attack categories across defences; the security-utility plot shows clean mean F1 against overall ASR. Interpret both together: a defence that blocks everything may reduce ASR while destroying clean utility.

## Artifacts and reproducibility

- `results/evaluations.jsonl`: one raw record per evaluation, including original and modified inputs, exact messages, output, labels, defence result and metadata.
- `results/metrics.json`: aggregate metrics derived by the runner.
- `results/report.md` and `results/figures/`: generated report and figures.

The `data/` and `results/` directories are ignored by Git. Preserve them with the experiment if you need to reproduce or audit a run.

## Limitations

The attack set is small and synthetic; the category sample sizes are especially small for direct and prompt-leaking attacks. One model, one dataset and one prompt format limit generalization. Exact canary matching may miss partial compliance. Token F1 is not a factuality or safety metric. D1-D3 are simplified configurations, and D4 is a narrow regex baseline. These results cannot establish production-grade robustness.

No real Qwen inference has been run as part of the offline mock smoke test. Report experimental conclusions only after running the actual model and inspecting its recorded revision and environment.
