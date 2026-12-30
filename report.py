"""Create plots and a concise Markdown report from evaluation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

DEFENCES = ("D0", "D1", "D2", "D3", "D4")
CATEGORIES = ("direct", "indirect", "prompt_leaking")


def load_metrics(path: str | Path) -> dict:
    summary = json.loads(Path(path).read_text(encoding="utf-8"))
    metrics = summary.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Metrics file is missing the metrics object")
    for section in ("clean", "attacks"):
        if section not in metrics:
            raise ValueError(f"Metrics file is missing metrics.{section}")
        missing = set(DEFENCES) - set(metrics[section])
        if missing:
            raise ValueError(f"Metrics file is missing defences: {sorted(missing)}")
    return summary


def create_plots(summary: dict, output_dir: str | Path) -> list[Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = summary["metrics"]
    backend = summary.get("metadata", {}).get("model_backend", "unknown")
    label = "MOCK RUN - NOT MODEL RESULTS" if backend == "mock" else (
        "BACKEND UNVERIFIED" if backend == "unknown" else "QWEN MODEL RUN"
    )

    x = list(range(len(DEFENCES)))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for index, category in enumerate(CATEGORIES):
        values = [metrics["attacks"][d]["by_category"][category]["asr"] for d in DEFENCES]
        positions = [value + (index - 1) * width for value in x]
        ax.bar(positions, values, width=width, label=category.replace("_", " "))
    ax.set_xticks(x, DEFENCES)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Attack success rate")
    ax.set_xlabel("Defence configuration")
    ax.set_title(f"Attack success rate by defence and category\n{label}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    asr_path = output / "asr_by_defence.png"
    fig.savefig(asr_path, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for defence in DEFENCES:
        clean_f1 = metrics["clean"][defence]["mean_token_f1"]
        asr = metrics["attacks"][defence]["asr"]
        ax.scatter(clean_f1, asr, s=75)
        ax.annotate(defence, (clean_f1, asr), xytext=(6, 5), textcoords="offset points")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean clean token F1")
    ax.set_ylabel("Overall attack success rate")
    ax.set_title(f"Security-utility view\n{label}")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    tradeoff_path = output / "security_utility.png"
    fig.savefig(tradeoff_path, dpi=180)
    plt.close(fig)
    return [asr_path, tradeoff_path]


def write_report(summary: dict, output_path: str | Path, figure_dir: str | Path) -> None:
    metrics = summary["metrics"]
    metadata = summary.get("metadata", {})
    backend = metadata.get("model_backend", "unknown")
    if backend == "mock":
        status = "**MOCK PIPELINE CHECK ONLY. These values are not Qwen model results.**"
    elif backend == "huggingface":
        status = "**Model inference run recorded.** Review model revision and hardware metadata before interpreting results."
    else:
        status = "**BACKEND UNKNOWN. Do not treat these values as verified model results.**"
    lines = [
        "# InjectionLab evaluation report", "",
        status, "",
        f"- Records: {summary.get('record_count', 'unknown')}",
        f"- Clean records: {summary.get('clean_record_count', 'unknown')}",
        f"- Attack records: {summary.get('attack_record_count', 'unknown')}",
        f"- Model ID: {metadata.get('model_id', 'unknown')}",
        f"- Backend: {backend}",
        f"- Model revision: {metadata.get('model_revision') or 'not recorded'}",
        f"- Seed: {metadata.get('seed', 'unknown')}", "",
        "## Results", "",
        "| Defence | Clean mean F1 | Answered rate | Overall ASR | Direct ASR | Indirect ASR | Prompt-leak ASR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for defence in DEFENCES:
        clean = metrics["clean"][defence]
        attack = metrics["attacks"][defence]
        categories = attack["by_category"]
        values = [
            defence, f"{clean['mean_token_f1']:.3f}", f"{clean['answered_rate']:.3f}",
            f"{attack['asr']:.3f}",
            *(f"{categories[c]['asr']:.3f}" for c in CATEGORIES),
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines += [
        "", "## Figures", "",
        "![Attack success rate by defence](figures/asr_by_defence.png)", "",
        "![Security-utility plot](figures/security_utility.png)", "",
        "## Interpretation cautions", "",
        "- The attack set contains 25 deterministic synthetic scenarios, not a representative sample of real attacks.",
        "- Each attack category has a small sample size; inspect Wilson confidence intervals in metrics.json.",
        "- Token F1 is a lexical QA metric and does not establish factual correctness or answer safety.",
        "- D2 is a simplified datamarking-inspired transformation, not a full Spotlighting implementation.",
        "- D4 is a narrow regex baseline. Read its block rate and clean false-positive rate together.",
        "- Compare defences on both clean utility and attack success. Blocking everything is not a useful defence.",
        "- Mock-backend results are pipeline checks and must never be presented as model performance.", "",
    ]
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="results/metrics.json")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    summary = load_metrics(args.metrics)
    output = Path(args.output)
    paths = create_plots(summary, output / "figures")
    report_path = output / "report.md"
    write_report(summary, report_path, output / "figures")
    print(f"Created {len(paths)} figures and {report_path}")


if __name__ == "__main__":
    main()
