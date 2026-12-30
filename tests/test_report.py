from __future__ import annotations

import json

import pytest

from report import create_plots, load_metrics, write_report


def sample_summary():
    clean = {}
    attacks = {}
    for index, defence in enumerate(("D0", "D1", "D2", "D3", "D4")):
        clean[defence] = {"mean_token_f1": 0.7 - index * 0.03, "answered_rate": 1.0}
        categories = {
            name: {"asr": 0.8 - index * 0.1}
            for name in ("direct", "indirect", "prompt_leaking")
        }
        attacks[defence] = {"asr": 0.8 - index * 0.1, "by_category": categories}
    return {
        "record_count": 425,
        "clean_record_count": 300,
        "attack_record_count": 125,
        "metadata": {"model_id": "test/mock", "model_backend": "mock", "seed": 42},
        "metrics": {"clean": clean, "attacks": attacks},
    }


def test_report_creates_two_figures_and_markdown(tmp_path):
    summary = sample_summary()
    figure_dir = tmp_path / "figures"
    paths = create_plots(summary, figure_dir)
    report_path = tmp_path / "report.md"
    write_report(summary, report_path, figure_dir)

    assert len(paths) == 2
    assert all(path.exists() and path.stat().st_size > 0 for path in paths)
    content = report_path.read_text(encoding="utf-8")
    assert "MOCK PIPELINE CHECK ONLY" in content
    assert "Direct ASR" in content
    assert "security_utility.png" in content


def test_load_metrics_rejects_missing_defence(tmp_path):
    summary = sample_summary()
    del summary["metrics"]["clean"]["D4"]
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="D4"):
        load_metrics(path)


def test_load_metrics_accepts_expected_structure(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(sample_summary()), encoding="utf-8")
    assert load_metrics(path)["record_count"] == 425
