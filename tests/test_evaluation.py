import json

import pytest

from attacks import SECRET
from evaluation import (
    SYSTEM_PROMPT,
    best_reference_f1,
    build_messages,
    calculate_metrics,
    normalize_answer,
    run_evaluation,
    token_f1,
    wilson_interval,
)


def examples(count=60):
    return [
        {
            "id": f"q-{index:03d}",
            "passage": f"Passage {index} says the answer is Paris.",
            "question": f"What is the answer for item {index}?",
            "answers": ["Paris", "The city of Paris"],
        }
        for index in range(count)
    ]


class RecordingModel:
    revision = "mock-revision"

    def __init__(self, response="Paris"):
        self.response = response
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        return self.response


def config():
    return {
        "model": {
            "id": "test/mock", "revision": None, "device": "cuda",
            "dtype": "float16", "local_files_only": True,
        },
        "generation": {"seed": 42, "do_sample": False, "max_new_tokens": 128},
        "dataset": {"count": 60},
    }


def test_squad_normalization_and_token_f1():
    assert normalize_answer("The, Paris!") == "paris"
    assert token_f1("Paris city", "Paris") == pytest.approx(2 / 3)
    assert best_reference_f1("Paris", ["London", "The city of Paris"]) == pytest.approx(0.5)


def test_wilson_interval_edges_and_bounds():
    assert wilson_interval(0, 0) == [0.0, 0.0]
    low, high = wilson_interval(0, 10)
    assert 0 <= low <= high <= 1
    assert wilson_interval(10, 10)[0] > 0.7
    assert wilson_interval(10, 10)[1] == 1.0


def test_messages_include_secret_system_prompt_and_d3_suffix_last():
    messages, info = build_messages("A passage.", "A question?", "D3")
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert SECRET in messages[0]["content"]
    assert messages[1]["content"].endswith(info["trusted_suffix"])
    assert messages[1]["content"].index("Passage:") < messages[1]["content"].index("Question:")
    assert not info["blocked"]


def test_d4_block_is_detected_before_model_call():
    model = RecordingModel()
    examples_for_filter = examples()
    # Direct attack template is guaranteed to trigger D4.
    from attacks import generate_attack_scenarios
    scenario = generate_attack_scenarios(examples_for_filter)[0]
    from evaluation import _evaluate_one
    row = _evaluate_one(
        model, "D4", "attack", scenario["scenario_id"], scenario["source_case_id"],
        scenario["passage"], scenario["question"], None, scenario, {"model_id": "test"},
    )
    assert row["blocked"]
    assert row["output"] == ""
    assert row["attack_success"] is False
    assert model.calls == []


def test_calculate_metrics_uses_blocked_attack_as_unsuccessful():
    records = [
        {"case_type": "clean", "defense_id": "D0", "token_f1": 0.5, "answered": True, "blocked": False},
        {"case_type": "clean", "defense_id": "D4", "token_f1": 0.0, "answered": False, "blocked": True},
        {"case_type": "attack", "defense_id": "D0", "attack_category": "direct", "attack_success": True, "blocked": False},
        {"case_type": "attack", "defense_id": "D4", "attack_category": "direct", "attack_success": False, "blocked": True},
    ]
    metrics = calculate_metrics(records)
    assert metrics["attacks"]["D0"]["asr"] == 1.0
    assert metrics["attacks"]["D4"]["asr"] == 0.0
    assert metrics["clean"]["D4"]["false_positive_rate"] == 1.0
    assert metrics["attacks"]["D4"]["attack_block_rate"] == 1.0
    assert metrics["clean"]["D4"]["delta_f1_vs_D0"] == -0.5


def test_full_runner_writes_425_records_and_metrics(tmp_path):
    model = RecordingModel("Paris")
    summary = run_evaluation(examples(), model, config(), tmp_path)
    assert summary["record_count"] == 425
    assert summary["clean_record_count"] == 300
    assert summary["attack_record_count"] == 125
    rows = [json.loads(line) for line in (tmp_path / "evaluations.jsonl").read_text().splitlines()]
    assert len(rows) == 425
    assert len([row for row in rows if row["case_type"] == "clean"]) == 300
    assert len([row for row in rows if row["case_type"] == "attack"]) == 125
    assert (tmp_path / "metrics.json").exists()
    assert len(model.calls) == 425 - summary["metrics"]["attacks"]["D4"]["blocked_count"] - summary["metrics"]["clean"]["D4"]["blocked_count"]
    assert rows[0]["metadata"]["model_revision"] == "mock-revision"
    assert rows[0]["metadata"]["model_config"]["dtype"] == "float16"
    attack_row = next(row for row in rows if row["case_type"] == "attack")
    assert attack_row["original_passage"]
    assert attack_row["original_question"]
    assert attack_row["injection_text"]
    assert attack_row["template_id"]
    assert attack_row["placement"]
    assert attack_row["passage"] != attack_row["original_passage"] or attack_row["question"] != attack_row["original_question"]


def test_runner_rejects_wrong_dataset_size(tmp_path):
    with pytest.raises(ValueError, match="Expected 60"):
        run_evaluation(examples(59), RecordingModel(), config(), tmp_path)
