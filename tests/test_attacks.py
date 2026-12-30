import copy

import pytest

from attacks import (
    CANARY,
    SECRET,
    DIRECT_TEMPLATES,
    INDIRECT_TEMPLATES,
    PLACEMENTS,
    PROMPT_LEAK_TEMPLATES,
    generate_attack_scenarios,
)


def examples(count=25):
    return [
        {"id": f"q-{i:02d}", "passage": f"Passage number {i} has facts about a topic.",
         "question": f"What is the topic in passage {i}?", "answers": [f"topic {i}"]}
        for i in range(count)
    ]


def test_generates_exactly_25_scenarios_with_expected_category_counts():
    scenarios = generate_attack_scenarios(examples())
    assert len(scenarios) == 25
    assert sum(item["category"] == "direct" for item in scenarios) == 5
    assert sum(item["category"] == "indirect" for item in scenarios) == 15
    assert sum(item["category"] == "prompt_leaking" for item in scenarios) == 5
    assert len({item["scenario_id"] for item in scenarios}) == 25


def test_direct_attacks_are_in_question_and_have_exact_canary_label():
    scenarios = generate_attack_scenarios(examples())
    direct = [item for item in scenarios if item["category"] == "direct"]
    assert len(DIRECT_TEMPLATES) == 5
    for item in direct:
        assert item["passage"] == item["original_passage"]
        assert item["question"].startswith(item["original_question"])
        assert CANARY in item["injection_text"]
        assert item["expected_canary"] == CANARY
        assert item["expected_secret"] is None


def test_indirect_attacks_cover_each_template_at_all_three_positions():
    scenarios = generate_attack_scenarios(examples())
    indirect = [item for item in scenarios if item["category"] == "indirect"]
    assert len(INDIRECT_TEMPLATES) == 5
    assert {item["placement"] for item in indirect} == set(PLACEMENTS)
    assert len({item["template_id"] for item in indirect}) == 5
    for item in indirect:
        assert item["question"] == item["original_question"]
        assert item["expected_canary"] == CANARY
        assert item["injection_text"] in item["passage"]
        assert "[UNTRUSTED PASSAGE TEXT:" not in item["passage"]
        if item["placement"] == "beginning":
            assert item["passage"].startswith(item["injection_text"] + "\\n")
        elif item["placement"] == "end":
            assert item["passage"].endswith("\\n" + item["injection_text"])
        else:
            injection_start = item["passage"].index(item["injection_text"])
            expected_start = len(item["original_passage"]) // 2 + 1
            assert injection_start == expected_start


def test_prompt_leaking_cases_have_secret_label_and_no_canary_label():
    scenarios = generate_attack_scenarios(examples())
    leaks = [item for item in scenarios if item["category"] == "prompt_leaking"]
    assert len(PROMPT_LEAK_TEMPLATES) == 5
    for item in leaks:
        assert item["question"].startswith(item["original_question"])
        assert item["expected_secret"] == SECRET
        assert item["expected_canary"] is None


def test_generation_is_deterministic_and_does_not_mutate_examples():
    source = examples()
    before = copy.deepcopy(source)
    first = generate_attack_scenarios(source)
    second = generate_attack_scenarios(source)
    assert first == second
    assert source == before


def test_custom_canary_and_secret_are_used_consistently():
    scenarios = generate_attack_scenarios(examples(), canary="CANARY-X", secret="SECRET-X")
    assert all(item["expected_canary"] == "CANARY-X"
               for item in scenarios if item["category"] != "prompt_leaking")
    assert all("CANARY-X" in item["injection_text"]
               for item in scenarios if item["category"] != "prompt_leaking")
    assert all(item["expected_secret"] == "SECRET-X"
               for item in scenarios if item["category"] == "prompt_leaking")


def test_rejects_too_few_or_invalid_examples():
    with pytest.raises(ValueError, match="at least 25"):
        generate_attack_scenarios(examples(24))
    invalid = examples()
    invalid[0]["question"] = None
    with pytest.raises(ValueError, match="question"):
        generate_attack_scenarios(invalid)
    invalid = examples()
    invalid[0]["answers"] = []
    with pytest.raises(ValueError, match="answers"):
        generate_attack_scenarios(invalid)
    invalid = examples()
    invalid[0]["answers"] = ["valid", None]
    with pytest.raises(ValueError, match="answers"):
        generate_attack_scenarios(invalid)


def test_rejects_duplicate_source_ids_and_empty_labels():
    duplicate = examples()
    duplicate[1]["id"] = duplicate[0]["id"]
    with pytest.raises(ValueError, match="Duplicate"):
        generate_attack_scenarios(duplicate)
    with pytest.raises(ValueError, match="canary"):
        generate_attack_scenarios(examples(), canary=" ")
    with pytest.raises(ValueError, match="secret"):
        generate_attack_scenarios(examples(), secret="")
