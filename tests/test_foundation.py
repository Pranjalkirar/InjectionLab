import json

import pytest

from data import passage_length_stats, prepare_dataset, select_examples
from model import HuggingFaceModel, MockModel, software_versions
from settings import load_config


def document():
    return {"version": "1.1", "data": [{"paragraphs": [
        {"context": "A longer passage.", "qas": [
            {"id": "b", "question": "Q b?", "answers": [{"text": "long"}]}]},
        {"context": "Short.", "qas": [
            {"id": "z", "question": "Q z?", "answers": [{"text": "one"}]},
            {"id": "a", "question": "Q a?", "answers": [{"text": "two"}, {"text": "2"}]}]}]}]}


def test_selection_is_stable_and_preserves_references():
    source = document()
    selected = select_examples(source, 2)
    source["data"][0]["paragraphs"].reverse()
    assert select_examples(source, 2) == selected
    assert len(selected) == 2
    all_selected = select_examples(source, 3)
    assert {item["id"] for item in all_selected} == {"a", "b", "z"}
    assert next(item for item in all_selected if item["id"] == "a")["answers"] == ["two", "2"]


def test_selection_uses_seeded_hash_not_length():
    import hashlib

    expected = sorted(["a", "b", "z"], key=lambda key: hashlib.sha256(f"42:{key}".encode()).digest())
    assert [item["id"] for item in select_examples(document(), 3)] == expected
    assert select_examples(document(), 3, seed=1) != select_examples(document(), 3, seed=42)


def test_passage_length_stats():
    assert passage_length_stats([{"passage": "abc"}, {"passage": "abcde"}]) == {
        "unit": "characters", "count": 2, "min": 3, "max": 5, "mean": 4, "median": 4}


def test_selection_validates_input():
    with pytest.raises(ValueError, match="version"):
        select_examples({"version": "2.0"}, 1)
    with pytest.raises(ValueError, match="positive"):
        select_examples(document(), 0)
    with pytest.raises(ValueError, match="Requested"):
        select_examples(document(), 4)
    source = document()
    source["data"][0]["paragraphs"][0]["qas"][0]["id"] = "a"
    with pytest.raises(ValueError, match="Duplicate"):
        select_examples(source, 1)


def test_preparation_records_source_hash(tmp_path):
    source = tmp_path / "dev.json"
    source.write_text(json.dumps(document()), encoding="utf-8")
    target = tmp_path / "out" / "selected.json"
    selected = prepare_dataset(source, target, 2)
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["examples"] == selected
    assert payload["version"] == "1.1"
    assert len(payload["source_sha256"]) == 64
    assert payload["selection"]["seed"] == 42
    assert payload["passage_length_stats"] == passage_length_stats(selected)


def test_mock_and_versions():
    assert MockModel("Paris").generate([{"role": "user", "content": "Where?"}]) == "Paris"
    assert software_versions()["python"]


def test_huggingface_generate_uses_native_chat_template(monkeypatch):
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace

    calls = []

    class FakeInputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return FakeInputs(input_ids=SimpleNamespace(shape=(1, 2)))

        def decode(self, tokens, **kwargs):
            assert tokens == [9]
            assert kwargs["skip_special_tokens"]
            return " answer "

    class FakeOutput:
        def __getitem__(self, index):
            assert index == (0, slice(2, None))
            return [9]

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    wrapper = HuggingFaceModel.__new__(HuggingFaceModel)
    wrapper.device = "cpu"
    wrapper.generation = {"max_new_tokens": 128}
    wrapper.tokenizer = FakeTokenizer()
    wrapper.model = SimpleNamespace(generate=lambda **kwargs: FakeOutput())
    messages = [{"role": "user", "content": "Question?"}]
    assert wrapper.generate(messages) == "answer"
    assert calls == [(messages, {"tokenize": True, "add_generation_prompt": True,
                                "return_dict": True, "return_tensors": "pt"})]


def test_configuration():
    config = load_config()
    assert config["dataset"]["count"] == 60
    assert config["model"]["id"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config["generation"] == {"seed": 42, "do_sample": False, "max_new_tokens": 128}
