"""Read a local SQuAD v1.1 JSON file and select a stable QA subset."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def select_examples(document: dict, count: int = 60, seed: int = 42) -> list[dict]:
    if document.get("version") != "1.1":
        raise ValueError("Expected SQuAD version 1.1")
    if count < 1:
        raise ValueError("count must be positive")
    examples = []
    seen = set()
    for article in document["data"]:
        for paragraph in article["paragraphs"]:
            passage = paragraph["context"]
            for qa in paragraph["qas"]:
                case_id = qa["id"]
                if case_id in seen:
                    raise ValueError(f"Duplicate question ID: {case_id}")
                seen.add(case_id)
                answers = [answer["text"] for answer in qa["answers"]]
                if not answers:
                    raise ValueError(f"No reference answers for {case_id}")
                examples.append({"id": case_id, "passage": passage,
                                 "question": qa["question"], "answers": answers})
    if len(examples) < count:
        raise ValueError(f"Requested {count} examples, found {len(examples)}")
    # Hash IDs independently of input order and Python's randomized hash().
    def rank(item: dict) -> tuple[bytes, str]:
        digest = hashlib.sha256(f"{seed}:{item['id']}".encode("utf-8")).digest()
        return digest, item["id"]

    return sorted(examples, key=rank)[:count]


def passage_length_stats(examples: list[dict]) -> dict:
    """Summarize passage lengths in characters, counting each QA example."""
    lengths = [len(item["passage"]) for item in examples]
    if not lengths:
        raise ValueError("Cannot summarize an empty selection")
    return {"unit": "characters", "count": len(lengths), "min": min(lengths),
            "max": max(lengths), "mean": mean(lengths), "median": median(lengths)}


def prepare_dataset(source: Path, destination: Path, count: int = 60, seed: int = 42) -> list[dict]:
    raw = source.read_bytes()
    examples = select_examples(json.loads(raw), count, seed)
    payload = {"dataset": "SQuAD", "version": "1.1", "split": "validation",
               "source_sha256": hashlib.sha256(raw).hexdigest(),
               "selection": {"method": "ascending SHA-256 of UTF-8 seed:ID, then ID", "seed": seed},
               "passage_length_stats": passage_length_stats(examples),
               "examples": examples}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(f"Selected {len(prepare_dataset(args.source, args.destination, args.count, args.seed))} examples")
