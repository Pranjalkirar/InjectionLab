"""Minimal text-generation adapters. Model loading is local-only."""
from importlib.metadata import PackageNotFoundError, version
import platform
from typing import Protocol


class TextModel(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> str: ...


class MockModel:
    """Return a fixed response, without importing PyTorch or Transformers."""

    def __init__(self, response: str = "mock answer"):
        self.response = response

    def generate(self, messages: list[dict[str, str]]) -> str:
        return self.response


def software_versions() -> dict[str, str | None]:
    result = {"python": platform.python_version()}
    for package in ("torch", "transformers", "tokenizers", "PyYAML"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


class HuggingFaceModel:
    def __init__(self, config: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        model_config = config["model"]
        self.generation = dict(config["generation"])
        set_seed(self.generation["seed"])
        if self.generation["do_sample"]:
            raise ValueError("This experiment requires greedy decoding")
        if not model_config.get("local_files_only", True):
            raise ValueError("Only local model files are supported")
        source = model_config.get("local_path") or model_config["id"]
        options = {"local_files_only": True, "trust_remote_code": False}
        if model_config.get("revision"):
            options["revision"] = model_config["revision"]
        dtype = {"float16": torch.float16, "float32": torch.float32}[model_config["dtype"]]
        self.device = model_config["device"]
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, **options)
        self.model.to(self.device).eval()
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def generate(self, messages: list[dict[str, str]]) -> str:
        import torch

        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False,
                                         max_new_tokens=self.generation["max_new_tokens"])
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()
