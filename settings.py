"""Load the shared experiment configuration."""
from pathlib import Path

import yaml


def load_config(path: str | Path = "config.yaml") -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for section in ("model", "generation", "dataset"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    return config
