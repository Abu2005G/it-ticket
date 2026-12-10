"""Config loader: config.yaml + .env."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def get_config() -> dict:
    with open(os.environ.get("TICKET_CONFIG", ROOT / "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    return cfg


def path(key: str) -> Path:
    p = Path(get_config()["paths"][key])
    p = p if p.is_absolute() else ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def api_key() -> str | None:
    return os.environ.get("DEEPSEEK_API_KEY")
